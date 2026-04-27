import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

import config1 as config
from dataset import SegmentationDataset
from model_utils import DECODER_STAGE_NAMES, ENCODER_STAGE_NAMES, run_model_forward


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_checkpoint_path(checkpoint_arg: str) -> Path:
    checkpoint_path = Path(checkpoint_arg)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return checkpoint_path


def make_split_indices(n_total: int, split_seed: int, train_ratio: float = 0.9) -> tuple[List[int], List[int]]:
    n_train = int(n_total * float(train_ratio))
    generator = torch.Generator().manual_seed(int(split_seed))
    perm = torch.randperm(n_total, generator=generator).tolist()
    return perm[:n_train], perm[n_train:]


def build_dataset(
    image_dir: str,
    mask_dir: str,
    max_samples: Optional[int],
    seed: int,
    split: str = "all",
    split_seed: int = config.INITIALIZATION_SEED,
    train_ratio: float = 0.9,
) -> Dataset:
    dataset = SegmentationDataset(image_dir=image_dir, mask_dir=mask_dir)

    split_name = str(split or "all").lower()
    if split_name not in {"all", "train", "val"}:
        raise ValueError(f"Unsupported dataset split: {split!r}. Expected one of all/train/val.")
    if split_name != "all":
        train_idx, val_idx = make_split_indices(
            n_total=len(dataset),
            split_seed=int(split_seed),
            train_ratio=float(train_ratio),
        )
        chosen_split_indices = train_idx if split_name == "train" else val_idx
        dataset = Subset(dataset, chosen_split_indices)

    if max_samples is None or int(max_samples) >= len(dataset):
        return dataset

    rng = np.random.default_rng(int(seed))
    indices = np.arange(len(dataset))
    rng.shuffle(indices)
    chosen = sorted(int(index) for index in indices[: int(max_samples)])
    return Subset(dataset, chosen)


def build_loader(dataset: Dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
    )


def build_confusion_matrix(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    preds = preds.reshape(-1).long()
    targets = targets.reshape(-1).long()
    valid = (targets >= 0) & (targets < int(num_classes))
    encoded = int(num_classes) * targets[valid] + preds[valid]
    confusion = torch.bincount(encoded, minlength=int(num_classes) * int(num_classes))
    return confusion.reshape(int(num_classes), int(num_classes))


def compute_metrics_from_confusion(confusion: torch.Tensor, eps: float = 1e-7) -> Dict[str, object]:
    confusion = confusion.float()
    total = confusion.sum()
    pixel_accuracy = float((confusion.diag().sum() / (total + eps)).item())

    union = confusion.sum(dim=1) + confusion.sum(dim=0) - confusion.diag()
    class_iou = ((confusion.diag() + eps) / (union + eps)).tolist()
    mean_iou = float(sum(class_iou) / len(class_iou))

    payload: Dict[str, object] = {
        "pixel_accuracy": pixel_accuracy,
        "mean_iou": mean_iou,
        "iou_per_class": [float(value) for value in class_iou],
    }
    if len(class_iou) >= 1:
        payload["background_iou"] = float(class_iou[0])
    if len(class_iou) >= 2:
        payload["foreground_iou"] = float(class_iou[1])
    return payload


def build_boundary_mask(foreground: torch.Tensor, boundary_width: int) -> torch.Tensor:
    boundary_width = int(boundary_width)
    if boundary_width <= 0:
        return torch.zeros_like(foreground, dtype=torch.bool)

    original_shape = foreground.shape
    working = foreground.float()
    if working.ndim == 2:
        working = working.unsqueeze(0).unsqueeze(0)
    elif working.ndim == 3:
        working = working.unsqueeze(1)
    elif working.ndim != 4:
        raise ValueError(f"Unsupported foreground tensor shape: {tuple(original_shape)}")

    kernel_size = 2 * boundary_width + 1
    dilated = F.max_pool2d(working, kernel_size=kernel_size, stride=1, padding=boundary_width) > 0.5
    eroded = (
        1.0 - F.max_pool2d(1.0 - working, kernel_size=kernel_size, stride=1, padding=boundary_width)
    ) > 0.5
    boundary = dilated & (~eroded)

    if len(original_shape) == 2:
        return boundary[0, 0]
    if len(original_shape) == 3:
        return boundary[:, 0]
    return boundary


def get_stage_feature_tensor(
    stage_name: str,
    encoder_features: Sequence[torch.Tensor],
    decoder_features: Sequence[torch.Tensor],
) -> torch.Tensor:
    encoder_map = {name: tensor for name, tensor in zip(ENCODER_STAGE_NAMES, encoder_features)}
    decoder_map = {name: tensor for name, tensor in zip(DECODER_STAGE_NAMES, decoder_features)}
    if stage_name in encoder_map:
        return encoder_map[stage_name]
    if stage_name in decoder_map:
        return decoder_map[stage_name]
    raise KeyError(f"Unsupported stage name: {stage_name}")


@torch.no_grad()
def infer_stage_channel_count(model: torch.nn.Module, stage_name: str, device: torch.device) -> int:
    dummy = torch.zeros(1, int(config.IN_CHANNELS), 224, 224, device=device)
    _, encoder_features, decoder_features = run_model_forward(model, dummy)
    if encoder_features is None or decoder_features is None:
        raise RuntimeError("Model forward output does not expose encoder/decoder features.")
    stage_feature = get_stage_feature_tensor(str(stage_name), encoder_features, decoder_features)
    return int(stage_feature.shape[1])


def _stringify_cell(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def save_csv(rows: Sequence[Dict[str, object]], save_path: Path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        save_path.write_text("", encoding="utf-8", newline="")
        return

    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(str(key))

    with save_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _stringify_cell(row.get(key, "")) for key in fieldnames})


def save_bar_plot(rows: Sequence[Dict[str, object]], save_path: Path, title: str) -> None:
    if not rows:
        return

    ordered = list(rows)
    labels = []
    values = []
    for index, row in enumerate(ordered, start=1):
        if "cluster_role" in row:
            label = str(row["cluster_role"])
        elif "cluster_id" in row:
            label = f"cluster {row['cluster_id']}"
        elif "group_name" in row:
            label = str(row["group_name"])
        else:
            label = f"item {index}"
        labels.append(label)
        values.append(float(row.get("delta_mean_iou", 0.0)))

    fig, ax = plt.subplots(figsize=(max(8.0, len(labels) * 1.2), 4.5))
    ax.bar(range(len(labels)), values, color="#1f77b4", alpha=0.9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("delta mean IoU")
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
