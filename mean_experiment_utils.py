import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, Subset

import config1 as config
from model_utils import (
    DECODER_STAGE_NAMES,
    ENCODER_STAGE_NAMES,
    get_unet_backbone,
    load_model_from_checkpoint,
    run_model_forward,
)
from analysis_runtime_utils import (
    build_confusion_matrix,
    build_dataset,
    build_loader,
    build_boundary_mask,
    compute_metrics_from_confusion,
    get_stage_feature_tensor,
    infer_stage_channel_count,
    resolve_checkpoint_path,
    save_bar_plot,
    save_csv,
    set_seed,
)


ANALYSIS_STAGE_NAMES = tuple(ENCODER_STAGE_NAMES + DECODER_STAGE_NAMES)
DEFAULT_STAGE_SPEC = "e2"


def build_common_parser(description: str, default_output_dir: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH_FINAL, help="Checkpoint file.")
    parser.add_argument(
        "--stage",
        type=str,
        default=DEFAULT_STAGE_SPEC,
        help="Target stage spec, for example 'e3+e4+e5+d4+d3+d2'.",
    )
    parser.add_argument("--output-dir", type=str, default=default_output_dir, help="Top-level output directory.")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="cpu or cuda.")
    parser.add_argument("--batch-size", type=int, default=1, help="DataLoader batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--probe-image-dir", type=str, default=config.TRAIN_IMG_DIR, help="Probe image directory.")
    parser.add_argument("--probe-mask-dir", type=str, default=config.TRAIN_MASK_DIR, help="Probe mask directory.")
    parser.add_argument("--eval-image-dir", type=str, default=config.TEST_IMG_DIR, help="Eval image directory.")
    parser.add_argument("--eval-mask-dir", type=str, default=config.TEST_MASK_DIR, help="Eval mask directory.")
    parser.add_argument("--probe-split", type=str, default="all", choices=["all", "train", "val"], help="Optional split within the probe directory.")
    parser.add_argument("--eval-split", type=str, default="all", choices=["all", "train", "val"], help="Optional split within the eval directory.")
    parser.add_argument("--split-seed", type=int, default=config.INITIALIZATION_SEED, help="Seed used for train/val split selection.")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train ratio used for split selection.")
    parser.add_argument("--reference-image", type=str, default=None, help="Optional reference image for visualizations.")
    parser.add_argument("--max-probe-samples", type=int, default=None, help="Optional cap on probe images.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap on eval images.")
    parser.add_argument("--tail-prob", type=float, default=0.005, help="Upper-tail probability for thresholds.")
    parser.add_argument(
        "--threshold-samples-per-image",
        type=int,
        default=64,
        help="How many spatial activations to sample from each image for threshold estimation.",
    )
    parser.add_argument("--boundary-width", type=int, default=1, help="Boundary half-width in pixels.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Segmentation threshold.")
    parser.add_argument("--num-clusters", type=int, default=None, help="Optional fixed cluster count.")
    parser.add_argument("--min-clusters", type=int, default=2, help="Minimum auto cluster count.")
    parser.add_argument("--max-clusters", type=int, default=6, help="Maximum auto cluster count.")
    parser.add_argument(
        "--representative-per-group",
        type=int,
        default=3,
        help="How many representative samples/channels to export per group.",
    )
    parser.add_argument(
        "--outlier-fraction",
        type=float,
        default=0.05,
        help="Fraction of farthest points exported as outliers for local diagnostics.",
    )
    return parser


def dataset_filenames(dataset: Dataset) -> List[str]:
    if isinstance(dataset, Subset):
        base_names = dataset_filenames(dataset.dataset)
        return [base_names[int(index)] for index in dataset.indices]
    if hasattr(dataset, "filenames"):
        return list(dataset.filenames)
    raise TypeError(f"Unsupported dataset type for filename extraction: {type(dataset)!r}")


def parse_stage_spec(stage_spec: str) -> List[str]:
    stage_names = [part.strip() for part in str(stage_spec).split("+") if part.strip()]
    if not stage_names:
        raise ValueError("Stage spec is empty.")
    invalid = [name for name in stage_names if name not in ANALYSIS_STAGE_NAMES]
    if invalid:
        raise ValueError(f"Unsupported stage names in spec '{stage_spec}': {invalid}")
    deduped: List[str] = []
    for name in stage_names:
        if name not in deduped:
            deduped.append(name)
    return deduped


def stage_unit_key(stage_name: str, channel_index_zero_based: int) -> str:
    return f"{stage_name}:{int(channel_index_zero_based)}"


def split_stage_unit_key(unit_key: str) -> Tuple[str, int]:
    stage_name, channel_index = str(unit_key).split(":")
    return stage_name, int(channel_index)


def extract_stage_feature_map(
    encoder_features: Sequence[torch.Tensor],
    decoder_features: Sequence[torch.Tensor],
    stage_names: Sequence[str],
) -> Dict[str, torch.Tensor]:
    return {
        stage_name: get_stage_feature_tensor(stage_name, encoder_features, decoder_features)
        for stage_name in stage_names
    }


def make_concept_masks(mask_tensor: torch.Tensor, boundary_width: int) -> Dict[str, torch.Tensor]:
    foreground = mask_tensor >= 0.5
    background = ~foreground
    boundary = build_boundary_mask(foreground, boundary_width)
    return {
        "foreground": foreground,
        "background": background,
        "boundary": boundary,
    }


def prepare_experiment(args) -> Dict[str, object]:
    set_seed(args.seed)

    stage_names = parse_stage_spec(args.stage)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    output_root = Path(args.output_dir) / checkpoint_path.stem / args.stage
    output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    probe_dataset = build_dataset(
        args.probe_image_dir,
        args.probe_mask_dir,
        args.max_probe_samples,
        args.seed,
        split=args.probe_split,
        split_seed=args.split_seed,
        train_ratio=args.train_ratio,
    )
    eval_dataset = build_dataset(
        args.eval_image_dir,
        args.eval_mask_dir,
        args.max_eval_samples,
        args.seed,
        split=args.eval_split,
        split_seed=args.split_seed,
        train_ratio=args.train_ratio,
    )
    probe_loader = build_loader(probe_dataset, args.batch_size, args.num_workers)
    eval_loader = build_loader(eval_dataset, args.batch_size, args.num_workers)

    model = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        model_module_arg="archs_true",
        model_class_name="UNet",
        in_channels=config.IN_CHANNELS,
        num_classes=config.NUM_CLASSES,
        device=device,
        extra_json=None,
    )
    model.eval()

    return {
        "checkpoint_path": checkpoint_path,
        "output_root": output_root,
        "stage_names": stage_names,
        "device": device,
        "model": model,
        "probe_dataset": probe_dataset,
        "eval_dataset": eval_dataset,
        "probe_loader": probe_loader,
        "eval_loader": eval_loader,
        "probe_filenames": dataset_filenames(probe_dataset),
        "eval_filenames": dataset_filenames(eval_dataset),
    }


@torch.no_grad()
def estimate_stage_channel_quantiles(
    model: torch.nn.Module,
    loader,
    stage_spec: str,
    device: torch.device,
    quantiles: Sequence[float],
    samples_per_image: int,
    seed: int,
) -> Dict[float, Dict[str, np.ndarray]]:
    stage_names = parse_stage_spec(stage_spec)
    rng = np.random.default_rng(seed)
    sampled_values: Dict[str, List[np.ndarray]] = {stage_name: [] for stage_name in stage_names}

    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        _, encoder_features, decoder_features = run_model_forward(model, images)
        stage_feature_map = extract_stage_feature_map(encoder_features, decoder_features, stage_names)
        for stage_name in stage_names:
            stage_feature = stage_feature_map[stage_name]
            flattened = stage_feature.reshape(stage_feature.shape[0], stage_feature.shape[1], -1)
            spatial_size = int(flattened.shape[-1])
            sample_count = min(int(samples_per_image), spatial_size)

            if sample_count < spatial_size:
                sample_indices = rng.integers(0, spatial_size, size=sample_count)
                index_tensor = torch.as_tensor(sample_indices, device=flattened.device)
                flattened = flattened.index_select(dim=2, index=index_tensor)

            sampled = flattened.permute(0, 2, 1).reshape(-1, stage_feature.shape[1]).detach().cpu().numpy()
            sampled_values[stage_name].append(sampled)

    if not any(sampled_values.values()):
        raise RuntimeError("Cannot estimate quantiles from an empty loader.")

    results: Dict[float, Dict[str, np.ndarray]] = {}
    for quantile in quantiles:
        results[float(quantile)] = {}
        for stage_name in stage_names:
            stacked = np.concatenate(sampled_values[stage_name], axis=0)
            results[float(quantile)][stage_name] = np.quantile(stacked, float(quantile), axis=0).astype(np.float32)
    return results


def build_stage_mask(
    num_channels: int,
    device: torch.device,
    zero_channels: Optional[Sequence[int]] = None,
    scale_by_channel: Optional[Dict[int, float]] = None,
) -> torch.Tensor:
    mask = torch.ones(num_channels, dtype=torch.float32, device=device)
    if zero_channels is not None:
        mask[list(zero_channels)] = 0.0
    if scale_by_channel is not None:
        for channel_index, value in scale_by_channel.items():
            mask[int(channel_index)] = float(value)
    return mask.view(1, -1, 1, 1)


def forward_unet_with_stage_masks(
    model: torch.nn.Module,
    images: torch.Tensor,
    stage_masks: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    backbone = get_unet_backbone(model)

    def apply_stage_mask(stage_output: torch.Tensor, stage_name: str) -> torch.Tensor:
        if stage_masks is None or stage_name not in stage_masks:
            return stage_output
        return stage_output * stage_masks[stage_name]

    x0_0 = apply_stage_mask(backbone.conv0_0(images), "e1")
    x1_0 = apply_stage_mask(backbone.conv1_0(backbone.pool(x0_0)), "e2")
    x2_0 = apply_stage_mask(backbone.conv2_0(backbone.pool(x1_0)), "e3")
    x3_0 = apply_stage_mask(backbone.conv3_0(backbone.pool(x2_0)), "e4")
    x4_0 = apply_stage_mask(backbone.conv4_0(backbone.pool(x3_0)), "e5")

    x3_1 = apply_stage_mask(backbone.conv3_1(torch.cat([x3_0, backbone.up(x4_0)], dim=1)), "d1")
    x2_2 = apply_stage_mask(backbone.conv2_2(torch.cat([x2_0, backbone.up(x3_1)], dim=1)), "d2")
    x1_3 = apply_stage_mask(backbone.conv1_3(torch.cat([x1_0, backbone.up(x2_2)], dim=1)), "d3")
    x0_4 = apply_stage_mask(backbone.conv0_4(torch.cat([x0_0, backbone.up(x1_3)], dim=1)), "d4")
    return backbone.final(x0_4)


@torch.no_grad()
def evaluate_stage_intervention(
    model: torch.nn.Module,
    loader,
    filenames: Sequence[str],
    device: torch.device,
    threshold: float,
    stage_name: Optional[str] = None,
    zero_channels: Optional[Sequence[int]] = None,
    scale_by_channel: Optional[Dict[int, float]] = None,
    zero_channels_by_stage: Optional[Dict[str, Sequence[int]]] = None,
    scale_by_stage: Optional[Dict[str, Dict[int, float]]] = None,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    confusion = torch.zeros(2, 2, dtype=torch.long)
    per_sample_rows: List[Dict[str, object]] = []
    cursor = 0

    stage_masks = None
    if stage_name is not None and (zero_channels is not None or scale_by_channel is not None):
        zero_channels_by_stage = {str(stage_name): list(zero_channels or [])}
        scale_by_stage = {str(stage_name): dict(scale_by_channel or {})}

    if zero_channels_by_stage or scale_by_stage:
        stage_masks = {}
        stage_names = sorted(set(list((zero_channels_by_stage or {}).keys()) + list((scale_by_stage or {}).keys())))
        for current_stage_name in stage_names:
            channel_count = infer_stage_channel_count(model, current_stage_name, device)
            stage_masks[current_stage_name] = build_stage_mask(
                num_channels=channel_count,
                device=device,
                zero_channels=(zero_channels_by_stage or {}).get(current_stage_name),
                scale_by_channel=(scale_by_stage or {}).get(current_stage_name),
            )

    for images, masks in loader:
        batch_size = int(images.shape[0])
        batch_filenames = filenames[cursor : cursor + batch_size]
        cursor += batch_size

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = forward_unet_with_stage_masks(
            model,
            images,
            stage_masks=stage_masks,
        )

        probabilities = torch.sigmoid(logits)
        preds = (probabilities >= threshold).long()
        targets = (masks >= threshold).long()

        for batch_index, file_name in enumerate(batch_filenames):
            sample_confusion = build_confusion_matrix(
                preds[batch_index : batch_index + 1],
                targets[batch_index : batch_index + 1],
                num_classes=2,
            )
            confusion += sample_confusion.detach().cpu()
            metrics = compute_metrics_from_confusion(sample_confusion)
            per_sample_rows.append(
                {
                    "sample_name": str(file_name),
                    "pixel_accuracy": float(metrics["pixel_accuracy"]),
                    "mean_iou": float(metrics["mean_iou"]),
                    "background_iou": float(metrics.get("background_iou", metrics["mean_iou"])),
                    "foreground_iou": float(metrics.get("foreground_iou", metrics["mean_iou"])),
                }
            )

    return compute_metrics_from_confusion(confusion), per_sample_rows


def attach_delta_columns(
    baseline_rows: Sequence[Dict[str, object]],
    ablated_rows: Sequence[Dict[str, object]],
    prefix: str,
) -> List[Dict[str, object]]:
    baseline_by_name = {str(row["sample_name"]): row for row in baseline_rows}
    merged_rows: List[Dict[str, object]] = []
    for ablated_row in ablated_rows:
        sample_name = str(ablated_row["sample_name"])
        baseline_row = baseline_by_name[sample_name]
        merged_rows.append(
            {
                "sample_name": sample_name,
                "baseline_mean_iou": float(baseline_row["mean_iou"]),
                f"{prefix}_mean_iou": float(ablated_row["mean_iou"]),
                f"delta_mean_iou_{prefix}": float(baseline_row["mean_iou"] - ablated_row["mean_iou"]),
                "baseline_foreground_iou": float(baseline_row["foreground_iou"]),
                f"{prefix}_foreground_iou": float(ablated_row["foreground_iou"]),
                f"delta_foreground_iou_{prefix}": float(
                    baseline_row["foreground_iou"] - ablated_row["foreground_iou"]
                ),
                "baseline_pixel_accuracy": float(baseline_row["pixel_accuracy"]),
                f"{prefix}_pixel_accuracy": float(ablated_row["pixel_accuracy"]),
                f"delta_pixel_accuracy_{prefix}": float(
                    baseline_row["pixel_accuracy"] - ablated_row["pixel_accuracy"]
                ),
            }
        )
    return merged_rows


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_method_bundle(
    output_dir: str,
    method_name: str,
    principle_lines: Iterable[str],
    summary_json: Path,
    extra_outputs: Optional[Dict[str, object]] = None,
) -> None:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    method_md = output_root / "method_explanation.md"
    lines = [
        f"# {method_name}",
        "",
        "## Principle",
        *[f"- {line}" for line in principle_lines],
        "",
        "## Main Output",
        f"- Summary JSON: `{summary_json}`",
    ]
    if extra_outputs:
        lines.extend(["", "## Index"])
        for key, value in extra_outputs.items():
            lines.append(f"- {key}: `{value}`")
    method_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    index_payload = {
        "method_name": method_name,
        "summary_json": str(summary_json.resolve()),
        "method_explanation_md": str(method_md.resolve()),
    }
    if extra_outputs:
        index_payload.update(extra_outputs)
    write_json(output_root / "result_index.json", index_payload)


def choose_reference_image(reference_image: Optional[str], fallback_dir: str, filenames: Sequence[str]) -> Path:
    if reference_image:
        return Path(reference_image)
    if not filenames:
        raise RuntimeError("No filenames available to choose a reference image.")
    return Path(fallback_dir) / filenames[0]


def load_image_and_mask(image_path: Path, mask_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
    return image, mask


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    value_min = float(values.min())
    value_max = float(values.max())
    if value_max - value_min < 1e-8:
        return np.zeros_like(values)
    return (values - value_min) / (value_max - value_min)


@torch.no_grad()
def extract_sample_stage_map(
    model: torch.nn.Module,
    image_path: Path,
    stage_name: str,
    device: torch.device,
) -> torch.Tensor:
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).to(device)
    _, encoder_features, decoder_features = run_model_forward(model, tensor)
    stage_feature = get_stage_feature_tensor(stage_name, encoder_features, decoder_features)
    upsampled = F.interpolate(stage_feature, size=image.shape[:2], mode="bilinear", align_corners=False)
    return upsampled[0].detach().cpu()


def save_case_figure(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    activation_map: np.ndarray,
    save_path: Path,
    title: str,
) -> None:
    heatmap = normalize_map(activation_map)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5))
    axes[0].imshow(image_array)
    axes[0].set_title("image")
    axes[1].imshow(mask_array, cmap="gray")
    axes[1].set_title("mask")
    axes[2].imshow(image_array)
    axes[2].imshow(heatmap, cmap="magma", alpha=0.65)
    axes[2].set_title("activation")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def safe_std_scale(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (values - mean) / std


def euclidean_distance_rows(values: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((values - centroid[None, :]) ** 2, axis=1))


def bhattacharyya_distance(
    mean_a: np.ndarray,
    cov_a: np.ndarray,
    mean_b: np.ndarray,
    cov_b: np.ndarray,
    regularizer: float = 1e-4,
) -> float:
    mean_a = np.asarray(mean_a, dtype=np.float64)
    mean_b = np.asarray(mean_b, dtype=np.float64)
    cov_a = np.asarray(cov_a, dtype=np.float64)
    cov_b = np.asarray(cov_b, dtype=np.float64)

    covariance = 0.5 * (cov_a + cov_b)
    eye = np.eye(covariance.shape[0], dtype=np.float64)
    covariance = covariance + regularizer * eye
    cov_a = cov_a + regularizer * eye
    cov_b = cov_b + regularizer * eye

    diff = (mean_a - mean_b).reshape(-1, 1)
    inv_covariance = np.linalg.pinv(covariance)
    term_a = 0.125 * float(diff.T @ inv_covariance @ diff)
    det_covariance = max(float(np.linalg.det(covariance)), regularizer)
    det_a = max(float(np.linalg.det(cov_a)), regularizer)
    det_b = max(float(np.linalg.det(cov_b)), regularizer)
    term_b = 0.5 * math.log(det_covariance / math.sqrt(det_a * det_b))
    return float(term_a + term_b)
