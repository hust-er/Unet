import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

import config1 as config
from analysis_runtime_utils import (
    build_dataset,
    build_loader,
    infer_stage_channel_count,
    resolve_checkpoint_path,
    save_csv,
    set_seed,
)
from dataset import SegmentationDataset
from losses import get_loss_fn
from low_impact_channel_group_search import (
    compute_reference_change_metrics,
    draw_binary_contour,
    pick_reference_image,
)
from mean_experiment_utils import (
    attach_delta_columns,
    build_stage_mask,
    dataset_filenames,
    evaluate_stage_intervention,
    forward_unet_with_stage_masks,
    load_image_and_mask,
    parse_stage_spec,
    write_json,
    write_method_bundle,
)
from metrics import compute_metrics_from_logits
from model_utils import load_model_from_checkpoint


DEFAULT_STAGE_SPEC = "e1+e2+e3+e4+e5+d1+d2+d3+d4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mask-based branch/channel pruning experiment driven by the discovered low-impact groups."
    )
    parser.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH_FINAL, help="Checkpoint file.")
    parser.add_argument(
        "--low-impact-root",
        type=str,
        default=None,
        help="Existing low-impact result root. Default: out_low_impact_group_search/<checkpoint_stem>.",
    )
    parser.add_argument("--stage", type=str, default=DEFAULT_STAGE_SPEC, help="Stage spec, for example 'd1' or 'e3+d2'.")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="cpu or cuda.")
    parser.add_argument("--batch-size", type=int, default=8, help="Evaluation batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--eval-image-dir", type=str, default=config.TEST_IMG_DIR, help="Evaluation image directory.")
    parser.add_argument("--eval-mask-dir", type=str, default=config.TEST_MASK_DIR, help="Evaluation mask directory.")
    parser.add_argument("--eval-split", type=str, default="all", choices=["all", "train", "val"], help="Optional split within the eval directory.")
    parser.add_argument("--split-seed", type=int, default=config.INITIALIZATION_SEED, help="Seed used for train/val split selection.")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train ratio used for split selection.")
    parser.add_argument("--reference-image", type=str, default=None, help="Optional reference image file name.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap on eval images.")
    parser.add_argument(
        "--prune-set",
        type=str,
        default="low_impact_group",
        choices=["low_impact_group", "complement"],
        help="Which channel set to prune based on the low-impact results.",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=0,
        help="Optional number of finetuning epochs after pruning. 0 means evaluate only.",
    )
    parser.add_argument("--finetune-batch-size", type=int, default=8, help="Finetuning batch size.")
    parser.add_argument("--finetune-num-workers", type=int, default=0, help="Finetuning DataLoader workers.")
    parser.add_argument("--train-image-dir", type=str, default=config.TRAIN_IMG_DIR, help="Training image directory.")
    parser.add_argument("--train-mask-dir", type=str, default=config.TRAIN_MASK_DIR, help="Training mask directory.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on finetuning images.")
    parser.add_argument("--train-split-ratio", type=float, default=0.9, help="Train split ratio for finetuning.")
    parser.add_argument("--lr", type=float, default=config.LR, help="Finetuning learning rate.")
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY, help="Finetuning weight decay.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Segmentation threshold.")
    parser.add_argument("--output-dir", type=str, default="out_cut_branch", help="Top-level output directory.")
    return parser.parse_args()


def resolve_low_impact_root(low_impact_root_arg: Optional[str], checkpoint_path: Path) -> Path:
    if low_impact_root_arg:
        low_root = Path(low_impact_root_arg).expanduser()
        if not low_root.is_absolute():
            low_root = Path.cwd() / low_root
        return low_root.resolve()
    return (Path.cwd() / "out_low_impact_group_search" / checkpoint_path.stem).resolve()


def load_json(path: Path) -> Dict[str, object]:
    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_output_root(output_dir: str, checkpoint_path: Path, stage_spec: str, prune_set: str) -> Path:
    root = Path(output_dir) / checkpoint_path.stem / f"{stage_spec}_{prune_set}"
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def build_prune_map(
    low_impact_root: Path,
    stage_names: Sequence[str],
    model: torch.nn.Module,
    device: torch.device,
    prune_set: str,
) -> Dict[str, List[int]]:
    prune_map: Dict[str, List[int]] = {}
    for stage_name in stage_names:
        summary_path = low_impact_root / stage_name / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing low-impact summary for stage {stage_name}: {summary_path}")
        payload = load_json(summary_path)
        low_group_channels = [int(index) for index in payload["group_summary"]["channel_indices_zero_based"]]
        channel_count = infer_stage_channel_count(model, stage_name, device)
        low_group_set = set(low_group_channels)
        if prune_set == "low_impact_group":
            selected = sorted(low_group_set)
        else:
            selected = [channel_index for channel_index in range(channel_count) if channel_index not in low_group_set]
        prune_map[stage_name] = [int(channel_index) for channel_index in selected]
    return prune_map


def stage_mask_map_from_prune_map(
    model: torch.nn.Module,
    device: torch.device,
    prune_map: Dict[str, Sequence[int]],
) -> Dict[str, torch.Tensor]:
    stage_masks: Dict[str, torch.Tensor] = {}
    for stage_name, zero_channels in prune_map.items():
        channel_count = infer_stage_channel_count(model, stage_name, device)
        stage_masks[stage_name] = build_stage_mask(
            num_channels=channel_count,
            device=device,
            zero_channels=zero_channels,
            scale_by_channel=None,
        )
    return stage_masks


def predict_reference_with_prune_map(
    model: torch.nn.Module,
    image_path: Path,
    device: torch.device,
    threshold: float,
    prune_map: Optional[Dict[str, Sequence[int]]] = None,
) -> Dict[str, np.ndarray]:
    image_array = np.asarray(plt.imread(str(image_path)), dtype=np.float32)
    if image_array.max() > 1.0:
        image_array = image_array / 255.0
    if image_array.ndim == 2:
        image_array = np.repeat(image_array[:, :, None], 3, axis=2)
    if image_array.shape[2] > 3:
        image_array = image_array[:, :, :3]

    image_tensor = torch.from_numpy(np.ascontiguousarray(image_array.transpose(2, 0, 1))).unsqueeze(0).to(device)
    stage_masks = None
    if prune_map:
        stage_masks = stage_mask_map_from_prune_map(model, device, prune_map)

    logits = forward_unet_with_stage_masks(model, image_tensor, stage_masks=stage_masks)
    probability = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
    prediction = (probability >= float(threshold)).astype(np.float32)
    return {"image": image_array, "probability": probability, "prediction": prediction}


def build_metric_row(
    label: str,
    baseline_metrics: Dict[str, object],
    ablated_metrics: Dict[str, object],
    sample_summary: Dict[str, object],
    reference_change: Dict[str, object],
    prune_map: Dict[str, Sequence[int]],
) -> Dict[str, object]:
    return {
        "variant": label,
        "pruned_stage_count": int(len(prune_map)),
        "pruned_channel_count_total": int(sum(len(indices) for indices in prune_map.values())),
        "prune_map": {stage_name: list(indices) for stage_name, indices in prune_map.items()},
        "baseline_mean_iou": float(baseline_metrics["mean_iou"]),
        "ablated_mean_iou": float(ablated_metrics["mean_iou"]),
        "delta_mean_iou": float(baseline_metrics["mean_iou"] - ablated_metrics["mean_iou"]),
        "baseline_foreground_iou": float(baseline_metrics["foreground_iou"]),
        "ablated_foreground_iou": float(ablated_metrics["foreground_iou"]),
        "delta_foreground_iou": float(baseline_metrics["foreground_iou"] - ablated_metrics["foreground_iou"]),
        "baseline_pixel_accuracy": float(baseline_metrics["pixel_accuracy"]),
        "ablated_pixel_accuracy": float(ablated_metrics["pixel_accuracy"]),
        "delta_pixel_accuracy": float(baseline_metrics["pixel_accuracy"] - ablated_metrics["pixel_accuracy"]),
        "max_per_sample_delta_mean_iou": float(sample_summary["max_per_sample_delta_mean_iou"]),
        "worst_sample_by_mean_iou": str(sample_summary["worst_sample_by_mean_iou"]),
        "max_per_sample_delta_foreground_iou": float(sample_summary["max_per_sample_delta_foreground_iou"]),
        "worst_sample_by_foreground_iou": str(sample_summary["worst_sample_by_foreground_iou"]),
        "max_per_sample_delta_pixel_accuracy": float(sample_summary["max_per_sample_delta_pixel_accuracy"]),
        "worst_sample_by_pixel_accuracy": str(sample_summary["worst_sample_by_pixel_accuracy"]),
        "reference_prediction_change_ratio": float(reference_change["reference_prediction_change_ratio"]),
        "reference_probability_abs_diff_mean": float(reference_change["reference_probability_abs_diff_mean"]),
        "reference_probability_abs_diff_max": float(reference_change["reference_probability_abs_diff_max"]),
        "reference_output_iou_vs_baseline": float(reference_change["reference_output_iou_vs_baseline"]),
    }


def merge_per_sample_rows(
    pruned_rows: Sequence[Dict[str, object]],
    prefix: str,
) -> List[Dict[str, object]]:
    merged: List[Dict[str, object]] = []
    for row in pruned_rows:
        merged.append(
            {
                "sample_name": str(row["sample_name"]),
                f"delta_mean_iou_{prefix}": float(row[f"delta_mean_iou_{prefix}"]),
                f"delta_foreground_iou_{prefix}": float(row[f"delta_foreground_iou_{prefix}"]),
                f"delta_pixel_accuracy_{prefix}": float(row[f"delta_pixel_accuracy_{prefix}"]),
            }
        )
    return merged


def combine_per_sample_tables(
    zero_shot_rows: Sequence[Dict[str, object]],
    finetuned_rows: Optional[Sequence[Dict[str, object]]] = None,
) -> List[Dict[str, object]]:
    merged_by_name = {str(row["sample_name"]): dict(row) for row in zero_shot_rows}
    if finetuned_rows:
        for row in finetuned_rows:
            merged_by_name.setdefault(str(row["sample_name"]), {"sample_name": str(row["sample_name"])})
            merged_by_name[str(row["sample_name"])].update(row)
    return [merged_by_name[name] for name in sorted(merged_by_name.keys())]


def save_prune_compare_figure(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    baseline_prediction: np.ndarray,
    zero_shot_prediction: np.ndarray,
    zero_shot_row: Dict[str, object],
    save_path: Path,
    finetuned_prediction: Optional[np.ndarray] = None,
    finetuned_row: Optional[Dict[str, object]] = None,
) -> None:
    panels = 5 if finetuned_prediction is None else 6
    fig, axes = plt.subplots(1, panels, figsize=(4.0 * panels, 3.8))

    axes[0].imshow(image_array)
    axes[0].set_title("input")
    axes[0].axis("off")

    axes[1].imshow(mask_array, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title("mask")
    axes[1].axis("off")

    axes[2].imshow(image_array)
    draw_binary_contour(axes[2], baseline_prediction, color="lime", linewidth=1.0)
    axes[2].set_title("baseline pred")
    axes[2].axis("off")

    zero_shot_changed = np.not_equal(zero_shot_prediction >= 0.5, baseline_prediction >= 0.5).astype(np.float32)
    axes[3].imshow(image_array)
    axes[3].imshow(zero_shot_changed, cmap="Reds", alpha=0.35, vmin=0.0, vmax=1.0)
    draw_binary_contour(axes[3], baseline_prediction, color="lime", linewidth=0.9)
    draw_binary_contour(axes[3], zero_shot_prediction, color="cyan", linewidth=0.9)
    axes[3].set_title("pruned pred")
    axes[3].axis("off")

    if finetuned_prediction is None:
        info_axis = axes[4]
    else:
        finetuned_changed = np.not_equal(finetuned_prediction >= 0.5, baseline_prediction >= 0.5).astype(np.float32)
        axes[4].imshow(image_array)
        axes[4].imshow(finetuned_changed, cmap="Reds", alpha=0.35, vmin=0.0, vmax=1.0)
        draw_binary_contour(axes[4], baseline_prediction, color="lime", linewidth=0.9)
        draw_binary_contour(axes[4], finetuned_prediction, color="orange", linewidth=0.9)
        axes[4].set_title("finetuned pred")
        axes[4].axis("off")
        info_axis = axes[5]

    info_axis.axis("off")
    lines = [
        "zero-shot pruned",
        f"delta_mean_iou: {float(zero_shot_row['delta_mean_iou']):.4f}",
        f"max_per_sample_delta: {float(zero_shot_row['max_per_sample_delta_mean_iou']):.4f}",
        f"ref_change_ratio: {float(zero_shot_row['reference_prediction_change_ratio']):.4f}",
        f"pruned_channels: {int(zero_shot_row['pruned_channel_count_total'])}",
    ]
    if finetuned_row is not None:
        lines.extend(
            [
                "",
                "finetuned pruned",
                f"delta_mean_iou: {float(finetuned_row['delta_mean_iou']):.4f}",
                f"max_per_sample_delta: {float(finetuned_row['max_per_sample_delta_mean_iou']):.4f}",
                f"ref_change_ratio: {float(finetuned_row['reference_prediction_change_ratio']):.4f}",
            ]
        )
    info_axis.text(0.02, 0.98, "\n".join(lines), ha="left", va="top", fontsize=11, family="monospace")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_split_indices(n_total: int, split_seed: int, train_ratio: float) -> Tuple[List[int], List[int]]:
    n_train = max(1, int(n_total * float(train_ratio)))
    n_train = min(n_train, n_total - 1) if n_total > 1 else n_total
    generator = torch.Generator().manual_seed(int(split_seed))
    perm = torch.randperm(n_total, generator=generator).tolist()
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]
    return train_idx, val_idx


def build_finetune_loaders(
    image_dir: str,
    mask_dir: str,
    seed: int,
    train_ratio: float,
    batch_size: int,
    num_workers: int,
    max_samples: Optional[int],
) -> Tuple[DataLoader, DataLoader]:
    full_dataset = SegmentationDataset(image_dir=image_dir, mask_dir=mask_dir, filenames=None, transform=None)
    indices = list(range(len(full_dataset)))
    if max_samples is not None and int(max_samples) < len(indices):
        rng = np.random.default_rng(int(seed))
        rng.shuffle(indices)
        indices = sorted(indices[: int(max_samples)])

    if len(indices) <= 1:
        train_subset = Subset(full_dataset, indices)
        val_subset = Subset(full_dataset, indices)
    else:
        train_local, val_local = make_split_indices(len(indices), split_seed=seed, train_ratio=train_ratio)
        train_subset = Subset(full_dataset, [indices[index] for index in train_local])
        val_subset = Subset(full_dataset, [indices[index] for index in val_local])

    train_loader = DataLoader(
        train_subset,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def run_one_epoch_with_masks(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: Optional[optim.Optimizer],
    loss_fn,
    device: torch.device,
    num_classes: int,
    threshold: float,
    stage_masks: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_pix_acc = 0.0
    total_miou = 0.0
    count = 0

    iterator = tqdm(loader, desc="Finetune" if is_train else "Val", leave=False)
    for images, masks in iterator:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad()

        logits = forward_unet_with_stage_masks(model, images, stage_masks=stage_masks)
        loss = loss_fn(logits, masks)

        if is_train:
            loss.backward()
            optimizer.step()

        pix_acc, miou, _ = compute_metrics_from_logits(logits, masks, num_classes=num_classes, threshold=threshold)
        total_loss += float(loss.item()) * images.size(0)
        total_pix_acc += float(pix_acc)
        total_miou += float(miou)
        count += 1

    return {
        "loss": total_loss / max(1, len(loader.dataset)),
        "pixel_accuracy": total_pix_acc / max(1, count),
        "mean_iou": total_miou / max(1, count),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    low_impact_root = resolve_low_impact_root(args.low_impact_root, checkpoint_path)
    stage_names = parse_stage_spec(args.stage)
    output_root = resolve_output_root(args.output_dir, checkpoint_path, args.stage, args.prune_set)

    device = torch.device(args.device)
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

    prune_map = build_prune_map(
        low_impact_root=low_impact_root,
        stage_names=stage_names,
        model=model,
        device=device,
        prune_set=args.prune_set,
    )
    stage_masks = stage_mask_map_from_prune_map(model=model, device=device, prune_map=prune_map)

    eval_dataset = build_dataset(
        args.eval_image_dir,
        args.eval_mask_dir,
        args.max_eval_samples,
        args.seed,
        split=args.eval_split,
        split_seed=args.split_seed,
        train_ratio=args.train_ratio,
    )
    eval_loader = build_loader(eval_dataset, args.batch_size, args.num_workers)
    eval_filenames = dataset_filenames(eval_dataset)

    image_dir = Path(args.eval_image_dir)
    mask_dir = Path(args.eval_mask_dir)
    reference_name, reference_meta = pick_reference_image(image_dir, mask_dir, args.reference_image, eval_filenames)
    reference_image_path = image_dir / reference_name
    reference_mask_path = mask_dir / reference_name
    reference_image_array, reference_mask_array = load_image_and_mask(reference_image_path, reference_mask_path)

    baseline_prediction = predict_reference_with_prune_map(
        model=model,
        image_path=reference_image_path,
        device=device,
        threshold=args.threshold,
        prune_map=None,
    )
    pruned_prediction = predict_reference_with_prune_map(
        model=model,
        image_path=reference_image_path,
        device=device,
        threshold=args.threshold,
        prune_map=prune_map,
    )

    baseline_metrics, baseline_per_sample = evaluate_stage_intervention(
        model=model,
        loader=eval_loader,
        filenames=eval_filenames,
        device=device,
        threshold=args.threshold,
        zero_channels_by_stage=None,
    )
    pruned_metrics, pruned_per_sample = evaluate_stage_intervention(
        model=model,
        loader=eval_loader,
        filenames=eval_filenames,
        device=device,
        threshold=args.threshold,
        zero_channels_by_stage=prune_map,
    )
    pruned_delta_rows, pruned_sample_summary = summarize_pruned_deltas(
        baseline_per_sample=baseline_per_sample,
        pruned_per_sample=pruned_per_sample,
        prefix="zero_shot",
    )
    pruned_reference_change = compute_reference_change_metrics(
        baseline_probability=baseline_prediction["probability"],
        baseline_prediction=baseline_prediction["prediction"],
        ablated_probability=pruned_prediction["probability"],
        ablated_prediction=pruned_prediction["prediction"],
    )
    zero_shot_row = build_metric_row(
        label="zero_shot_pruned",
        baseline_metrics=baseline_metrics,
        ablated_metrics=pruned_metrics,
        sample_summary=pruned_sample_summary,
        reference_change=pruned_reference_change,
        prune_map=prune_map,
    )

    metrics_rows: List[Dict[str, object]] = [zero_shot_row]
    per_sample_rows = merge_per_sample_rows(pruned_delta_rows, prefix="zero_shot")
    finetune_history_rows: List[Dict[str, object]] = []
    finetuned_row: Optional[Dict[str, object]] = None
    finetuned_prediction_map: Optional[Dict[str, np.ndarray]] = None

    best_ckpt_path = output_root / "pruned_best.pth"
    final_ckpt_path = output_root / "pruned_last.pth"

    if int(args.finetune_epochs) > 0:
        train_loader, val_loader = build_finetune_loaders(
            image_dir=args.train_image_dir,
            mask_dir=args.train_mask_dir,
            seed=args.seed,
            train_ratio=args.train_split_ratio,
            batch_size=args.finetune_batch_size,
            num_workers=args.finetune_num_workers,
            max_samples=args.max_train_samples,
        )
        loss_fn = get_loss_fn(num_classes=config.NUM_CLASSES, use_dice=True, dice_weight=0.5)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        best_val_miou = -math.inf
        best_state_dict = None

        for epoch in range(1, int(args.finetune_epochs) + 1):
            train_stats = run_one_epoch_with_masks(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device=device,
                num_classes=config.NUM_CLASSES,
                threshold=args.threshold,
                stage_masks=stage_masks,
            )
            val_stats = run_one_epoch_with_masks(
                model=model,
                loader=val_loader,
                optimizer=None,
                loss_fn=loss_fn,
                device=device,
                num_classes=config.NUM_CLASSES,
                threshold=args.threshold,
                stage_masks=stage_masks,
            )
            finetune_history_rows.append(
                {
                    "epoch": int(epoch),
                    "train_loss": float(train_stats["loss"]),
                    "train_pixel_accuracy": float(train_stats["pixel_accuracy"]),
                    "train_mean_iou": float(train_stats["mean_iou"]),
                    "val_loss": float(val_stats["loss"]),
                    "val_pixel_accuracy": float(val_stats["pixel_accuracy"]),
                    "val_mean_iou": float(val_stats["mean_iou"]),
                }
            )
            print(
                f"[finetune] epoch {epoch}/{args.finetune_epochs}: "
                f"train_mIoU={train_stats['mean_iou']:.4f}, val_mIoU={val_stats['mean_iou']:.4f}"
            )
            if float(val_stats["mean_iou"]) > best_val_miou:
                best_val_miou = float(val_stats["mean_iou"])
                best_state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                torch.save(
                    {
                        "model_state_dict": best_state_dict,
                        "prune_map": prune_map,
                        "epoch": int(epoch),
                        "best_val_miou": float(best_val_miou),
                    },
                    best_ckpt_path,
                )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "prune_map": prune_map,
                "epoch": int(args.finetune_epochs),
            },
            final_ckpt_path,
        )

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict, strict=False)
        model.eval()

        finetuned_prediction_map = predict_reference_with_prune_map(
            model=model,
            image_path=reference_image_path,
            device=device,
            threshold=args.threshold,
            prune_map=prune_map,
        )
        finetuned_metrics, finetuned_per_sample = evaluate_stage_intervention(
            model=model,
            loader=eval_loader,
            filenames=eval_filenames,
            device=device,
            threshold=args.threshold,
            zero_channels_by_stage=prune_map,
        )
        finetuned_delta_rows, finetuned_sample_summary = summarize_pruned_deltas(
            baseline_per_sample=baseline_per_sample,
            pruned_per_sample=finetuned_per_sample,
            prefix="finetuned",
        )
        finetuned_reference_change = compute_reference_change_metrics(
            baseline_probability=baseline_prediction["probability"],
            baseline_prediction=baseline_prediction["prediction"],
            ablated_probability=finetuned_prediction_map["probability"],
            ablated_prediction=finetuned_prediction_map["prediction"],
        )
        finetuned_row = build_metric_row(
            label="finetuned_pruned",
            baseline_metrics=baseline_metrics,
            ablated_metrics=finetuned_metrics,
            sample_summary=finetuned_sample_summary,
            reference_change=finetuned_reference_change,
            prune_map=prune_map,
        )
        metrics_rows.append(finetuned_row)
        per_sample_rows = combine_per_sample_tables(per_sample_rows, merge_per_sample_rows(finetuned_delta_rows, prefix="finetuned"))

    metrics_csv = output_root / "metrics.csv"
    per_sample_csv = output_root / "per_sample.csv"
    compare_png = output_root / "compare.png"
    history_csv = output_root / "ft_hist.csv"
    summary_json = output_root / "sum.json"

    save_csv(metrics_rows, metrics_csv)
    save_csv(per_sample_rows, per_sample_csv)
    if finetune_history_rows:
        save_csv(finetune_history_rows, history_csv)
    save_prune_compare_figure(
        image_array=reference_image_array,
        mask_array=reference_mask_array,
        baseline_prediction=baseline_prediction["prediction"],
        zero_shot_prediction=pruned_prediction["prediction"],
        zero_shot_row=zero_shot_row,
        save_path=compare_png,
        finetuned_prediction=None if finetuned_prediction_map is None else finetuned_prediction_map["prediction"],
        finetuned_row=finetuned_row,
    )

    summary_payload = {
        "method_name": "cut_branch mask-based pruning",
        "checkpoint": str(checkpoint_path),
        "prune_set": args.prune_set,
        "stage_spec": args.stage,
        "stage_names": stage_names,
        "reference_image": reference_name,
        "reference_selection": reference_meta,
        "baseline_metrics": baseline_metrics,
        "prune_map": {stage_name: list(indices) for stage_name, indices in prune_map.items()},
        "zero_shot_pruned": zero_shot_row,
        "finetune_epochs": int(args.finetune_epochs),
        "finetuned_pruned": finetuned_row,
        "key_outputs": {
            "metrics_csv": str(metrics_csv.resolve()),
            "per_sample_csv": str(per_sample_csv.resolve()),
            "compare_png": str(compare_png.resolve()),
            "history_csv": str(history_csv.resolve()) if finetune_history_rows else None,
            "best_checkpoint": str(best_ckpt_path.resolve()) if best_ckpt_path.exists() else None,
            "last_checkpoint": str(final_ckpt_path.resolve()) if final_ckpt_path.exists() else None,
        },
    }
    write_json(summary_json, summary_payload)
    write_method_bundle(
        output_dir=str(output_root),
        method_name="cut_branch mask-based pruning",
        principle_lines=[
            "Reuse the discovered low-impact groups or their complements as structured pruning targets.",
            "Keep the chosen channels permanently masked out during the whole forward path, then evaluate the pruned model before and optionally after finetuning.",
            "This is a mask-based pruning experiment: it studies whether the discovered channel sets can be removed with limited performance loss and whether finetuning can recover the loss.",
        ],
        summary_json=summary_json,
        extra_outputs={
            "wrapper_script": str(Path(__file__).resolve()),
            "low_impact_root": str(low_impact_root),
        },
    )
    print(
        f"[done] results saved to {output_root} | "
        f"zero_shot_delta_mean_iou={float(zero_shot_row['delta_mean_iou']):.4f}"
    )


def summarize_pruned_deltas(
    baseline_per_sample: Sequence[Dict[str, object]],
    pruned_per_sample: Sequence[Dict[str, object]],
    prefix: str,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    delta_rows = attach_delta_columns(baseline_per_sample, pruned_per_sample, prefix)
    if not delta_rows:
        return delta_rows, {
            "max_per_sample_delta_mean_iou": 0.0,
            "worst_sample_by_mean_iou": "",
            "max_per_sample_delta_foreground_iou": 0.0,
            "worst_sample_by_foreground_iou": "",
            "max_per_sample_delta_pixel_accuracy": 0.0,
            "worst_sample_by_pixel_accuracy": "",
        }

    mean_key = f"delta_mean_iou_{prefix}"
    fg_key = f"delta_foreground_iou_{prefix}"
    acc_key = f"delta_pixel_accuracy_{prefix}"
    worst_mean = max(delta_rows, key=lambda row: float(row[mean_key]))
    worst_fg = max(delta_rows, key=lambda row: float(row[fg_key]))
    worst_acc = max(delta_rows, key=lambda row: float(row[acc_key]))
    return delta_rows, {
        "max_per_sample_delta_mean_iou": float(worst_mean[mean_key]),
        "worst_sample_by_mean_iou": str(worst_mean["sample_name"]),
        "max_per_sample_delta_foreground_iou": float(worst_fg[fg_key]),
        "worst_sample_by_foreground_iou": str(worst_fg["sample_name"]),
        "max_per_sample_delta_pixel_accuracy": float(worst_acc[acc_key]),
        "worst_sample_by_pixel_accuracy": str(worst_acc["sample_name"]),
    }


if __name__ == "__main__":
    main()
