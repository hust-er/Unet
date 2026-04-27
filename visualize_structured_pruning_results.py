import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import config1 as config
from archs_true import UNet as DenseUNet
from dataset import SegmentationDataset
from unet_cut import UNetCut, build_model_from_low_impact_results, load_drop_map_from_low_impact_results
from unet_cut import make_keep_map_from_drop_map


def extract_logits(output):
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def load_checkpoint_state(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def confusion_from_binary_masks(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = pred.astype(np.int64).reshape(-1)
    target = target.astype(np.int64).reshape(-1)
    confusion = np.zeros((2, 2), dtype=np.int64)
    for target_value in (0, 1):
        for pred_value in (0, 1):
            confusion[target_value, pred_value] = int(((target == target_value) & (pred == pred_value)).sum())
    return confusion


def metrics_from_confusion(confusion: np.ndarray, eps: float = 1e-7) -> Dict[str, float]:
    confusion = confusion.astype(np.float64)
    total = confusion.sum()
    pixel_accuracy = float(np.trace(confusion) / (total + eps))
    union = confusion.sum(axis=1) + confusion.sum(axis=0) - np.diag(confusion)
    iou_per_class = (np.diag(confusion) + eps) / (union + eps)
    return {
        "pixel_accuracy": pixel_accuracy,
        "mean_iou": float(iou_per_class.mean()),
        "background_iou": float(iou_per_class[0]),
        "foreground_iou": float(iou_per_class[1]),
    }


def select_reference_image(dataset: SegmentationDataset) -> Tuple[int, Dict[str, float]]:
    best_index = 0
    best_ratio = -1.0
    best_pixels = -1
    for index in range(len(dataset)):
        _, mask_tensor = dataset[index]
        foreground_pixels = int((mask_tensor[0].numpy() >= 0.5).sum())
        foreground_ratio = foreground_pixels / float(mask_tensor.shape[-1] * mask_tensor.shape[-2])
        if foreground_ratio > best_ratio:
            best_ratio = foreground_ratio
            best_pixels = foreground_pixels
            best_index = index
    return best_index, {
        "selection_reason": "largest_foreground_mask",
        "foreground_ratio": best_ratio,
        "foreground_pixels": best_pixels,
    }


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    filenames: List[str],
) -> Tuple[Dict[str, Dict], Dict[str, np.ndarray]]:
    model.eval()
    per_sample: Dict[str, Dict] = {}
    predictions: Dict[str, np.ndarray] = {}
    aggregate_confusion = np.zeros((2, 2), dtype=np.int64)
    offset = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = extract_logits(model(images))
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long().cpu().numpy()[:, 0]
        mask_np = (masks.cpu().numpy()[:, 0] >= 0.5).astype(np.int64)

        batch_size = preds.shape[0]
        batch_names = filenames[offset : offset + batch_size]
        offset += batch_size

        for batch_index, sample_name in enumerate(batch_names):
            confusion = confusion_from_binary_masks(preds[batch_index], mask_np[batch_index])
            sample_metrics = metrics_from_confusion(confusion)
            per_sample[sample_name] = sample_metrics
            predictions[sample_name] = preds[batch_index].astype(np.uint8)
            aggregate_confusion += confusion

    return {
        "overall": metrics_from_confusion(aggregate_confusion),
        "per_sample": per_sample,
    }, predictions


def build_models(args, device: torch.device):
    dense_model = DenseUNet(input_channels=config.IN_CHANNELS, num_classes=config.NUM_CLASSES).to(device)
    dense_model.load_state_dict(load_checkpoint_state(Path(args.dense_checkpoint), device), strict=True)

    zero_shot_model = build_model_from_low_impact_results(
        low_impact_root=Path(args.low_impact_root),
        checkpoint_path=Path(args.dense_checkpoint),
        input_channels=config.IN_CHANNELS,
        num_classes=config.NUM_CLASSES,
        map_location=device,
        stages=None,
    ).to(device)

    drop_map = load_drop_map_from_low_impact_results(Path(args.low_impact_root))
    keep_map = make_keep_map_from_drop_map(drop_map)
    finetuned_model = UNetCut(
        input_channels=config.IN_CHANNELS,
        num_classes=config.NUM_CLASSES,
        keep_map=keep_map,
    ).to(device)
    finetuned_model.load_state_dict(load_checkpoint_state(Path(args.finetuned_checkpoint), device), strict=True)
    return dense_model, zero_shot_model, finetuned_model, drop_map


def overlay_panel(
    ax,
    image_rgb: np.ndarray,
    primary_mask: np.ndarray,
    primary_color: str,
    baseline_mask: np.ndarray = None,
    baseline_color: str = "lime",
    changed_mask: np.ndarray = None,
):
    ax.imshow(image_rgb, cmap="gray")
    if changed_mask is not None and changed_mask.any():
        overlay = np.zeros((*changed_mask.shape, 4), dtype=np.float32)
        overlay[..., 0] = 0.75
        overlay[..., 1] = 0.10
        overlay[..., 2] = 0.10
        overlay[..., 3] = changed_mask.astype(np.float32) * 0.38
        ax.imshow(overlay, interpolation="nearest")
    if baseline_mask is not None:
        ax.contour(baseline_mask.astype(float), levels=[0.5], colors=[baseline_color], linewidths=1.4)
    ax.contour(primary_mask.astype(float), levels=[0.5], colors=[primary_color], linewidths=1.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def render_compare_figure(
    image_rgb: np.ndarray,
    gt_mask: np.ndarray,
    baseline_pred: np.ndarray,
    zero_shot_pred: np.ndarray,
    finetuned_pred: np.ndarray,
    reference_name: str,
    zero_shot_stats: Dict[str, float],
    finetuned_stats: Dict[str, float],
    pruned_channel_count: int,
    output_path: Path,
) -> None:
    zero_shot_changed = baseline_pred != zero_shot_pred
    fig, axes = plt.subplots(
        1,
        6,
        figsize=(20, 4.4),
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1.1]},
    )

    axes[0].imshow(image_rgb)
    axes[0].set_title("input", fontsize=16)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for spine in axes[0].spines.values():
        spine.set_visible(False)

    axes[1].imshow(gt_mask, cmap="gray")
    axes[1].set_title("mask", fontsize=16)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    for spine in axes[1].spines.values():
        spine.set_visible(False)

    overlay_panel(axes[2], image_rgb, baseline_pred, primary_color="lime")
    axes[2].set_title("baseline pred", fontsize=16)

    overlay_panel(
        axes[3],
        image_rgb,
        zero_shot_pred,
        primary_color="cyan",
        changed_mask=zero_shot_changed,
    )
    axes[3].set_title("structured pruned", fontsize=16)

    overlay_panel(
        axes[4],
        image_rgb,
        finetuned_pred,
        primary_color="orange",
        baseline_mask=baseline_pred,
        baseline_color="lime",
    )
    axes[4].set_title("retrained pruned", fontsize=16)

    axes[5].axis("off")
    text_lines = [
        f"reference: {reference_name}",
        "",
        "zero-shot structured",
        f"delta_mean_iou: {zero_shot_stats['delta_mean_iou']:.4f}",
        f"max_per_sample_delta: {zero_shot_stats['max_per_sample_delta_mean_iou']:.4f}",
        f"ref_change_ratio: {zero_shot_stats['reference_prediction_change_ratio']:.4f}",
        f"foreground_iou: {zero_shot_stats['foreground_iou']:.4f}",
        "",
        "retrained structured",
        f"delta_mean_iou: {finetuned_stats['delta_mean_iou']:.4f}",
        f"max_per_sample_delta: {finetuned_stats['max_per_sample_delta_mean_iou']:.4f}",
        f"ref_change_ratio: {finetuned_stats['reference_prediction_change_ratio']:.4f}",
        f"foreground_iou: {finetuned_stats['foreground_iou']:.4f}",
        "",
        f"pruned_channels: {pruned_channel_count}",
    ]
    axes[5].text(0.0, 1.0, "\n".join(text_lines), va="top", ha="left", fontsize=13, family="monospace")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize structured pruning results.")
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument(
        "--low-impact-root",
        default=str(Path("out_low_impact_group_search") / "u0_bs16_final"),
    )
    parser.add_argument(
        "--dense-checkpoint",
        default=config.CHECKPOINT_PATH_FINAL,
    )
    parser.add_argument(
        "--finetuned-checkpoint",
        default=str(Path("checkpoints_inclusion") / "u0_bs16_cut_all_retrain_best.pth"),
    )
    parser.add_argument(
        "--output",
        default=str(Path("plots_inclusion") / "u0_bs16_structured_pruning_compare.png"),
    )
    parser.add_argument(
        "--summary",
        default=str(Path("plots_inclusion") / "u0_bs16_structured_pruning_compare_summary.json"),
    )
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    dataset = SegmentationDataset(config.TEST_IMG_DIR, config.TEST_MASK_DIR, transform=None)
    loader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    dense_model, zero_shot_model, finetuned_model, drop_map = build_models(args, device)

    baseline_result, baseline_predictions = collect_predictions(dense_model, loader, device, dataset.filenames)
    zero_shot_result, zero_shot_predictions = collect_predictions(zero_shot_model, loader, device, dataset.filenames)
    finetuned_result, finetuned_predictions = collect_predictions(finetuned_model, loader, device, dataset.filenames)

    reference_index, reference_selection = select_reference_image(dataset)
    reference_name = dataset.filenames[reference_index]
    image_tensor, mask_tensor = dataset[reference_index]
    image_rgb = np.transpose(image_tensor.numpy(), (1, 2, 0))
    gt_mask = mask_tensor[0].numpy()
    baseline_pred = baseline_predictions[reference_name]
    zero_shot_pred = zero_shot_predictions[reference_name]
    finetuned_pred = finetuned_predictions[reference_name]

    zero_shot_deltas = {
        sample_name: baseline_result["per_sample"][sample_name]["mean_iou"] - zero_shot_result["per_sample"][sample_name]["mean_iou"]
        for sample_name in dataset.filenames
    }
    finetuned_deltas = {
        sample_name: baseline_result["per_sample"][sample_name]["mean_iou"] - finetuned_result["per_sample"][sample_name]["mean_iou"]
        for sample_name in dataset.filenames
    }

    zero_shot_stats = {
        "delta_mean_iou": baseline_result["overall"]["mean_iou"] - zero_shot_result["overall"]["mean_iou"],
        "max_per_sample_delta_mean_iou": max(zero_shot_deltas.values()),
        "reference_prediction_change_ratio": float((baseline_pred != zero_shot_pred).mean()),
        "foreground_iou": zero_shot_result["per_sample"][reference_name]["foreground_iou"],
    }
    finetuned_stats = {
        "delta_mean_iou": baseline_result["overall"]["mean_iou"] - finetuned_result["overall"]["mean_iou"],
        "max_per_sample_delta_mean_iou": max(finetuned_deltas.values()),
        "reference_prediction_change_ratio": float((baseline_pred != finetuned_pred).mean()),
        "foreground_iou": finetuned_result["per_sample"][reference_name]["foreground_iou"],
    }

    pruned_channel_count = sum(len(indices) for indices in drop_map.values())

    render_compare_figure(
        image_rgb=image_rgb,
        gt_mask=gt_mask,
        baseline_pred=baseline_pred,
        zero_shot_pred=zero_shot_pred,
        finetuned_pred=finetuned_pred,
        reference_name=reference_name,
        zero_shot_stats=zero_shot_stats,
        finetuned_stats=finetuned_stats,
        pruned_channel_count=pruned_channel_count,
        output_path=Path(args.output),
    )

    summary = {
        "reference_image": reference_name,
        "reference_selection": reference_selection,
        "baseline_overall": baseline_result["overall"],
        "zero_shot_structured": zero_shot_stats,
        "retrained_structured": finetuned_stats,
        "pruned_channel_count": pruned_channel_count,
        "dense_checkpoint": str(Path(args.dense_checkpoint).resolve()),
        "finetuned_checkpoint": str(Path(args.finetuned_checkpoint).resolve()),
        "output_png": str(Path(args.output).resolve()),
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
