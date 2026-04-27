import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import config1 as config
from mean_experiment_utils import (
    attach_delta_columns,
    dataset_filenames,
    evaluate_stage_intervention,
    forward_unet_with_stage_masks,
    load_image_and_mask,
    parse_stage_spec,
    write_json,
    write_method_bundle,
)
from model_utils import load_model_from_checkpoint
from analysis_runtime_utils import (
    build_dataset,
    build_loader,
    infer_stage_channel_count,
    resolve_checkpoint_path,
    save_csv,
    set_seed,
)


DEFAULT_STAGE_SPEC = "e1+e2+e3+e4+e5+d1+d2+d3+d4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search one channel group per stage whose members are individually low-impact and remain low-impact when ablated together."
    )
    parser.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH_FINAL, help="Checkpoint file.")
    parser.add_argument("--stage", type=str, default=DEFAULT_STAGE_SPEC, help="Stage spec, for example 'e3+d2'.")
    parser.add_argument("--output-dir", type=str, default="out_low_impact_group_search", help="Top-level output directory.")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="cpu or cuda.")
    parser.add_argument("--batch-size", type=int, default=1, help="DataLoader batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--eval-image-dir", type=str, default=config.TEST_IMG_DIR, help="Evaluation image directory.")
    parser.add_argument("--eval-mask-dir", type=str, default=config.TEST_MASK_DIR, help="Evaluation mask directory.")
    parser.add_argument("--eval-split", type=str, default="all", choices=["all", "train", "val"], help="Optional split within the eval directory.")
    parser.add_argument("--split-seed", type=int, default=config.INITIALIZATION_SEED, help="Seed used for train/val split selection.")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train ratio used for split selection.")
    parser.add_argument("--reference-image", type=str, default=None, help="Optional reference image file name.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap on eval images.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Segmentation threshold.")
    parser.add_argument(
        "--low-impact-delta-iou-threshold",
        type=float,
        default=0.05,
        help="Hard threshold: every eval sample must keep delta mean IoU below this value for both single-channel and grouped ablations.",
    )
    parser.add_argument(
        "--single-change-ratio-threshold",
        type=float,
        default=0.01,
        help="Single-channel reference prediction changed-pixel ratio must stay below this value.",
    )
    parser.add_argument(
        "--group-change-ratio-threshold",
        type=float,
        default=0.02,
        help="Grouped reference prediction changed-pixel ratio must stay below this value.",
    )
    parser.add_argument(
        "--visual-top-k",
        type=int,
        default=8,
        help="How many selected member channels to show in the example figure.",
    )
    return parser.parse_args()


def resolve_output_root(output_dir: str, checkpoint_path: Path) -> Path:
    output_root = Path(output_dir) / checkpoint_path.stem
    output_root.mkdir(parents=True, exist_ok=True)
    return output_root


def pick_reference_image(
    image_dir: Path,
    mask_dir: Path,
    explicit_name: Optional[str],
    allowed_filenames: Optional[Sequence[str]] = None,
) -> Tuple[str, Dict[str, Union[str, float, int]]]:
    if explicit_name:
        image_path = image_dir / explicit_name
        mask_path = mask_dir / explicit_name
        if not image_path.exists():
            raise FileNotFoundError(f"Reference image not found: {image_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Reference mask not found: {mask_path}")
        mask_array = np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
        return explicit_name, {
            "selection_reason": "user_provided",
            "foreground_ratio": float((mask_array >= 0.5).mean()),
            "foreground_pixels": int((mask_array >= 0.5).sum()),
        }

    best_name = None
    best_ratio = -1.0
    best_pixels = -1
    if allowed_filenames is None:
        candidate_names = sorted(image_path.name for image_path in image_dir.iterdir() if image_path.is_file())
    else:
        candidate_names = sorted(str(file_name) for file_name in allowed_filenames)

    for candidate_name in candidate_names:
        image_path = image_dir / candidate_name
        if not image_path.is_file():
            continue
        mask_path = mask_dir / candidate_name
        if not mask_path.exists():
            continue
        mask_array = np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
        positive = mask_array >= 0.5
        ratio = float(positive.mean())
        pixels = int(positive.sum())
        if ratio > best_ratio or (abs(ratio - best_ratio) < 1e-8 and pixels > best_pixels):
            best_name = candidate_name
            best_ratio = ratio
            best_pixels = pixels

    if best_name is None:
        raise RuntimeError(f"No valid image-mask pair found under {image_dir} and {mask_dir}.")
    return best_name, {
        "selection_reason": "largest_foreground_mask",
        "foreground_ratio": best_ratio,
        "foreground_pixels": best_pixels,
    }


@torch.no_grad()
def predict_reference_output(
    model: torch.nn.Module,
    image_path: Path,
    device: torch.device,
    threshold: float,
    stage_name: Optional[str] = None,
    stage_channel_count: Optional[int] = None,
    zero_channels: Optional[Sequence[int]] = None,
) -> Dict[str, np.ndarray]:
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).to(device)

    stage_masks = None
    if stage_name is not None and zero_channels is not None:
        channel_count = int(stage_channel_count) if stage_channel_count is not None else infer_stage_channel_count(model, str(stage_name), device)
        mask = torch.ones((1, channel_count, 1, 1), dtype=torch.float32, device=device)
        if zero_channels:
            mask[:, list(zero_channels), :, :] = 0.0
        stage_masks = {str(stage_name): mask}

    logits = forward_unet_with_stage_masks(model, tensor, stage_masks=stage_masks)
    probability = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
    prediction = (probability >= float(threshold)).astype(np.float32)
    return {"image": image, "probability": probability, "prediction": prediction}


def binary_iou(left: np.ndarray, right: np.ndarray) -> float:
    left_bool = np.asarray(left >= 0.5, dtype=bool)
    right_bool = np.asarray(right >= 0.5, dtype=bool)
    union = np.logical_or(left_bool, right_bool).sum()
    if int(union) == 0:
        return 1.0
    intersection = np.logical_and(left_bool, right_bool).sum()
    return float(intersection / union)


def compute_reference_change_metrics(
    baseline_probability: np.ndarray,
    baseline_prediction: np.ndarray,
    ablated_probability: np.ndarray,
    ablated_prediction: np.ndarray,
) -> Dict[str, Union[int, float]]:
    abs_diff = np.abs(ablated_probability - baseline_probability)
    changed_pixels = np.not_equal(ablated_prediction >= 0.5, baseline_prediction >= 0.5)
    return {
        "reference_probability_abs_diff_mean": float(abs_diff.mean()),
        "reference_probability_abs_diff_max": float(abs_diff.max()),
        "reference_prediction_change_ratio": float(changed_pixels.mean()),
        "reference_changed_pixel_count": int(changed_pixels.sum()),
        "reference_output_iou_vs_baseline": float(binary_iou(baseline_prediction, ablated_prediction)),
        "reference_baseline_foreground_pixels": int((baseline_prediction >= 0.5).sum()),
        "reference_ablated_foreground_pixels": int((ablated_prediction >= 0.5).sum()),
    }


def effect_score(row: Dict[str, object]) -> float:
    delta_key = "max_per_sample_delta_mean_iou" if "max_per_sample_delta_mean_iou" in row else "delta_mean_iou"
    return (
        float(row[delta_key])
        + 2.0 * float(row["reference_prediction_change_ratio"])
        + float(row["reference_probability_abs_diff_mean"])
    )


def summarize_per_sample_delta(
    baseline_rows: Sequence[Dict[str, object]],
    ablated_rows: Sequence[Dict[str, object]],
    prefix: str,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    delta_rows = attach_delta_columns(baseline_rows, ablated_rows, prefix)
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


def draw_binary_contour(axis, binary_map: np.ndarray, color: str, linewidth: float = 1.0) -> None:
    if np.asarray(binary_map).max() < 0.5:
        return
    axis.contour(binary_map, levels=[0.5], colors=[color], linewidths=linewidth)


def save_reference_baseline_figure(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    baseline_prediction: np.ndarray,
    baseline_probability: np.ndarray,
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    axes[0].imshow(image_array)
    axes[0].set_title("input")
    axes[1].imshow(mask_array, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title("mask")
    axes[2].imshow(image_array)
    draw_binary_contour(axes[2], mask_array, color="white", linewidth=0.9)
    draw_binary_contour(axes[2], baseline_prediction, color="lime", linewidth=1.0)
    axes[2].set_title("baseline pred")
    axes[3].imshow(baseline_probability, cmap="magma", vmin=0.0, vmax=1.0)
    axes[3].set_title("baseline prob")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_channel_overview_plot(rows: Sequence[Dict[str, object]], stage_name: str, threshold: float, save_path: Path) -> None:
    if not rows:
        return

    ordered = sorted(rows, key=lambda row: int(row["channel_index_zero_based"]))
    indices = [int(row["channel_index_zero_based"]) for row in ordered]
    delta_iou = [float(row["max_per_sample_delta_mean_iou"]) for row in ordered]
    colors = ["#2ca02c" if bool(row["is_candidate_channel"]) else "#1f77b4" for row in ordered]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].scatter(indices, delta_iou, c=colors, s=20, alpha=0.85)
    axes[0].axhline(float(threshold), color="red", linestyle="--", linewidth=1.0)
    axes[0].set_title("single-channel max per-sample delta mean IoU")
    axes[0].set_xlabel("channel index")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    change_ratio = [float(row["reference_prediction_change_ratio"]) for row in ordered]
    axes[1].scatter(indices, change_ratio, c=colors, s=20, alpha=0.85)
    axes[1].set_title("reference prediction change ratio")
    axes[1].set_xlabel("channel index")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(f"{stage_name} low-impact candidate screening", fontsize=14)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_group_compare_figure(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    baseline_prediction: np.ndarray,
    grouped_prediction: np.ndarray,
    grouped_probability: np.ndarray,
    stage_name: str,
    save_path: Path,
) -> None:
    changed_pixels = np.not_equal(grouped_prediction >= 0.5, baseline_prediction >= 0.5).astype(np.float32)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6))
    axes[0].imshow(image_array)
    axes[0].set_title("input")
    axes[1].imshow(mask_array, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title("mask")
    axes[2].imshow(image_array)
    draw_binary_contour(axes[2], baseline_prediction, color="lime", linewidth=1.0)
    axes[2].set_title("baseline pred")
    axes[3].imshow(image_array)
    draw_binary_contour(axes[3], grouped_prediction, color="cyan", linewidth=1.0)
    axes[3].set_title("grouped pred")
    axes[4].imshow(grouped_probability, cmap="magma", vmin=0.0, vmax=1.0)
    axes[4].imshow(changed_pixels, cmap="Reds", alpha=0.35, vmin=0.0, vmax=1.0)
    axes[4].set_title("group prob + change")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"{stage_name} grouped low-impact ablation", fontsize=14)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_member_examples_figure(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    baseline_prediction: np.ndarray,
    selected_rows: Sequence[Dict[str, object]],
    ablated_outputs: Dict[int, Dict[str, np.ndarray]],
    stage_name: str,
    save_path: Path,
) -> None:
    panel_count = 3 + len(selected_rows)
    columns = min(20, max(4, int(np.ceil(np.sqrt(panel_count * 1.6)))))
    rows = max(1, int(np.ceil(panel_count / columns)))

    if panel_count <= 60:
        panel_width = 2.0
        panel_height = 2.2
        title_fontsize = 9
        dpi = 180
    elif panel_count <= 180:
        panel_width = 1.45
        panel_height = 1.65
        title_fontsize = 7
        dpi = 160
    else:
        panel_width = 1.1
        panel_height = 1.3
        title_fontsize = 5
        dpi = 140

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(max(12.0, columns * panel_width), max(4.2, rows * panel_height)),
    )
    flat_axes = np.atleast_1d(axes).reshape(-1)

    flat_axes[0].imshow(image_array)
    draw_binary_contour(flat_axes[0], mask_array, color="white", linewidth=0.9)
    flat_axes[0].set_title("input")
    flat_axes[0].axis("off")

    flat_axes[1].imshow(mask_array, cmap="gray", vmin=0.0, vmax=1.0)
    flat_axes[1].set_title("mask")
    flat_axes[1].axis("off")

    flat_axes[2].imshow(image_array)
    draw_binary_contour(flat_axes[2], baseline_prediction, color="lime", linewidth=1.0)
    flat_axes[2].set_title("baseline pred")
    flat_axes[2].axis("off")

    for axis, row in zip(flat_axes[3:], selected_rows):
        channel_index = int(row["channel_index_zero_based"])
        ablated_prediction = ablated_outputs[channel_index]["prediction"]
        changed_pixels = np.not_equal(ablated_prediction >= 0.5, baseline_prediction >= 0.5).astype(np.float32)
        axis.imshow(image_array)
        axis.imshow(changed_pixels, cmap="Reds", alpha=0.45, vmin=0.0, vmax=1.0)
        draw_binary_contour(axis, baseline_prediction, color="lime", linewidth=0.9)
        draw_binary_contour(axis, ablated_prediction, color="cyan", linewidth=0.9)
        if panel_count <= 100:
            title = (
                f"c{channel_index} | dIoU {float(row['delta_mean_iou']):.3f}\n"
                f"chg {float(row['reference_prediction_change_ratio']):.3f}"
            )
        elif panel_count <= 220:
            title = f"c{channel_index}\nd {float(row['delta_mean_iou']):.3f}"
        else:
            title = f"c{channel_index}"
        axis.set_title(title, fontsize=title_fontsize)
        axis.axis("off")

    for axis in flat_axes[panel_count:]:
        axis.axis("off")

    fig.suptitle(f"{stage_name} selected group members", fontsize=14 if panel_count <= 120 else 12)
    fig.text(
        0.5,
        0.01,
        "green = baseline contour, cyan = ablated contour, red = changed prediction pixels",
        ha="center",
        va="bottom",
        fontsize=9 if panel_count <= 120 else 8,
        color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_stage_conclusion(stage_name: str, selected_rows: Sequence[Dict[str, object]], group_summary: Dict[str, object], save_path: Path) -> None:
    lines = [f"# {stage_name} low-impact group search", ""]
    lines.append(f"- selected channel count: {len(selected_rows)}")
    lines.append(
        f"- grouped delta_mean_iou: {float(group_summary['delta_mean_iou']):.4f}, "
        f"grouped delta_foreground_iou: {float(group_summary['delta_foreground_iou']):.4f}"
    )
    lines.append(
        f"- grouped max per-sample delta_mean_iou: {float(group_summary['max_per_sample_delta_mean_iou']):.4f} "
        f"(worst sample: {str(group_summary['worst_sample_by_mean_iou']) or 'n/a'})"
    )
    if selected_rows:
        preview = ", ".join(f"c{int(row['channel_index_zero_based'])}" for row in selected_rows[:12])
        lines.append(f"- selected channels preview: {preview}")
    else:
        lines.append("- no candidate channel could be kept under the grouped threshold.")
    save_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    stage_names = parse_stage_spec(args.stage)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    output_root = resolve_output_root(args.output_dir, checkpoint_path)

    device = torch.device(args.device)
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

    image_dir = Path(args.eval_image_dir)
    mask_dir = Path(args.eval_mask_dir)
    reference_name, reference_meta = pick_reference_image(image_dir, mask_dir, args.reference_image, eval_filenames)
    reference_image_path = image_dir / reference_name
    reference_mask_path = mask_dir / reference_name
    reference_image_array, reference_mask_array = load_image_and_mask(reference_image_path, reference_mask_path)
    reference_baseline = predict_reference_output(
        model=model,
        image_path=reference_image_path,
        device=device,
        threshold=args.threshold,
    )

    baseline_metrics, baseline_per_sample = evaluate_stage_intervention(
        model=model,
        loader=eval_loader,
        filenames=eval_filenames,
        device=device,
        threshold=args.threshold,
    )

    stage_rows: List[Dict[str, object]] = []
    for stage_name in stage_names:
        print(f"[stage] {stage_name}: start")
        stage_output_dir = output_root / stage_name
        stage_output_dir.mkdir(parents=True, exist_ok=True)
        channel_count = infer_stage_channel_count(model, stage_name, device)

        channel_rows: List[Dict[str, object]] = []
        for offset, channel_index in enumerate(range(channel_count), start=1):
            if offset == 1 or offset % 10 == 0 or offset == channel_count:
                print(f"[stage] {stage_name}: channel {offset}/{channel_count}")

            ablated_metrics, ablated_per_sample = evaluate_stage_intervention(
                model=model,
                loader=eval_loader,
                filenames=eval_filenames,
                device=device,
                threshold=args.threshold,
                zero_channels_by_stage={stage_name: [channel_index]},
            )
            _, single_sample_summary = summarize_per_sample_delta(
                baseline_rows=baseline_per_sample,
                ablated_rows=ablated_per_sample,
                prefix="single",
            )
            reference_ablated = predict_reference_output(
                model=model,
                image_path=reference_image_path,
                device=device,
                threshold=args.threshold,
                stage_name=stage_name,
                stage_channel_count=channel_count,
                zero_channels=[channel_index],
            )
            reference_change = compute_reference_change_metrics(
                baseline_probability=reference_baseline["probability"],
                baseline_prediction=reference_baseline["prediction"],
                ablated_probability=reference_ablated["probability"],
                ablated_prediction=reference_ablated["prediction"],
            )
            row = {
                "stage_name": stage_name,
                "channel_index_zero_based": int(channel_index),
                "channel_index_one_based": int(channel_index + 1),
                "baseline_mean_iou": float(baseline_metrics["mean_iou"]),
                "ablated_mean_iou": float(ablated_metrics["mean_iou"]),
                "delta_mean_iou": float(baseline_metrics["mean_iou"] - ablated_metrics["mean_iou"]),
                "baseline_foreground_iou": float(baseline_metrics["foreground_iou"]),
                "ablated_foreground_iou": float(ablated_metrics["foreground_iou"]),
                "delta_foreground_iou": float(baseline_metrics["foreground_iou"] - ablated_metrics["foreground_iou"]),
                "baseline_pixel_accuracy": float(baseline_metrics["pixel_accuracy"]),
                "ablated_pixel_accuracy": float(ablated_metrics["pixel_accuracy"]),
                "delta_pixel_accuracy": float(baseline_metrics["pixel_accuracy"] - ablated_metrics["pixel_accuracy"]),
            }
            row.update(single_sample_summary)
            row.update(reference_change)
            row["is_candidate_channel"] = bool(
                float(row["max_per_sample_delta_mean_iou"]) <= float(args.low_impact_delta_iou_threshold)
                and float(row["reference_prediction_change_ratio"]) <= float(args.single_change_ratio_threshold)
            )
            row["effect_score"] = float(effect_score(row))
            channel_rows.append(row)

        ordered_rows = sorted(channel_rows, key=lambda row: (effect_score(row), int(row["channel_index_zero_based"])))
        candidate_rows = [dict(row) for row in ordered_rows if bool(row["is_candidate_channel"])]

        selected_rows: List[Dict[str, object]] = []
        search_trace: List[Dict[str, object]] = []
        current_indices: List[int] = []

        for step_index, candidate in enumerate(candidate_rows, start=1):
            trial_indices = current_indices + [int(candidate["channel_index_zero_based"])]
            trial_metrics, trial_per_sample = evaluate_stage_intervention(
                model=model,
                loader=eval_loader,
                filenames=eval_filenames,
                device=device,
                threshold=args.threshold,
                zero_channels_by_stage={stage_name: trial_indices},
            )
            _, trial_sample_summary = summarize_per_sample_delta(
                baseline_rows=baseline_per_sample,
                ablated_rows=trial_per_sample,
                prefix="trial",
            )
            trial_output = predict_reference_output(
                model=model,
                image_path=reference_image_path,
                device=device,
                threshold=args.threshold,
                stage_name=stage_name,
                stage_channel_count=channel_count,
                zero_channels=trial_indices,
            )
            trial_change = compute_reference_change_metrics(
                baseline_probability=reference_baseline["probability"],
                baseline_prediction=reference_baseline["prediction"],
                ablated_probability=trial_output["probability"],
                ablated_prediction=trial_output["prediction"],
            )
            trial_delta_mean_iou = float(baseline_metrics["mean_iou"] - trial_metrics["mean_iou"])
            accepted = bool(
                float(trial_sample_summary["max_per_sample_delta_mean_iou"]) <= float(args.low_impact_delta_iou_threshold)
                and float(trial_change["reference_prediction_change_ratio"]) <= float(args.group_change_ratio_threshold)
            )
            search_trace.append(
                {
                    "step_index": int(step_index),
                    "candidate_channel_zero_based": int(candidate["channel_index_zero_based"]),
                    "candidate_channel_one_based": int(candidate["channel_index_one_based"]),
                    "accepted": accepted,
                    "trial_group_size": int(len(trial_indices)),
                    "trial_group_channels_zero_based": trial_indices,
                    "trial_delta_mean_iou": trial_delta_mean_iou,
                    "trial_max_per_sample_delta_mean_iou": float(trial_sample_summary["max_per_sample_delta_mean_iou"]),
                    "trial_worst_sample_by_mean_iou": str(trial_sample_summary["worst_sample_by_mean_iou"]),
                    "trial_delta_foreground_iou": float(baseline_metrics["foreground_iou"] - trial_metrics["foreground_iou"]),
                    "trial_reference_prediction_change_ratio": float(trial_change["reference_prediction_change_ratio"]),
                }
            )
            if accepted:
                current_indices = trial_indices
                selected_rows.append(dict(candidate))

        grouped_metrics, grouped_per_sample = evaluate_stage_intervention(
            model=model,
            loader=eval_loader,
            filenames=eval_filenames,
            device=device,
            threshold=args.threshold,
            zero_channels_by_stage={stage_name: current_indices} if current_indices else None,
        )
        grouped_per_sample_rows, grouped_per_sample_summary = summarize_per_sample_delta(
            baseline_rows=baseline_per_sample,
            ablated_rows=grouped_per_sample,
            prefix="group",
        )

        grouped_output = predict_reference_output(
            model=model,
            image_path=reference_image_path,
            device=device,
            threshold=args.threshold,
            stage_name=stage_name,
            stage_channel_count=channel_count,
            zero_channels=current_indices,
        )
        grouped_change = compute_reference_change_metrics(
            baseline_probability=reference_baseline["probability"],
            baseline_prediction=reference_baseline["prediction"],
            ablated_probability=grouped_output["probability"],
            ablated_prediction=grouped_output["prediction"],
        )

        group_summary = {
            "stage_name": stage_name,
            "group_name": "low_impact_group",
            "selection_method": "greedy_under_per_sample_group_delta_threshold",
            "channel_count": int(len(current_indices)),
            "channel_indices_zero_based": current_indices,
            "channel_indices_one_based": [index + 1 for index in current_indices],
            "candidate_channel_count": int(len(candidate_rows)),
            "baseline_mean_iou": float(baseline_metrics["mean_iou"]),
            "ablated_mean_iou": float(grouped_metrics["mean_iou"]),
            "delta_mean_iou": float(baseline_metrics["mean_iou"] - grouped_metrics["mean_iou"]),
            "baseline_foreground_iou": float(baseline_metrics["foreground_iou"]),
            "ablated_foreground_iou": float(grouped_metrics["foreground_iou"]),
            "delta_foreground_iou": float(baseline_metrics["foreground_iou"] - grouped_metrics["foreground_iou"]),
            "baseline_pixel_accuracy": float(baseline_metrics["pixel_accuracy"]),
            "ablated_pixel_accuracy": float(grouped_metrics["pixel_accuracy"]),
            "delta_pixel_accuracy": float(baseline_metrics["pixel_accuracy"] - grouped_metrics["pixel_accuracy"]),
        }
        group_summary.update(grouped_per_sample_summary)
        group_summary.update(grouped_change)

        channel_csv = stage_output_dir / "channel_single_ablation_metrics.csv"
        candidate_csv = stage_output_dir / "candidate_channels.csv"
        selected_csv = stage_output_dir / "selected_group_channels.csv"
        trace_csv = stage_output_dir / "group_search_trace.csv"
        group_csv = stage_output_dir / "selected_group_summary.csv"
        group_per_sample_csv = stage_output_dir / "selected_group_per_sample_metrics.csv"
        overview_png = stage_output_dir / "candidate_screen_overview.png"
        reference_png = stage_output_dir / "reference_baseline.png"
        group_compare_png = stage_output_dir / "selected_group_compare.png"
        member_examples_png = stage_output_dir / "selected_group_members.png"
        conclusion_md = stage_output_dir / "conclusion.md"
        summary_json = stage_output_dir / "summary.json"

        save_csv(channel_rows, channel_csv)
        save_csv(candidate_rows, candidate_csv)
        save_csv(selected_rows, selected_csv)
        save_csv(search_trace, trace_csv)
        save_csv([group_summary], group_csv)
        save_csv(grouped_per_sample_rows, group_per_sample_csv)
        save_reference_baseline_figure(
            image_array=reference_image_array,
            mask_array=reference_mask_array,
            baseline_prediction=reference_baseline["prediction"],
            baseline_probability=reference_baseline["probability"],
            save_path=reference_png,
        )
        save_channel_overview_plot(channel_rows, stage_name, args.low_impact_delta_iou_threshold, overview_png)
        save_group_compare_figure(
            image_array=reference_image_array,
            mask_array=reference_mask_array,
            baseline_prediction=reference_baseline["prediction"],
            grouped_prediction=grouped_output["prediction"],
            grouped_probability=grouped_output["probability"],
            stage_name=stage_name,
            save_path=group_compare_png,
        )

        example_rows = selected_rows if selected_rows else ordered_rows[: max(1, int(args.visual_top_k))]
        example_outputs: Dict[int, Dict[str, np.ndarray]] = {}
        for row in example_rows:
            channel_index = int(row["channel_index_zero_based"])
            example_outputs[channel_index] = predict_reference_output(
                model=model,
                image_path=reference_image_path,
                device=device,
                threshold=args.threshold,
                stage_name=stage_name,
                stage_channel_count=channel_count,
                zero_channels=[channel_index],
            )
        save_member_examples_figure(
            image_array=reference_image_array,
            mask_array=reference_mask_array,
            baseline_prediction=reference_baseline["prediction"],
            selected_rows=example_rows,
            ablated_outputs=example_outputs,
            stage_name=stage_name,
            save_path=member_examples_png,
        )
        write_stage_conclusion(stage_name, selected_rows, group_summary, conclusion_md)

        stage_payload = {
            "method_name": "Greedy low-impact channel group search",
            "uses_mcd": False,
            "checkpoint": str(checkpoint_path),
            "stage": stage_name,
            "reference_image": reference_name,
            "reference_selection": reference_meta,
            "evaluation_dataset": {
                "image_dir": str(image_dir),
                "mask_dir": str(mask_dir),
                "split": str(args.eval_split),
                "split_seed": int(args.split_seed),
                "train_ratio": float(args.train_ratio),
                "sample_count": int(len(eval_dataset)),
                "filenames": list(eval_filenames),
            },
            "baseline_metrics": baseline_metrics,
            "baseline_per_sample_count": int(len(baseline_per_sample)),
            "thresholds": {
                "low_impact_delta_mean_iou_threshold": float(args.low_impact_delta_iou_threshold),
                "per_sample_constraint_metric": "delta_mean_iou",
                "per_sample_constraint_type": "max_over_eval_samples",
            },
            "visual_thresholds": {
                "single_change_ratio_threshold": float(args.single_change_ratio_threshold),
                "group_change_ratio_threshold": float(args.group_change_ratio_threshold),
            },
            "candidate_channel_count": int(len(candidate_rows)),
            "selected_group_channel_count": int(len(selected_rows)),
            "group_summary": group_summary,
            "key_outputs": {
                "channel_single_ablation_metrics_csv": str(channel_csv.resolve()),
                "candidate_channels_csv": str(candidate_csv.resolve()),
                "selected_group_channels_csv": str(selected_csv.resolve()),
                "group_search_trace_csv": str(trace_csv.resolve()),
                "selected_group_summary_csv": str(group_csv.resolve()),
                "selected_group_per_sample_metrics_csv": str(group_per_sample_csv.resolve()),
                "candidate_screen_overview_png": str(overview_png.resolve()),
                "reference_baseline_png": str(reference_png.resolve()),
                "selected_group_compare_png": str(group_compare_png.resolve()),
                "selected_group_members_png": str(member_examples_png.resolve()),
                "conclusion_md": str(conclusion_md.resolve()),
            },
        }
        write_json(summary_json, stage_payload)
        stage_rows.append(
            {
                "stage": stage_name,
                "channel_count": int(channel_count),
                "candidate_channel_count": int(len(candidate_rows)),
                "selected_group_channel_count": int(len(selected_rows)),
                "group_delta_mean_iou": float(group_summary["delta_mean_iou"]),
                "group_max_per_sample_delta_mean_iou": float(group_summary["max_per_sample_delta_mean_iou"]),
                "summary_json": str(summary_json.resolve()),
            }
        )
        print(
            f"[stage] {stage_name}: done, selected={len(selected_rows)}, "
            f"group_delta_mean_iou={float(group_summary['delta_mean_iou']):.4f}, "
            f"group_max_per_sample_delta_mean_iou={float(group_summary['max_per_sample_delta_mean_iou']):.4f}"
        )

    run_summary_json = output_root / "run_summary.json"
    write_json(
        run_summary_json,
        {
            "method_name": "Greedy low-impact channel group search",
            "uses_mcd": False,
            "checkpoint": str(checkpoint_path),
            "reference_image": reference_name,
            "reference_selection": reference_meta,
            "evaluation_dataset": {
                "image_dir": str(image_dir),
                "mask_dir": str(mask_dir),
                "split": str(args.eval_split),
                "split_seed": int(args.split_seed),
                "train_ratio": float(args.train_ratio),
                "sample_count": int(len(eval_dataset)),
                "filenames": list(eval_filenames),
            },
            "stages": stage_rows,
        },
    )
    write_method_bundle(
        output_dir=str(output_root),
        method_name="Greedy low-impact channel group search",
        principle_lines=[
            "First evaluate every single channel by zeroing it alone and keep only channels whose maximum per-sample delta mean IoU stays below the hard threshold.",
            "Then sort these candidates by effect size and greedily grow one channel group, accepting a channel only if the grouped ablation still keeps every evaluation sample below the same delta mean IoU threshold.",
            "This avoids forcing descriptor-based clustering when the real constraint is directly about output stability.",
        ],
        summary_json=run_summary_json,
        extra_outputs={
            "wrapper_script": str(Path(__file__).resolve()),
            "reference_image": reference_name,
            "stage_count": len(stage_rows),
        },
    )
    print(f"[done] results saved to {output_root}")


if __name__ == "__main__":
    main()
