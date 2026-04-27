import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

import config1 as config
from analysis_runtime_utils import (
    build_dataset,
    build_loader,
    infer_stage_channel_count,
    resolve_checkpoint_path,
    save_csv,
    set_seed,
)
from low_impact_channel_group_search import (
    compute_reference_change_metrics,
    draw_binary_contour,
    pick_reference_image,
    predict_reference_output,
    summarize_per_sample_delta,
)
from mean_experiment_utils import (
    dataset_filenames,
    evaluate_stage_intervention,
    load_image_and_mask,
    parse_stage_spec,
    write_json,
    write_method_bundle,
)
from model_utils import load_model_from_checkpoint


DEFAULT_STAGE_SPEC = "e1+e2+e3+e4+e5+d1+d2+d3+d4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the selected low-impact group against its complement channels for each stage."
    )
    parser.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH_FINAL, help="Checkpoint file.")
    parser.add_argument(
        "--low-impact-root",
        type=str,
        default=None,
        help="Existing low-impact result root. Default: out_low_impact_group_search/<checkpoint_stem>.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="out_low_impact_complement_control",
        help="Top-level output directory.",
    )
    parser.add_argument("--stage", type=str, default=DEFAULT_STAGE_SPEC, help="Stage spec, for example 'd1+e2'.")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="cpu or cuda.")
    parser.add_argument("--batch-size", type=int, default=8, help="DataLoader batch size.")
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
    return parser.parse_args()


def resolve_low_impact_root(low_impact_root_arg: Optional[str], checkpoint_path: Path) -> Path:
    if low_impact_root_arg:
        low_root = Path(low_impact_root_arg).expanduser()
        if not low_root.is_absolute():
            low_root = Path.cwd() / low_root
        return low_root.resolve()
    return (Path.cwd() / "out_low_impact_group_search" / checkpoint_path.stem).resolve()


def load_stage_payload(path: Path) -> Dict[str, object]:
    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_metric_row(label: str, metrics: Dict[str, object], sample_summary: Dict[str, object], reference_change: Dict[str, object], channel_count: int) -> Dict[str, object]:
    return {
        "set_name": label,
        "channel_count": int(channel_count),
        "delta_mean_iou": float(metrics["delta_mean_iou"]),
        "delta_foreground_iou": float(metrics["delta_foreground_iou"]),
        "delta_pixel_accuracy": float(metrics["delta_pixel_accuracy"]),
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
    low_rows: Sequence[Dict[str, object]],
    complement_rows: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    low_by_name = {str(row["sample_name"]): row for row in low_rows}
    comp_by_name = {str(row["sample_name"]): row for row in complement_rows}
    sample_names = sorted(set(low_by_name.keys()) | set(comp_by_name.keys()))

    merged: List[Dict[str, object]] = []
    for sample_name in sample_names:
        low_row = low_by_name[sample_name]
        comp_row = comp_by_name[sample_name]
        merged.append(
            {
                "sample_name": sample_name,
                "low_group_delta_mean_iou": float(low_row["delta_mean_iou_low_group"]),
                "low_group_delta_foreground_iou": float(low_row["delta_foreground_iou_low_group"]),
                "low_group_delta_pixel_accuracy": float(low_row["delta_pixel_accuracy_low_group"]),
                "complement_delta_mean_iou": float(comp_row["delta_mean_iou_complement"]),
                "complement_delta_foreground_iou": float(comp_row["delta_foreground_iou_complement"]),
                "complement_delta_pixel_accuracy": float(comp_row["delta_pixel_accuracy_complement"]),
                "delta_mean_iou_gap_complement_minus_low": float(
                    comp_row["delta_mean_iou_complement"] - low_row["delta_mean_iou_low_group"]
                ),
                "delta_foreground_iou_gap_complement_minus_low": float(
                    comp_row["delta_foreground_iou_complement"] - low_row["delta_foreground_iou_low_group"]
                ),
                "delta_pixel_accuracy_gap_complement_minus_low": float(
                    comp_row["delta_pixel_accuracy_complement"] - low_row["delta_pixel_accuracy_low_group"]
                ),
            }
        )
    return merged


def save_stage_compare_figure(
    stage_name: str,
    image_array: np.ndarray,
    mask_array: np.ndarray,
    baseline_prediction: np.ndarray,
    low_prediction: np.ndarray,
    complement_prediction: np.ndarray,
    low_metric_row: Dict[str, object],
    complement_metric_row: Dict[str, object],
    save_path: Path,
) -> None:
    low_changed = np.not_equal(low_prediction >= 0.5, baseline_prediction >= 0.5).astype(np.float32)
    comp_changed = np.not_equal(complement_prediction >= 0.5, baseline_prediction >= 0.5).astype(np.float32)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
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

    flat_axes[3].imshow(image_array)
    flat_axes[3].imshow(low_changed, cmap="Reds", alpha=0.38, vmin=0.0, vmax=1.0)
    draw_binary_contour(flat_axes[3], baseline_prediction, color="lime", linewidth=0.9)
    draw_binary_contour(flat_axes[3], low_prediction, color="cyan", linewidth=0.9)
    flat_axes[3].set_title("low-impact group ablated")
    flat_axes[3].axis("off")

    flat_axes[4].imshow(image_array)
    flat_axes[4].imshow(comp_changed, cmap="Reds", alpha=0.38, vmin=0.0, vmax=1.0)
    draw_binary_contour(flat_axes[4], baseline_prediction, color="lime", linewidth=0.9)
    draw_binary_contour(flat_axes[4], complement_prediction, color="orange", linewidth=0.9)
    flat_axes[4].set_title("complement ablated")
    flat_axes[4].axis("off")

    flat_axes[5].axis("off")
    lines = [
        "low-impact group",
        f"count: {int(low_metric_row['channel_count'])}",
        f"delta_mean_iou: {float(low_metric_row['delta_mean_iou']):.4f}",
        f"max_per_sample_delta: {float(low_metric_row['max_per_sample_delta_mean_iou']):.4f}",
        f"ref_change_ratio: {float(low_metric_row['reference_prediction_change_ratio']):.4f}",
        "",
        "complement",
        f"count: {int(complement_metric_row['channel_count'])}",
        f"delta_mean_iou: {float(complement_metric_row['delta_mean_iou']):.4f}",
        f"max_per_sample_delta: {float(complement_metric_row['max_per_sample_delta_mean_iou']):.4f}",
        f"ref_change_ratio: {float(complement_metric_row['reference_prediction_change_ratio']):.4f}",
        "",
        "gap (complement - low-impact)",
        f"delta_mean_iou gap: {float(complement_metric_row['delta_mean_iou']) - float(low_metric_row['delta_mean_iou']):.4f}",
        f"max_per_sample gap: {float(complement_metric_row['max_per_sample_delta_mean_iou']) - float(low_metric_row['max_per_sample_delta_mean_iou']):.4f}",
        f"ref_change_ratio gap: {float(complement_metric_row['reference_prediction_change_ratio']) - float(low_metric_row['reference_prediction_change_ratio']):.4f}",
    ]
    flat_axes[5].text(0.02, 0.98, "\n".join(lines), ha="left", va="top", fontsize=11, family="monospace")

    fig.suptitle(f"{stage_name} | low-impact group vs complement ablation", fontsize=16)
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.95))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    low_impact_root = resolve_low_impact_root(args.low_impact_root, checkpoint_path)
    output_root = (Path.cwd() / args.output_dir / checkpoint_path.stem).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    stage_names = parse_stage_spec(args.stage)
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

        low_stage_summary_path = low_impact_root / stage_name / "summary.json"
        if not low_stage_summary_path.exists():
            raise FileNotFoundError(f"Missing low-impact stage summary: {low_stage_summary_path}")
        low_stage_payload = load_stage_payload(low_stage_summary_path)
        low_group_channels = [int(index) for index in low_stage_payload["group_summary"]["channel_indices_zero_based"]]

        channel_count = infer_stage_channel_count(model, stage_name, device)
        low_group_set = set(low_group_channels)
        complement_channels = [channel_index for channel_index in range(channel_count) if channel_index not in low_group_set]

        low_metrics_raw, low_per_sample = evaluate_stage_intervention(
            model=model,
            loader=eval_loader,
            filenames=eval_filenames,
            device=device,
            threshold=args.threshold,
            zero_channels_by_stage={stage_name: low_group_channels} if low_group_channels else None,
        )
        low_delta_rows, low_sample_summary = summarize_per_sample_delta(
            baseline_rows=baseline_per_sample,
            ablated_rows=low_per_sample,
            prefix="low_group",
        )
        low_prediction = predict_reference_output(
            model=model,
            image_path=reference_image_path,
            device=device,
            threshold=args.threshold,
            stage_name=stage_name,
            stage_channel_count=channel_count,
            zero_channels=low_group_channels,
        )
        low_reference_change = compute_reference_change_metrics(
            baseline_probability=reference_baseline["probability"],
            baseline_prediction=reference_baseline["prediction"],
            ablated_probability=low_prediction["probability"],
            ablated_prediction=low_prediction["prediction"],
        )
        low_metrics = {
            "delta_mean_iou": float(baseline_metrics["mean_iou"] - low_metrics_raw["mean_iou"]),
            "delta_foreground_iou": float(baseline_metrics["foreground_iou"] - low_metrics_raw["foreground_iou"]),
            "delta_pixel_accuracy": float(baseline_metrics["pixel_accuracy"] - low_metrics_raw["pixel_accuracy"]),
        }

        complement_metrics_raw, complement_per_sample = evaluate_stage_intervention(
            model=model,
            loader=eval_loader,
            filenames=eval_filenames,
            device=device,
            threshold=args.threshold,
            zero_channels_by_stage={stage_name: complement_channels} if complement_channels else None,
        )
        complement_delta_rows, complement_sample_summary = summarize_per_sample_delta(
            baseline_rows=baseline_per_sample,
            ablated_rows=complement_per_sample,
            prefix="complement",
        )
        complement_prediction = predict_reference_output(
            model=model,
            image_path=reference_image_path,
            device=device,
            threshold=args.threshold,
            stage_name=stage_name,
            stage_channel_count=channel_count,
            zero_channels=complement_channels,
        )
        complement_reference_change = compute_reference_change_metrics(
            baseline_probability=reference_baseline["probability"],
            baseline_prediction=reference_baseline["prediction"],
            ablated_probability=complement_prediction["probability"],
            ablated_prediction=complement_prediction["prediction"],
        )
        complement_metrics = {
            "delta_mean_iou": float(baseline_metrics["mean_iou"] - complement_metrics_raw["mean_iou"]),
            "delta_foreground_iou": float(baseline_metrics["foreground_iou"] - complement_metrics_raw["foreground_iou"]),
            "delta_pixel_accuracy": float(baseline_metrics["pixel_accuracy"] - complement_metrics_raw["pixel_accuracy"]),
        }

        low_metric_row = build_metric_row(
            label="low_impact_group",
            metrics=low_metrics,
            sample_summary=low_sample_summary,
            reference_change=low_reference_change,
            channel_count=len(low_group_channels),
        )
        complement_metric_row = build_metric_row(
            label="complement",
            metrics=complement_metrics,
            sample_summary=complement_sample_summary,
            reference_change=complement_reference_change,
            channel_count=len(complement_channels),
        )

        metric_rows = [low_metric_row, complement_metric_row]
        per_sample_compare_rows = merge_per_sample_rows(low_delta_rows, complement_delta_rows)

        metrics_csv = stage_output_dir / "group_vs_complement_metrics.csv"
        per_sample_csv = stage_output_dir / "group_vs_complement_per_sample.csv"
        overview_png = stage_output_dir / "group_vs_complement_overview.png"
        summary_json = stage_output_dir / "summary.json"

        save_csv(metric_rows, metrics_csv)
        save_csv(per_sample_compare_rows, per_sample_csv)
        save_stage_compare_figure(
            stage_name=stage_name,
            image_array=reference_image_array,
            mask_array=reference_mask_array,
            baseline_prediction=reference_baseline["prediction"],
            low_prediction=low_prediction["prediction"],
            complement_prediction=complement_prediction["prediction"],
            low_metric_row=low_metric_row,
            complement_metric_row=complement_metric_row,
            save_path=overview_png,
        )

        summary_payload = {
            "stage": stage_name,
            "reference_image": reference_name,
            "reference_selection": reference_meta,
            "baseline_metrics": baseline_metrics,
            "low_impact_group": {
                "channel_count": int(len(low_group_channels)),
                "channel_indices_zero_based": low_group_channels,
                **low_metric_row,
            },
            "complement": {
                "channel_count": int(len(complement_channels)),
                "channel_indices_zero_based": complement_channels,
                **complement_metric_row,
            },
            "gap_complement_minus_low_impact": {
                "delta_mean_iou": float(complement_metric_row["delta_mean_iou"]) - float(low_metric_row["delta_mean_iou"]),
                "delta_foreground_iou": float(complement_metric_row["delta_foreground_iou"]) - float(low_metric_row["delta_foreground_iou"]),
                "delta_pixel_accuracy": float(complement_metric_row["delta_pixel_accuracy"]) - float(low_metric_row["delta_pixel_accuracy"]),
                "max_per_sample_delta_mean_iou": float(complement_metric_row["max_per_sample_delta_mean_iou"]) - float(low_metric_row["max_per_sample_delta_mean_iou"]),
                "reference_prediction_change_ratio": float(complement_metric_row["reference_prediction_change_ratio"]) - float(low_metric_row["reference_prediction_change_ratio"]),
            },
            "key_outputs": {
                "group_vs_complement_metrics_csv": str(metrics_csv.resolve()),
                "group_vs_complement_per_sample_csv": str(per_sample_csv.resolve()),
                "group_vs_complement_overview_png": str(overview_png.resolve()),
            },
        }
        write_json(summary_json, summary_payload)

        stage_rows.append(
            {
                "stage": stage_name,
                "low_impact_group_channel_count": int(len(low_group_channels)),
                "complement_channel_count": int(len(complement_channels)),
                "low_impact_group_delta_mean_iou": float(low_metric_row["delta_mean_iou"]),
                "complement_delta_mean_iou": float(complement_metric_row["delta_mean_iou"]),
                "low_impact_group_max_per_sample_delta_mean_iou": float(low_metric_row["max_per_sample_delta_mean_iou"]),
                "complement_max_per_sample_delta_mean_iou": float(complement_metric_row["max_per_sample_delta_mean_iou"]),
                "summary_json": str(summary_json.resolve()),
            }
        )
        print(
            f"[stage] {stage_name}: done, low_delta_mean_iou={float(low_metric_row['delta_mean_iou']):.4f}, "
            f"complement_delta_mean_iou={float(complement_metric_row['delta_mean_iou']):.4f}"
        )

    run_summary_json = output_root / "run_summary.json"
    write_json(
        run_summary_json,
        {
            "method_name": "Low-impact group complement control",
            "checkpoint": str(checkpoint_path),
            "reference_image": reference_name,
            "reference_selection": reference_meta,
            "stages": stage_rows,
        },
    )
    write_method_bundle(
        output_dir=str(output_root),
        method_name="Low-impact group complement control",
        principle_lines=[
            "For each stage, reuse the already selected low-impact group and define its complement as all remaining channels in the same stage.",
            "Ablate the low-impact group and the complement separately on the same model and test set, then compare delta IoU, worst-case per-sample delta IoU, and reference-image change.",
            "If the complement causes much larger degradation, that supports the claim that the selected group is genuinely low-impact rather than the whole stage being uniformly redundant.",
        ],
        summary_json=run_summary_json,
        extra_outputs={
            "wrapper_script": str(Path(__file__).resolve()),
            "low_impact_root": str(low_impact_root),
        },
    )
    print(f"[done] results saved to {output_root}")


if __name__ == "__main__":
    main()
