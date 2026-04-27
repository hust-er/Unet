import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import config1 as config
from analysis_runtime_utils import build_dataset, resolve_checkpoint_path, set_seed
from low_impact_channel_group_search import (
    compute_reference_change_metrics,
    draw_binary_contour,
    pick_reference_image,
    predict_reference_output,
)
from mcd_cluster_channel_gallery import (
    chunk_channels,
    extract_stage_maps_for_reference,
    read_cluster_assignments,
    sanitize_filename_token,
)
from mean_experiment_utils import dataset_filenames, load_image_and_mask, normalize_map, parse_stage_spec, write_json, write_method_bundle
from model_utils import load_model_from_checkpoint


DEFAULT_STAGE_SPEC = "e1+e2+e3+e4+e5+d1+d2+d3+d4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the low-impact group from the single-channel ablation method with the lowest-impact MCD cluster."
    )
    parser.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH_FINAL, help="Model checkpoint.")
    parser.add_argument(
        "--low-impact-root",
        type=str,
        default=None,
        help="Existing low-impact result root. Default: out_low_impact_group_search/<checkpoint_stem>.",
    )
    parser.add_argument(
        "--mcd-root",
        type=str,
        default=None,
        help="Existing MCD result root. Default: out_3/<checkpoint_stem>.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="out_low_impact_vs_mcd_compare",
        help="Top-level output directory.",
    )
    parser.add_argument("--stage", type=str, default=DEFAULT_STAGE_SPEC, help="Stage spec, for example 'd1+e2'.")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="cpu or cuda.")
    parser.add_argument("--eval-image-dir", type=str, default=config.TEST_IMG_DIR, help="Evaluation image directory.")
    parser.add_argument("--eval-mask-dir", type=str, default=config.TEST_MASK_DIR, help="Evaluation mask directory.")
    parser.add_argument("--eval-split", type=str, default="all", choices=["all", "train", "val"], help="Optional split within the eval directory.")
    parser.add_argument("--split-seed", type=int, default=config.INITIALIZATION_SEED, help="Seed used for train/val split selection.")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train ratio used for split selection.")
    parser.add_argument("--reference-image", type=str, default=None, help="Optional fixed reference image name.")
    parser.add_argument(
        "--mcd-rank-metric",
        type=str,
        default="abs_delta_mean_iou",
        choices=["abs_delta_mean_iou", "delta_mean_iou", "abs_delta_foreground_iou"],
        help="How to select the lowest-impact MCD cluster.",
    )
    parser.add_argument("--channels-per-page", type=int, default=18, help="How many channels to show on each gallery page.")
    parser.add_argument("--columns", type=int, default=5, help="How many columns to use in each gallery page.")
    parser.add_argument("--dpi", type=int, default=170, help="Saved image DPI.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Segmentation threshold.")
    return parser.parse_args()


def resolve_results_root(root_arg: Optional[str], default_dir_name: str, checkpoint_path: Path) -> Path:
    if root_arg:
        root_path = Path(root_arg).expanduser()
        if not root_path.is_absolute():
            root_path = Path.cwd() / root_path
        return root_path.resolve()
    return (Path.cwd() / default_dir_name / checkpoint_path.stem).resolve()


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> Dict[str, object]:
    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def rank_mcd_row(row: Dict[str, str], rank_metric: str) -> Tuple[float, float, int]:
    delta_mean_iou = float(row["delta_mean_iou"])
    delta_foreground_iou = float(row["delta_foreground_iou"])
    channel_count = int(row["channel_count"])
    if rank_metric == "delta_mean_iou":
        return (delta_mean_iou, abs(delta_foreground_iou), channel_count)
    if rank_metric == "abs_delta_foreground_iou":
        return (abs(delta_foreground_iou), abs(delta_mean_iou), channel_count)
    return (abs(delta_mean_iou), abs(delta_foreground_iou), channel_count)


def choose_mcd_cluster(ablation_rows: Sequence[Dict[str, str]], rank_metric: str) -> Dict[str, str]:
    if not ablation_rows:
        raise RuntimeError("No MCD cluster ablation rows were found.")
    return min(ablation_rows, key=lambda row: rank_mcd_row(row, rank_metric))


def save_channel_set_gallery_page(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    stage_map: np.ndarray,
    stage_name: str,
    method_label: str,
    set_label: str,
    reference_name: str,
    channel_indices: Sequence[int],
    page_index: int,
    page_count: int,
    save_path: Path,
    columns: int,
    dpi: int,
) -> None:
    context_panels = 2
    panel_count = int(context_panels + len(channel_indices))
    rows = max(1, math.ceil(panel_count / max(columns, 1)))
    figure_width = max(12.0, columns * 2.35)
    figure_height = max(7.5, rows * 2.45)

    fig, axes = plt.subplots(rows, columns, figsize=(figure_width, figure_height))
    flat_axes = np.atleast_1d(axes).reshape(-1)

    flat_axes[0].imshow(image_array)
    draw_binary_contour(flat_axes[0], mask_array, color="lime", linewidth=0.65)
    flat_axes[0].set_title("input", fontsize=10)
    flat_axes[0].axis("off")

    flat_axes[1].imshow(mask_array, cmap="gray", vmin=0.0, vmax=1.0)
    flat_axes[1].set_title("mask", fontsize=10)
    flat_axes[1].axis("off")

    for axis, channel_index in zip(flat_axes[2:], channel_indices):
        axis.imshow(image_array)
        axis.imshow(normalize_map(stage_map[channel_index]), cmap="magma", alpha=0.68)
        draw_binary_contour(axis, mask_array, color="lime", linewidth=0.65)
        axis.set_title(f"c{int(channel_index)}", fontsize=9)
        axis.axis("off")

    used_axes = context_panels + len(channel_indices)
    for axis in flat_axes[used_axes:]:
        axis.axis("off")

    fig.suptitle(
        f"{stage_name} | {method_label} | {set_label} | page {page_index}/{page_count} | ref {reference_name}",
        fontsize=14,
    )
    fig.text(0.5, 0.012, "green contour = mask boundary", ha="center", va="bottom", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def export_channel_set_galleries(
    stage_name: str,
    method_label: str,
    set_label: str,
    channel_indices: Sequence[int],
    image_array: np.ndarray,
    mask_array: np.ndarray,
    stage_map: np.ndarray,
    reference_name: str,
    save_dir: Path,
    channels_per_page: int,
    columns: int,
    dpi: int,
) -> Dict[str, object]:
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    axes[0].imshow(image_array)
    axes[0].set_title("reference image")
    axes[0].axis("off")
    axes[1].imshow(mask_array, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title("reference mask")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(save_dir / "reference_context.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    pages = chunk_channels(list(channel_indices), int(channels_per_page))
    set_token = sanitize_filename_token(set_label)
    page_paths: List[str] = []
    for page_index, page_channels in enumerate(pages, start=1):
        page_path = save_dir / f"{set_token}_page_{page_index:02d}.png"
        save_channel_set_gallery_page(
            image_array=image_array,
            mask_array=mask_array,
            stage_map=stage_map,
            stage_name=stage_name,
            method_label=method_label,
            set_label=set_label,
            reference_name=reference_name,
            channel_indices=page_channels,
            page_index=page_index,
            page_count=len(pages),
            save_path=page_path,
            columns=columns,
            dpi=dpi,
        )
        page_paths.append(str(page_path.resolve()))

    manifest = {
        "stage": stage_name,
        "method_label": method_label,
        "set_label": set_label,
        "reference_image": reference_name,
        "gallery_dir": str(save_dir.resolve()),
        "channels_per_page": int(channels_per_page),
        "columns": int(columns),
        "channel_count": int(len(channel_indices)),
        "channel_indices_zero_based": [int(channel_index) for channel_index in channel_indices],
        "page_count": int(len(pages)),
        "saved_pages": page_paths,
    }
    write_json(save_dir / "manifest.json", manifest)
    return manifest


def save_paired_compare_pages(
    left_manifest: Dict[str, object],
    right_manifest: Dict[str, object],
    save_dir: Path,
) -> List[str]:
    save_dir.mkdir(parents=True, exist_ok=True)

    left_pages = [Path(path) for path in left_manifest["saved_pages"]]
    right_pages = [Path(path) for path in right_manifest["saved_pages"]]
    page_count = max(len(left_pages), len(right_pages))
    saved_paths: List[str] = []

    for page_index in range(page_count):
        fig, axes = plt.subplots(1, 2, figsize=(18, 10))
        for axis in axes:
            axis.axis("off")

        if page_index < len(left_pages):
            left_image = np.asarray(Image.open(left_pages[page_index]).convert("RGB"))
            axes[0].imshow(left_image)
            axes[0].set_title(str(left_manifest["set_label"]), fontsize=12)
        else:
            axes[0].text(0.5, 0.5, "no more pages", ha="center", va="center", fontsize=16)
            axes[0].set_title(str(left_manifest["set_label"]), fontsize=12)

        if page_index < len(right_pages):
            right_image = np.asarray(Image.open(right_pages[page_index]).convert("RGB"))
            axes[1].imshow(right_image)
            axes[1].set_title(str(right_manifest["set_label"]), fontsize=12)
        else:
            axes[1].text(0.5, 0.5, "no more pages", ha="center", va="center", fontsize=16)
            axes[1].set_title(str(right_manifest["set_label"]), fontsize=12)

        fig.suptitle(
            f"{left_manifest['stage']} | low-impact group vs MCD cluster | compare page {page_index + 1}/{page_count}",
            fontsize=16,
        )
        fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.95))
        save_path = save_dir / f"compare_page_{page_index + 1:02d}.png"
        fig.savefig(save_path, dpi=170, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(str(save_path.resolve()))

    write_json(
        save_dir / "manifest.json",
        {
            "stage": str(left_manifest["stage"]),
            "page_count": int(page_count),
            "left_set": str(left_manifest["set_label"]),
            "right_set": str(right_manifest["set_label"]),
            "saved_pages": saved_paths,
        },
    )
    return saved_paths


def save_stage_overview(
    stage_name: str,
    image_array: np.ndarray,
    mask_array: np.ndarray,
    baseline_prediction: np.ndarray,
    low_prediction: np.ndarray,
    mcd_prediction: np.ndarray,
    low_info_lines: Sequence[str],
    mcd_info_lines: Sequence[str],
    overlap_info_lines: Sequence[str],
    save_path: Path,
) -> None:
    low_changed = np.not_equal(low_prediction >= 0.5, baseline_prediction >= 0.5).astype(np.float32)
    mcd_changed = np.not_equal(mcd_prediction >= 0.5, baseline_prediction >= 0.5).astype(np.float32)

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
    flat_axes[3].imshow(low_changed, cmap="Reds", alpha=0.35, vmin=0.0, vmax=1.0)
    draw_binary_contour(flat_axes[3], baseline_prediction, color="lime", linewidth=0.9)
    draw_binary_contour(flat_axes[3], low_prediction, color="cyan", linewidth=0.9)
    flat_axes[3].set_title("low-impact group ablated")
    flat_axes[3].axis("off")

    flat_axes[4].imshow(image_array)
    flat_axes[4].imshow(mcd_changed, cmap="Reds", alpha=0.35, vmin=0.0, vmax=1.0)
    draw_binary_contour(flat_axes[4], baseline_prediction, color="lime", linewidth=0.9)
    draw_binary_contour(flat_axes[4], mcd_prediction, color="orange", linewidth=0.9)
    flat_axes[4].set_title("MCD low-impact cluster ablated")
    flat_axes[4].axis("off")

    flat_axes[5].axis("off")
    info_lines = ["Low-impact group"] + list(low_info_lines) + ["", "MCD low-impact cluster"] + list(mcd_info_lines) + ["", "Overlap"] + list(overlap_info_lines)
    flat_axes[5].text(
        0.02,
        0.98,
        "\n".join(info_lines),
        ha="left",
        va="top",
        fontsize=11,
        family="monospace",
    )

    fig.suptitle(f"{stage_name} | low-impact group vs MCD low-impact cluster", fontsize=16)
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.95))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_overlap_rows(low_channels: Sequence[int], mcd_channels: Sequence[int]) -> List[Dict[str, object]]:
    low_set = set(int(channel) for channel in low_channels)
    mcd_set = set(int(channel) for channel in mcd_channels)
    all_channels = sorted(low_set | mcd_set)
    rows: List[Dict[str, object]] = []
    for channel_index in all_channels:
        in_low = channel_index in low_set
        in_mcd = channel_index in mcd_set
        if in_low and in_mcd:
            relation = "intersection"
        elif in_low:
            relation = "low_only"
        else:
            relation = "mcd_only"
        rows.append(
            {
                "channel_index_zero_based": int(channel_index),
                "channel_index_one_based": int(channel_index + 1),
                "in_low_impact_group": bool(in_low),
                "in_mcd_low_impact_cluster": bool(in_mcd),
                "relation": relation,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    low_impact_root = resolve_results_root(args.low_impact_root, "out_low_impact_group_search", checkpoint_path)
    mcd_root = resolve_results_root(args.mcd_root, "out_3", checkpoint_path)
    output_root = (Path.cwd() / args.output_dir / checkpoint_path.stem).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    stage_names = parse_stage_spec(args.stage)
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

    image_dir = Path(args.eval_image_dir)
    mask_dir = Path(args.eval_mask_dir)
    eval_dataset = build_dataset(
        args.eval_image_dir,
        args.eval_mask_dir,
        max_samples=None,
        seed=args.seed,
        split=args.eval_split,
        split_seed=args.split_seed,
        train_ratio=args.train_ratio,
    )
    eval_filenames = dataset_filenames(eval_dataset)
    reference_name, reference_meta = pick_reference_image(image_dir, mask_dir, args.reference_image, eval_filenames)
    reference_image_path = image_dir / reference_name
    reference_mask_path = mask_dir / reference_name
    image_array, mask_array = load_image_and_mask(reference_image_path, reference_mask_path)
    stage_maps = extract_stage_maps_for_reference(
        model=model,
        image_path=reference_image_path,
        stage_names=stage_names,
        device=device,
    )
    baseline_output = predict_reference_output(
        model=model,
        image_path=reference_image_path,
        device=device,
        threshold=args.threshold,
    )

    stage_rows: List[Dict[str, object]] = []
    for stage_name in stage_names:
        print(f"[stage] {stage_name}: start")
        stage_output_dir = output_root / stage_name
        stage_output_dir.mkdir(parents=True, exist_ok=True)

        low_stage_dir = low_impact_root / stage_name
        mcd_stage_dir = mcd_root / stage_name
        low_summary_path = low_stage_dir / "summary.json"
        low_channels_csv = low_stage_dir / "selected_group_channels.csv"
        mcd_ablation_csv = mcd_stage_dir / "cluster_ablation_metrics.csv"
        mcd_assignments_csv = mcd_stage_dir / "cluster_assignments.csv"

        if not low_summary_path.exists():
            raise FileNotFoundError(f"Missing low-impact summary: {low_summary_path}")
        if not low_channels_csv.exists():
            raise FileNotFoundError(f"Missing low-impact channels CSV: {low_channels_csv}")
        if not mcd_ablation_csv.exists():
            raise FileNotFoundError(f"Missing MCD ablation CSV: {mcd_ablation_csv}")
        if not mcd_assignments_csv.exists():
            raise FileNotFoundError(f"Missing MCD assignments CSV: {mcd_assignments_csv}")

        low_summary_payload = read_json(low_summary_path)
        low_group_summary = low_summary_payload["group_summary"]
        low_channel_rows = read_csv_rows(low_channels_csv)
        low_channels = sorted(int(row["channel_index_zero_based"]) for row in low_channel_rows)

        mcd_ablation_rows = read_csv_rows(mcd_ablation_csv)
        chosen_mcd_row = choose_mcd_cluster(mcd_ablation_rows, args.mcd_rank_metric)
        chosen_cluster_id = int(chosen_mcd_row["cluster_id"])
        chosen_cluster_role = str(chosen_mcd_row["cluster_role"])
        cluster_members = read_cluster_assignments(mcd_assignments_csv)
        if chosen_cluster_id not in cluster_members:
            raise KeyError(f"Cluster {chosen_cluster_id} was not found in {mcd_assignments_csv}")
        mcd_channels = sorted(cluster_members[chosen_cluster_id])

        stage_map = stage_maps[stage_name]
        channel_count = int(stage_map.shape[0])

        low_gallery_manifest = export_channel_set_galleries(
            stage_name=stage_name,
            method_label="single-channel low-impact",
            set_label="low-impact group",
            channel_indices=low_channels,
            image_array=image_array,
            mask_array=mask_array,
            stage_map=stage_map,
            reference_name=reference_name,
            save_dir=stage_output_dir / "low_impact_group_gallery",
            channels_per_page=args.channels_per_page,
            columns=args.columns,
            dpi=args.dpi,
        )
        mcd_gallery_manifest = export_channel_set_galleries(
            stage_name=stage_name,
            method_label="MCD",
            set_label=f"MCD cluster {chosen_cluster_id} ({chosen_cluster_role})",
            channel_indices=mcd_channels,
            image_array=image_array,
            mask_array=mask_array,
            stage_map=stage_map,
            reference_name=reference_name,
            save_dir=stage_output_dir / "mcd_low_impact_cluster_gallery",
            channels_per_page=args.channels_per_page,
            columns=args.columns,
            dpi=args.dpi,
        )
        paired_pages = save_paired_compare_pages(
            left_manifest=low_gallery_manifest,
            right_manifest=mcd_gallery_manifest,
            save_dir=stage_output_dir / "paired_compare_pages",
        )

        low_group_output = predict_reference_output(
            model=model,
            image_path=reference_image_path,
            device=device,
            threshold=args.threshold,
            stage_name=stage_name,
            stage_channel_count=channel_count,
            zero_channels=low_channels,
        )
        mcd_group_output = predict_reference_output(
            model=model,
            image_path=reference_image_path,
            device=device,
            threshold=args.threshold,
            stage_name=stage_name,
            stage_channel_count=channel_count,
            zero_channels=mcd_channels,
        )
        low_reference_change = compute_reference_change_metrics(
            baseline_probability=baseline_output["probability"],
            baseline_prediction=baseline_output["prediction"],
            ablated_probability=low_group_output["probability"],
            ablated_prediction=low_group_output["prediction"],
        )
        mcd_reference_change = compute_reference_change_metrics(
            baseline_probability=baseline_output["probability"],
            baseline_prediction=baseline_output["prediction"],
            ablated_probability=mcd_group_output["probability"],
            ablated_prediction=mcd_group_output["prediction"],
        )

        overlap_rows = build_overlap_rows(low_channels, mcd_channels)
        overlap_csv = stage_output_dir / "overlap_channels.csv"
        with overlap_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "channel_index_zero_based",
                    "channel_index_one_based",
                    "in_low_impact_group",
                    "in_mcd_low_impact_cluster",
                    "relation",
                ],
            )
            writer.writeheader()
            writer.writerows(overlap_rows)

        low_set = set(low_channels)
        mcd_set = set(mcd_channels)
        intersection = sorted(low_set & mcd_set)
        union_count = len(low_set | mcd_set)
        jaccard = float(len(intersection) / union_count) if union_count else 1.0

        overview_png = stage_output_dir / "comparison_overview.png"
        save_stage_overview(
            stage_name=stage_name,
            image_array=image_array,
            mask_array=mask_array,
            baseline_prediction=baseline_output["prediction"],
            low_prediction=low_group_output["prediction"],
            mcd_prediction=mcd_group_output["prediction"],
            low_info_lines=[
                f"count: {len(low_channels)}",
                f"delta_mean_iou: {float(low_group_summary['delta_mean_iou']):.4f}",
                f"max_per_sample_delta: {float(low_group_summary['max_per_sample_delta_mean_iou']):.4f}",
                f"ref_change_ratio: {float(low_reference_change['reference_prediction_change_ratio']):.4f}",
            ],
            mcd_info_lines=[
                f"cluster_id: {chosen_cluster_id}",
                f"role: {chosen_cluster_role}",
                f"count: {len(mcd_channels)}",
                f"delta_mean_iou: {float(chosen_mcd_row['delta_mean_iou']):.4f}",
                f"delta_foreground_iou: {float(chosen_mcd_row['delta_foreground_iou']):.4f}",
                f"ref_change_ratio: {float(mcd_reference_change['reference_prediction_change_ratio']):.4f}",
            ],
            overlap_info_lines=[
                f"intersection: {len(intersection)}",
                f"low_only: {len(low_set - mcd_set)}",
                f"mcd_only: {len(mcd_set - low_set)}",
                f"jaccard: {jaccard:.4f}",
            ],
            save_path=overview_png,
        )

        stage_payload = {
            "stage": stage_name,
            "reference_image": reference_name,
            "reference_selection": reference_meta,
            "low_impact_group": {
                "channel_count": int(len(low_channels)),
                "channel_indices_zero_based": low_channels,
                "summary": low_group_summary,
                "reference_change": low_reference_change,
                "gallery_manifest": str((stage_output_dir / "low_impact_group_gallery" / "manifest.json").resolve()),
            },
            "mcd_low_impact_cluster": {
                "selection_metric": args.mcd_rank_metric,
                "cluster_id": chosen_cluster_id,
                "cluster_role": chosen_cluster_role,
                "channel_count": int(len(mcd_channels)),
                "channel_indices_zero_based": mcd_channels,
                "ablation_summary": {
                    "delta_mean_iou": float(chosen_mcd_row["delta_mean_iou"]),
                    "delta_foreground_iou": float(chosen_mcd_row["delta_foreground_iou"]),
                    "channel_count": int(chosen_mcd_row["channel_count"]),
                },
                "reference_change": mcd_reference_change,
                "gallery_manifest": str((stage_output_dir / "mcd_low_impact_cluster_gallery" / "manifest.json").resolve()),
            },
            "overlap": {
                "intersection_count": int(len(intersection)),
                "intersection_channels_zero_based": intersection,
                "low_only_count": int(len(low_set - mcd_set)),
                "mcd_only_count": int(len(mcd_set - low_set)),
                "jaccard": jaccard,
            },
            "key_outputs": {
                "comparison_overview_png": str(overview_png.resolve()),
                "overlap_channels_csv": str(overlap_csv.resolve()),
                "paired_compare_pages_manifest": str((stage_output_dir / "paired_compare_pages" / "manifest.json").resolve()),
                "paired_compare_page_count": int(len(paired_pages)),
            },
        }
        summary_json = stage_output_dir / "summary.json"
        write_json(summary_json, stage_payload)

        stage_rows.append(
            {
                "stage": stage_name,
                "low_impact_group_channel_count": int(len(low_channels)),
                "mcd_cluster_id": chosen_cluster_id,
                "mcd_cluster_role": chosen_cluster_role,
                "mcd_cluster_channel_count": int(len(mcd_channels)),
                "overlap_count": int(len(intersection)),
                "jaccard": jaccard,
                "summary_json": str(summary_json.resolve()),
            }
        )
        print(
            f"[stage] {stage_name}: done, low_count={len(low_channels)}, "
            f"mcd_cluster={chosen_cluster_id}, mcd_count={len(mcd_channels)}, overlap={len(intersection)}"
        )

    run_summary_json = output_root / "run_summary.json"
    write_json(
        run_summary_json,
        {
            "method_name": "Low-impact group vs MCD cluster comparison",
            "checkpoint": str(checkpoint_path),
            "reference_image": reference_name,
            "reference_selection": reference_meta,
            "stages": stage_rows,
        },
    )
    write_method_bundle(
        output_dir=str(output_root),
        method_name="Low-impact group vs MCD cluster comparison",
        principle_lines=[
            "Reuse the already exported low-impact group and MCD clustering results instead of recomputing the two methods.",
            "For each stage, choose the MCD cluster with the smallest impact according to the selected ranking metric, then visualize both channel sets on the same reference input.",
            "Export matched gallery pages plus one overview figure so the two channel sets can be compared stage by stage.",
        ],
        summary_json=run_summary_json,
        extra_outputs={
            "wrapper_script": str(Path(__file__).resolve()),
            "low_impact_root": str(low_impact_root),
            "mcd_root": str(mcd_root),
        },
    )
    print(f"[done] results saved to {output_root}")


if __name__ == "__main__":
    main()
