import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import config1 as config
from analysis_runtime_utils import build_dataset
from mean_experiment_utils import dataset_filenames, extract_stage_feature_map, load_image_and_mask, normalize_map, parse_stage_spec
from model_utils import load_model_from_checkpoint, run_model_forward


DEFAULT_STAGE_SPEC = "e1+e2+e3+e4+e5+d1+d2+d3+d4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export all channels for every MCD cluster as paged gallery images on one reference input."
    )
    parser.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH_FINAL, help="Model checkpoint.")
    parser.add_argument(
        "--results-root",
        type=str,
        default=None,
        help="Existing MCD result root. Default: out_3/<checkpoint_stem>.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=DEFAULT_STAGE_SPEC,
        help="Stage spec, for example 'e1+e2+e3+e4+e5+d1+d2+d3+d4'.",
    )
    parser.add_argument("--device", type=str, default=config.DEVICE, help="cpu or cuda.")
    parser.add_argument("--eval-image-dir", type=str, default=config.TEST_IMG_DIR, help="Evaluation image directory.")
    parser.add_argument("--eval-mask-dir", type=str, default=config.TEST_MASK_DIR, help="Evaluation mask directory.")
    parser.add_argument("--eval-split", type=str, default="all", choices=["all", "train", "val"], help="Optional split within the eval directory.")
    parser.add_argument("--split-seed", type=int, default=config.INITIALIZATION_SEED, help="Seed used for train/val split selection.")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train ratio used for split selection.")
    parser.add_argument("--reference-image", type=str, default=None, help="Optional fixed reference image name.")
    parser.add_argument(
        "--gallery-dir-name",
        type=str,
        default="cluster_channel_galleries",
        help="Subdirectory name used under each stage output folder.",
    )
    parser.add_argument(
        "--channels-per-page",
        type=int,
        default=24,
        help="How many channel overlays to place on one gallery page.",
    )
    parser.add_argument("--columns", type=int, default=6, help="How many columns to use in each gallery page.")
    parser.add_argument("--dpi", type=int, default=170, help="Saved image DPI.")
    return parser.parse_args()


def resolve_checkpoint_path(checkpoint_arg: str) -> Path:
    checkpoint_path = Path(checkpoint_arg).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    return checkpoint_path.resolve()


def resolve_results_root(results_root_arg: Optional[str], checkpoint_path: Path) -> Path:
    if results_root_arg:
        results_root = Path(results_root_arg).expanduser()
        if not results_root.is_absolute():
            results_root = Path.cwd() / results_root
        return results_root.resolve()
    return (Path.cwd() / "out_3" / checkpoint_path.stem).resolve()


def sanitize_filename_token(text: str) -> str:
    kept = []
    for char in str(text).strip().lower():
        if char.isalnum() or char in {"-", "_"}:
            kept.append(char)
        elif char in {" ", "/"}:
            kept.append("_")
    cleaned = "".join(kept).strip("_")
    return cleaned or "cluster"


def pick_reference_image(
    image_dir: Path,
    mask_dir: Path,
    explicit_name: Optional[str] = None,
    allowed_filenames: Optional[Sequence[str]] = None,
) -> Tuple[str, Dict[str, Union[float, str]]]:
    if explicit_name:
        image_path = image_dir / explicit_name
        mask_path = mask_dir / explicit_name
        if not image_path.exists():
            raise FileNotFoundError(f"Reference image was not found: {image_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Reference mask was not found: {mask_path}")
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
        foreground_ratio = float(positive.mean())
        foreground_pixels = int(positive.sum())
        if foreground_ratio > best_ratio or (abs(foreground_ratio - best_ratio) < 1e-8 and foreground_pixels > best_pixels):
            best_name = candidate_name
            best_ratio = foreground_ratio
            best_pixels = foreground_pixels

    if best_name is None:
        raise RuntimeError(f"No valid image/mask pairs were found in {image_dir} and {mask_dir}.")

    return best_name, {
        "selection_reason": "largest_foreground_mask",
        "foreground_ratio": best_ratio,
        "foreground_pixels": best_pixels,
    }


@torch.no_grad()
def extract_stage_maps_for_reference(
    model: torch.nn.Module,
    image_path: Path,
    stage_names: Sequence[str],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).to(device)
    _, encoder_features, decoder_features = run_model_forward(model, tensor)
    stage_feature_map = extract_stage_feature_map(encoder_features, decoder_features, stage_names)

    upsampled_maps: Dict[str, np.ndarray] = {}
    for stage_name in stage_names:
        upsampled = F.interpolate(
            stage_feature_map[stage_name],
            size=image.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0]
        upsampled_maps[stage_name] = upsampled.detach().cpu().numpy()
    return upsampled_maps


def read_cluster_assignments(assignments_csv: Path) -> Dict[int, List[int]]:
    cluster_members: Dict[int, List[int]] = {}
    with assignments_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            cluster_id = int(row["cluster_id"])
            channel_index = int(row["channel_index_zero_based"])
            cluster_members.setdefault(cluster_id, []).append(channel_index)
    return {cluster_id: sorted(channels) for cluster_id, channels in sorted(cluster_members.items())}


def read_cluster_roles(role_csv: Path) -> Dict[int, Dict[str, object]]:
    roles: Dict[int, Dict[str, object]] = {}
    with role_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            cluster_id = int(row["cluster_id"])
            roles[cluster_id] = {
                "cluster_role": str(row["cluster_role"]),
                "channel_count": int(row["channel_count"]),
                "representative_channel_zero_based": int(row["representative_channel_zero_based"]),
            }
    return roles


def chunk_channels(channel_indices: Sequence[int], chunk_size: int) -> List[List[int]]:
    return [list(channel_indices[start : start + chunk_size]) for start in range(0, len(channel_indices), chunk_size)]


def draw_mask_outline(axis, mask_array: np.ndarray) -> None:
    axis.contour(mask_array, levels=[0.5], colors=["lime"], linewidths=0.65)


def save_cluster_gallery_page(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    stage_map: np.ndarray,
    stage_name: str,
    cluster_id: int,
    cluster_role: str,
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
    draw_mask_outline(flat_axes[0], mask_array)
    flat_axes[0].set_title("input", fontsize=10)
    flat_axes[0].axis("off")

    flat_axes[1].imshow(mask_array, cmap="gray", vmin=0.0, vmax=1.0)
    flat_axes[1].set_title("mask", fontsize=10)
    flat_axes[1].axis("off")

    for axis, channel_index in zip(flat_axes[2:], channel_indices):
        axis.imshow(image_array)
        axis.imshow(normalize_map(stage_map[channel_index]), cmap="magma", alpha=0.68)
        draw_mask_outline(axis, mask_array)
        axis.set_title(f"c{channel_index}", fontsize=9)
        axis.axis("off")

    used_axes = context_panels + len(channel_indices)
    for axis in flat_axes[used_axes:]:
        axis.axis("off")

    fig.suptitle(
        (
            f"{stage_name} | cluster {cluster_id} | {cluster_role} | "
            f"page {page_index}/{page_count} | ref {reference_name}"
        ),
        fontsize=14,
    )
    fig.text(0.5, 0.012, "green contour = mask boundary", ha="center", va="bottom", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_reference_panels(image_array: np.ndarray, mask_array: np.ndarray, save_dir: Path) -> None:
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


def export_stage_galleries(
    stage_name: str,
    stage_output_dir: Path,
    image_array: np.ndarray,
    mask_array: np.ndarray,
    stage_map: np.ndarray,
    reference_name: str,
    reference_meta: Dict[str, Union[float, str]],
    channels_per_page: int,
    columns: int,
    dpi: int,
    gallery_dir_name: str,
) -> None:
    assignments_csv = stage_output_dir / "cluster_assignments.csv"
    role_csv = stage_output_dir / "cluster_role_summary.csv"
    if not assignments_csv.exists():
        raise FileNotFoundError(f"Missing cluster assignments: {assignments_csv}")
    if not role_csv.exists():
        raise FileNotFoundError(f"Missing cluster role summary: {role_csv}")

    cluster_members = read_cluster_assignments(assignments_csv)
    cluster_roles = read_cluster_roles(role_csv)

    gallery_dir = stage_output_dir / gallery_dir_name
    save_reference_panels(image_array=image_array, mask_array=mask_array, save_dir=gallery_dir)

    manifest_clusters: List[Dict[str, object]] = []
    for cluster_id, channel_indices in cluster_members.items():
        cluster_meta = cluster_roles.get(cluster_id, {})
        cluster_role = str(cluster_meta.get("cluster_role", "unknown"))
        pages = chunk_channels(channel_indices, channels_per_page)
        role_token = sanitize_filename_token(cluster_role)

        saved_pages: List[str] = []
        for page_index, page_channels in enumerate(pages, start=1):
            save_path = gallery_dir / f"cluster_{cluster_id}_{role_token}_page_{page_index:02d}.png"
            save_cluster_gallery_page(
                image_array=image_array,
                mask_array=mask_array,
                stage_map=stage_map,
                stage_name=stage_name,
                cluster_id=cluster_id,
                cluster_role=cluster_role,
                reference_name=reference_name,
                channel_indices=page_channels,
                page_index=page_index,
                page_count=len(pages),
                save_path=save_path,
                columns=columns,
                dpi=dpi,
            )
            saved_pages.append(str(save_path.resolve()))

        manifest_clusters.append(
            {
                "cluster_id": cluster_id,
                "cluster_role": cluster_role,
                "channel_count": len(channel_indices),
                "channel_indices_zero_based": channel_indices,
                "page_count": len(pages),
                "saved_pages": saved_pages,
                "representative_channel_zero_based": cluster_meta.get("representative_channel_zero_based"),
            }
        )

    manifest = {
        "stage": stage_name,
        "reference_image": reference_name,
        "reference_selection": reference_meta,
        "gallery_dir": str(gallery_dir.resolve()),
        "channels_per_page": channels_per_page,
        "columns": columns,
        "clusters": manifest_clusters,
    }
    with (gallery_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    results_root = resolve_results_root(args.results_root, checkpoint_path)
    stage_names = parse_stage_spec(args.stage)
    image_dir = Path(args.eval_image_dir)
    mask_dir = Path(args.eval_mask_dir)

    if not results_root.exists():
        raise FileNotFoundError(f"MCD results root was not found: {results_root}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Eval image dir was not found: {image_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Eval mask dir was not found: {mask_dir}")

    eval_dataset = build_dataset(
        args.eval_image_dir,
        args.eval_mask_dir,
        max_samples=None,
        seed=42,
        split=args.eval_split,
        split_seed=args.split_seed,
        train_ratio=args.train_ratio,
    )
    eval_filenames = dataset_filenames(eval_dataset)
    reference_name, reference_meta = pick_reference_image(
        image_dir=image_dir,
        mask_dir=mask_dir,
        explicit_name=args.reference_image,
        allowed_filenames=eval_filenames,
    )
    image_path = image_dir / reference_name
    mask_path = mask_dir / reference_name
    image_array, mask_array = load_image_and_mask(image_path, mask_path)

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

    stage_maps = extract_stage_maps_for_reference(
        model=model,
        image_path=image_path,
        stage_names=stage_names,
        device=device,
    )

    run_manifest = {
        "checkpoint": str(checkpoint_path),
        "results_root": str(results_root),
        "reference_image": reference_name,
        "reference_selection": reference_meta,
        "stages": [],
    }
    for stage_name in stage_names:
        stage_output_dir = results_root / stage_name
        if not stage_output_dir.exists():
            raise FileNotFoundError(f"Stage output dir was not found: {stage_output_dir}")
        export_stage_galleries(
            stage_name=stage_name,
            stage_output_dir=stage_output_dir,
            image_array=image_array,
            mask_array=mask_array,
            stage_map=stage_maps[stage_name],
            reference_name=reference_name,
            reference_meta=reference_meta,
            channels_per_page=args.channels_per_page,
            columns=args.columns,
            dpi=args.dpi,
            gallery_dir_name=args.gallery_dir_name,
        )
        run_manifest["stages"].append(
            {
                "stage": stage_name,
                "gallery_dir": str((stage_output_dir / args.gallery_dir_name).resolve()),
            }
        )

    with (results_root / "mcd_cluster_channel_gallery_run.json").open("w", encoding="utf-8") as handle:
        json.dump(run_manifest, handle, ensure_ascii=False, indent=2)

    print(f"Reference image: {reference_name}")
    for stage_name in stage_names:
        print(f"Saved galleries for {stage_name} -> {results_root / stage_name / args.gallery_dir_name}")


if __name__ == "__main__":
    main()
