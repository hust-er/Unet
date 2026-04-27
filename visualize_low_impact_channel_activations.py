import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import config1 as config
from model_utils import extract_named_features, load_model_from_checkpoint


STAGES = ["e1", "e2", "e3", "e4", "e5", "d1", "d2", "d3", "d4"]


def load_image_tensor(image_path: Path):
    image = Image.open(image_path).convert("RGB")
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(image_array.transpose(2, 0, 1))).unsqueeze(0)
    return tensor, image_array


def normalize_channel(channel: np.ndarray) -> np.ndarray:
    channel = channel.astype(np.float32)
    min_value = float(channel.min())
    max_value = float(channel.max())
    if max_value - min_value < 1e-8:
        return np.zeros_like(channel, dtype=np.float32)
    return (channel - min_value) / (max_value - min_value)


def read_selected_channels(stage_dir: Path) -> List[int]:
    csv_path = stage_dir / "selected_group_channels.csv"
    channels: List[int] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            channels.append(int(row["channel_index_zero_based"]))
    return channels


def make_selected_canvas(feature_map: torch.Tensor, selected_channels: List[int], padding: int = 1) -> np.ndarray:
    feature_np = feature_map.detach().cpu().numpy()
    selected_np = feature_np[selected_channels]
    channels, height, width = selected_np.shape

    cols = math.ceil(math.sqrt(channels))
    rows = math.ceil(channels / cols)
    canvas_h = rows * height + max(rows - 1, 0) * padding
    canvas_w = cols * width + max(cols - 1, 0) * padding
    canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    for idx, channel in enumerate(selected_np):
        row = idx // cols
        col = idx % cols
        top = row * (height + padding)
        left = col * (width + padding)
        canvas[top : top + height, left : left + width] = normalize_channel(channel)
    return canvas


def render_selected_activation_grid(ax, feature_map: torch.Tensor, selected_channels: List[int]) -> None:
    feature_np = feature_map.detach().cpu().numpy()
    channels = len(selected_channels)
    cols = math.ceil(math.sqrt(channels))
    rows = math.ceil(channels / cols)

    for idx, channel_index in enumerate(selected_channels):
        row = idx // cols
        col = idx % cols
        channel = normalize_channel(feature_np[channel_index])
        ax.imshow(
            channel,
            cmap="viridis",
            interpolation="nearest",
            extent=(col, col + 1, rows - row - 1, rows - row),
            aspect="auto",
        )
        ax.text(
            col + 0.04,
            rows - row - 0.08,
            f"c{channel_index}",
            color="white",
            fontsize=5.2,
            ha="left",
            va="top",
            bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none", "pad": 0.6},
        )

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.axis("off")


def render_overview(
    image_array: np.ndarray,
    image_name: str,
    named_features: Dict[str, torch.Tensor],
    selected_channels_by_stage: Dict[str, List[int]],
    output_path: Path,
    dpi: int,
) -> None:
    fig = plt.figure(figsize=(18, 10), dpi=dpi)
    grid = fig.add_gridspec(3, 4, width_ratios=[0.75, 1, 1, 1], wspace=0.06, hspace=0.28)

    ax_input = fig.add_subplot(grid[:, 0])
    ax_input.imshow(image_array)
    ax_input.set_title(f"reference input\n{image_name}", fontsize=13)
    ax_input.axis("off")

    for idx, stage in enumerate(STAGES):
        row = idx // 3
        col = idx % 3 + 1
        ax = fig.add_subplot(grid[row, col])
        selected_channels = selected_channels_by_stage[stage]
        render_selected_activation_grid(ax, named_features[stage], selected_channels)
        h, w = named_features[stage].shape[-2:]
        ax.set_title(f"{stage} low-impact activations | n={len(selected_channels)} | {h}x{w}", fontsize=10)

    fig.suptitle(
        "Low-impact group channel activations (original U-Net, selected channels only)",
        fontsize=18,
        y=0.98,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize activation maps of selected low-impact channels.")
    parser.add_argument("--image", default=str(Path(config.TEST_IMG_DIR) / "patches_151.png"))
    parser.add_argument("--checkpoint", default=config.CHECKPOINT_PATH_FINAL)
    parser.add_argument("--low-impact-root", default=str(Path("out_low_impact_group_search") / "u0_bs16_final"))
    parser.add_argument("--output", default=str(Path("plots_inclusion") / "low_impact_channel_activation_overview.png"))
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()

    image_path = Path(args.image)
    low_impact_root = Path(args.low_impact_root)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    selected_channels_by_stage = {
        stage: read_selected_channels(low_impact_root / stage)
        for stage in STAGES
    }

    model = load_model_from_checkpoint(
        checkpoint_path=Path(args.checkpoint),
        model_module_arg="archs_true",
        model_class_name="UNet",
        in_channels=config.IN_CHANNELS,
        num_classes=config.NUM_CLASSES,
        device=device,
    )
    image_tensor, image_array = load_image_tensor(image_path)
    image_tensor = image_tensor.to(device)
    _, named_features = extract_named_features(model, image_tensor)

    render_overview(
        image_array=image_array,
        image_name=image_path.name,
        named_features=named_features,
        selected_channels_by_stage=selected_channels_by_stage,
        output_path=Path(args.output),
        dpi=args.dpi,
    )
    print(f"Saved activation overview to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
