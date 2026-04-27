import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import config1 as config
from model_utils import extract_named_features, load_model_from_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize all channels of encoder and decoder feature maps."
    )
    parser.add_argument(
        "--image",
        type=str,
        default=r"NEU_patches_224_test/images/patches_113.png",
        help="Path to the input image. If omitted, the first test image is used.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=config.CHECKPOINT_PATH_FINAL,
        help="Path to the checkpoint file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="feature_visualizations",
        help="Directory used to save visualization results.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=config.DEVICE,
        help="Device to run the model on, for example cpu or cuda.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="DPI used when saving figures.",
    )
    return parser.parse_args()


def find_default_image() -> Path:
    search_dirs = [Path(config.TEST_IMG_DIR), Path(config.TRAIN_IMG_DIR)]
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    for directory in search_dirs:
        if not directory.exists():
            continue
        candidates = sorted(
            path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in suffixes
        )
        if candidates:
            return candidates[0]

    raise FileNotFoundError("No input image was found in the configured train/test folders.")


def load_image_tensor(image_path: Path) -> tuple[torch.Tensor, np.ndarray]:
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


def make_feature_canvas(feature_map: torch.Tensor, padding: int = 2) -> np.ndarray:
    feature_map = feature_map.detach().cpu()
    if feature_map.ndim == 4:
        feature_map = feature_map.squeeze(0)
    if feature_map.ndim != 3:
        raise ValueError(f"Expected feature map with 3 or 4 dims, got shape {tuple(feature_map.shape)}")
    feature_map = feature_map.numpy()
    channels, height, width = feature_map.shape

    cols = math.ceil(math.sqrt(channels))
    rows = math.ceil(channels / cols)

    canvas_height = rows * height + (rows - 1) * padding
    canvas_width = cols * width + (cols - 1) * padding
    canvas = np.zeros((canvas_height, canvas_width), dtype=np.float32)

    for channel_index in range(channels):
        row = channel_index // cols
        col = channel_index % cols
        top = row * (height + padding)
        left = col * (width + padding)
        canvas[top : top + height, left : left + width] = normalize_channel(feature_map[channel_index])

    return canvas


def save_feature_figure(feature_map: torch.Tensor, layer_name: str, save_path: Path, dpi: int) -> None:
    if feature_map.ndim == 4:
        channels = int(feature_map.shape[1])
        height = int(feature_map.shape[2])
        width = int(feature_map.shape[3])
    elif feature_map.ndim == 3:
        channels = int(feature_map.shape[0])
        height = int(feature_map.shape[1])
        width = int(feature_map.shape[2])
    else:
        raise ValueError(f"Expected feature map with 3 or 4 dims, got shape {tuple(feature_map.shape)}")
    cols = math.ceil(math.sqrt(channels))
    rows = math.ceil(channels / cols)

    canvas = make_feature_canvas(feature_map)
    figure_width = max(6.0, cols * 1.2)
    figure_height = max(6.0, rows * 1.2)

    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    ax.imshow(canvas, cmap="viridis")
    ax.set_title(f"{layer_name} | channels={channels} | size={height}x{width}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_input_reference(image_array: np.ndarray, save_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image_array)
    ax.set_title("input")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()

    image_path = Path(args.image) if args.image else find_default_image()
    checkpoint_path = Path(args.checkpoint)
    output_root = Path(args.output_dir) / image_path.stem
    output_root.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device(args.device)
    model = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        model_module_arg="archs_true",
        model_class_name="UNet",
        in_channels=config.IN_CHANNELS,
        num_classes=config.NUM_CLASSES,
        device=device,
    )
    image_tensor, image_array = load_image_tensor(image_path)
    image_tensor = image_tensor.to(device)

    _, feature_dict = extract_named_features(model, image_tensor)

    save_input_reference(image_array, output_root / "input.png", args.dpi)

    for layer_name, feature_map in feature_dict.items():
        save_path = output_root / f"{layer_name}.png"
        save_feature_figure(feature_map, layer_name, save_path, args.dpi)
        print(f"Saved {layer_name} to {save_path}")

    print(f"All feature maps were saved to {output_root.resolve()}")


if __name__ == "__main__":
    main()
