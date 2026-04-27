import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

import config1 as config
from archs_true import UNet as DenseUNet
from dataset import SegmentationDataset
from losses import get_loss_fn
from metrics import compute_metrics_from_logits
from unet_cut import STAGE_ORDER, build_model_from_low_impact_results, summarize_keep_map


def ensure_parent_dir(file_path: str) -> None:
    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def set_global_seed(seed: int = config.INITIALIZATION_SEED, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def make_split_indices(n_total: int, split_seed: int, train_ratio: float = 0.9):
    n_train = int(n_total * train_ratio)
    generator = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(n_total, generator=generator).tolist()
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]
    return train_idx, val_idx


def worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def get_dataloaders(
    split_seed: int = config.INITIALIZATION_SEED,
    train_seed: int = config.TRAIN_SEED,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
):
    all_files = sorted(
        file_name
        for file_name in os.listdir(config.TRAIN_IMG_DIR)
        if os.path.isfile(os.path.join(config.TRAIN_IMG_DIR, file_name))
    )
    n_total = len(all_files)
    train_idx, val_idx = make_split_indices(n_total, split_seed, train_ratio=0.9)

    print(f"Total: {n_total}, Train: {len(train_idx)}, Val: {len(val_idx)}")

    train_dataset_full = SegmentationDataset(
        config.TRAIN_IMG_DIR,
        config.TRAIN_MASK_DIR,
        filenames=all_files,
        transform=None,
    )
    val_dataset_full = SegmentationDataset(
        config.TRAIN_IMG_DIR,
        config.TRAIN_MASK_DIR,
        filenames=all_files,
        transform=None,
    )

    train_dataset = Subset(train_dataset_full, train_idx)
    val_dataset = Subset(val_dataset_full, val_idx)
    loader_generator = torch.Generator().manual_seed(train_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        persistent_workers=(num_workers > 0),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        persistent_workers=(num_workers > 0),
        pin_memory=True,
    )
    return train_loader, val_loader


def extract_logits(model_output: torch.Tensor):
    if isinstance(model_output, (tuple, list)):
        return model_output[0]
    return model_output


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def train_one_epoch(model, loader, optimizer, loss_fn, device, num_classes):
    model.train()
    epoch_loss = 0.0
    total_pix_acc = 0.0
    total_miou = 0.0
    count = 0

    for images, masks in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = extract_logits(model(images))
        loss = loss_fn(logits, masks)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * images.size(0)
        pix_acc, miou, _ = compute_metrics_from_logits(logits, masks, num_classes)
        total_pix_acc += pix_acc
        total_miou += miou
        count += 1

    return epoch_loss / len(loader.dataset), total_pix_acc / count, total_miou / count


@torch.no_grad()
def validate(model, loader, loss_fn, device, num_classes):
    model.eval()
    epoch_loss = 0.0
    total_pix_acc = 0.0
    total_miou = 0.0
    count = 0

    for images, masks in tqdm(loader, desc="Val", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = extract_logits(model(images))
        loss = loss_fn(logits, masks)

        epoch_loss += loss.item() * images.size(0)
        pix_acc, miou, _ = compute_metrics_from_logits(logits, masks, num_classes)
        total_pix_acc += pix_acc
        total_miou += miou
        count += 1

    return epoch_loss / len(loader.dataset), total_pix_acc / count, total_miou / count


def parse_stage_spec(stage_spec: str) -> List[str]:
    normalized = stage_spec.strip().lower()
    if normalized in {"all", "*"}:
        return list(STAGE_ORDER)

    tokens = [
        token.strip().lower()
        for token in normalized.replace(",", "+").split("+")
        if token.strip()
    ]
    invalid = [token for token in tokens if token not in STAGE_ORDER]
    if invalid:
        raise ValueError(f"Unknown stage names: {invalid}")
    return tokens


def build_run_tag(stage_names: Sequence[str], user_tag: Optional[str]) -> str:
    if user_tag:
        return user_tag
    if list(stage_names) == list(STAGE_ORDER):
        return "u0_bs16_cut_all"
    return "u0_bs16_cut_" + "_".join(stage_names)


def make_output_paths(run_tag: str) -> Dict[str, str]:
    checkpoint_dir = Path(config.CHECKPOINT_PATH).parent
    plot_dir = Path(config.RECORD).parent

    return {
        "best_checkpoint": str(checkpoint_dir / f"{run_tag}_best.pth"),
        "final_checkpoint": str(checkpoint_dir / f"{run_tag}_final.pth"),
        "record": str(plot_dir / f"{run_tag}_training_logs.npz"),
        "plot_loss": str(plot_dir / f"{run_tag}_loss_curve.png"),
        "plot_iou": str(plot_dir / f"{run_tag}_IoU_curve.png"),
        "summary": str(plot_dir / f"{run_tag}_summary.json"),
    }


def save_summary(summary_path: str, summary: Dict) -> None:
    ensure_parent_dir(summary_path)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retrain a structured-pruned UNet.")
    parser.add_argument(
        "--low-impact-root",
        default=str(Path("out_low_impact_group_search") / "u0_bs16_final"),
        help="Root directory containing selected_group_channels.csv for each stage.",
    )
    parser.add_argument(
        "--dense-checkpoint",
        default=config.CHECKPOINT_PATH_FINAL,
        help="Original dense UNet checkpoint used to initialize the structured-pruned model.",
    )
    parser.add_argument(
        "--stages",
        default="all",
        help="Stages to prune using low-impact channels, e.g. all or e1+e2+d1.",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="Optional output name prefix. Defaults to a name derived from stages.",
    )
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--split-seed", type=int, default=config.INITIALIZATION_SEED)
    parser.add_argument("--train-seed", type=int, default=config.TRAIN_SEED)
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Do not initialize from the dense checkpoint; train the pruned structure from scratch.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    selected_stages = parse_stage_spec(args.stages)
    run_tag = build_run_tag(selected_stages, args.run_tag)
    output_paths = make_output_paths(run_tag)

    print(f"Selected stages: {selected_stages}")
    print(f"Run tag: {run_tag}")

    set_global_seed(seed=args.split_seed)
    device = torch.device(args.device)
    num_classes = config.NUM_CLASSES

    train_loader, val_loader = get_dataloaders(
        split_seed=args.split_seed,
        train_seed=args.train_seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    checkpoint_path = None if args.random_init else args.dense_checkpoint
    model = build_model_from_low_impact_results(
        low_impact_root=args.low_impact_root,
        checkpoint_path=checkpoint_path,
        input_channels=config.IN_CHANNELS,
        num_classes=num_classes,
        map_location="cpu",
        stages=selected_stages,
    ).to(device)

    dense_model = DenseUNet(
        input_channels=config.IN_CHANNELS,
        num_classes=num_classes,
    )
    dense_param_count = count_parameters(dense_model)
    pruned_param_count = count_parameters(model)
    keep_summary = summarize_keep_map(model.keep_map)

    print(f"Dense params:  {dense_param_count}")
    print(f"Pruned params: {pruned_param_count}")
    print(f"Compression ratio: {pruned_param_count / dense_param_count:.4f}")
    print("Stage keep summary:")
    for stage_name in STAGE_ORDER:
        stage_summary = keep_summary[stage_name]
        marker = "*" if stage_name in selected_stages else "-"
        print(
            f"  {marker} {stage_name}: keep {stage_summary['kept']} / {stage_summary['original']} "
            f"(drop {stage_summary['dropped']})"
        )

    loss_fn = get_loss_fn(num_classes=num_classes, use_dice=True, dice_weight=0.5)
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    initial_val_loss, initial_val_pix_acc, initial_val_miou = validate(
        model,
        val_loader,
        loss_fn,
        device,
        num_classes,
    )
    print(
        "Before retraining | "
        f"Val Loss: {initial_val_loss:.4f} | "
        f"PixAcc: {initial_val_pix_acc:.4f} | "
        f"mIoU: {initial_val_miou:.4f}"
    )

    best_val_miou = float("-inf")
    best_epoch = 0
    history = {
        "train_losses": [],
        "val_losses": [],
        "train_ious": [],
        "val_ious": [],
    }

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch [{epoch}/{args.epochs}]")

        train_loss, train_pix_acc, train_miou = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            num_classes,
        )
        val_loss, val_pix_acc, val_miou = validate(
            model,
            val_loader,
            loss_fn,
            device,
            num_classes,
        )

        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)
        history["train_ious"].append(train_miou)
        history["val_ious"].append(val_miou)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | PixAcc: {val_pix_acc:.4f} | mIoU: {val_miou:.4f}")

        if val_miou > best_val_miou:
            best_val_miou = val_miou
            best_epoch = epoch
            ensure_parent_dir(output_paths["best_checkpoint"])
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_miou": val_miou,
                    "run_tag": run_tag,
                    "selected_stages": list(selected_stages),
                    "keep_map": {stage: list(indices) for stage, indices in model.keep_map.items()},
                },
                output_paths["best_checkpoint"],
            )
            print(f"Saved best model to {output_paths['best_checkpoint']}, mIoU={val_miou:.4f}")

    ensure_parent_dir(output_paths["final_checkpoint"])
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": args.epochs,
            "train_loss": history["train_losses"][-1] if history["train_losses"] else None,
            "val_miou": history["val_ious"][-1] if history["val_ious"] else None,
            "run_tag": run_tag,
            "selected_stages": list(selected_stages),
            "keep_map": {stage: list(indices) for stage, indices in model.keep_map.items()},
        },
        output_paths["final_checkpoint"],
    )
    print(f"Saved final model to {output_paths['final_checkpoint']}")

    epochs = range(1, len(history["train_losses"]) + 1)
    ensure_parent_dir(output_paths["record"])
    np.savez(
        output_paths["record"],
        train_losses=np.array(history["train_losses"]),
        val_losses=np.array(history["val_losses"]),
        train_ious=np.array(history["train_ious"]),
        val_ious=np.array(history["val_ious"]),
    )

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_losses"], label="Train Loss", linewidth=2, linestyle="--")
    plt.plot(epochs, history["val_losses"], label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Structured-Pruned UNet: Training vs Validation Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    ensure_parent_dir(output_paths["plot_loss"])
    plt.savefig(output_paths["plot_loss"], dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_ious"], label="Train IoU", linewidth=2, linestyle="--")
    plt.plot(epochs, history["val_ious"], label="Validation IoU", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.title("Structured-Pruned UNet: Training vs Validation IoU")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    ensure_parent_dir(output_paths["plot_iou"])
    plt.savefig(output_paths["plot_iou"], dpi=300, bbox_inches="tight")
    plt.close()

    summary = {
        "run_tag": run_tag,
        "selected_stages": list(selected_stages),
        "low_impact_root": args.low_impact_root,
        "dense_checkpoint": None if args.random_init else args.dense_checkpoint,
        "random_init": args.random_init,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "split_seed": args.split_seed,
        "train_seed": args.train_seed,
        "dense_param_count": dense_param_count,
        "pruned_param_count": pruned_param_count,
        "compression_ratio": pruned_param_count / dense_param_count,
        "keep_summary": keep_summary,
        "initial_val_loss": initial_val_loss,
        "initial_val_pix_acc": initial_val_pix_acc,
        "initial_val_miou": initial_val_miou,
        "best_epoch": best_epoch,
        "best_val_miou": best_val_miou,
        "final_val_miou": history["val_ious"][-1] if history["val_ious"] else None,
        "output_paths": output_paths,
    }
    save_summary(output_paths["summary"], summary)
    print(f"Saved summary to {output_paths['summary']}")
    print(f"Best mIoU={best_val_miou:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
