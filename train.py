# train.py

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

import config1 as config
from archs_true import UNet
from dataset import SegmentationDataset
from losses import get_loss_fn
from metrics import compute_metrics_from_logits
from tcnn_l_s import HybridSegNet


def ensure_parent_dir(file_path: str):
    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def set_global_seed(seed: int = config.INITIALIZATION_SEED, deterministic: bool = True):
    """用于训练随机性：初始化、dataloader shuffle、增强等"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def make_split_indices(n_total: int, split_seed: int, train_ratio: float = 0.9):
    """只负责划分：保证每次训练的 train/val index 不变"""
    n_train = int(n_total * train_ratio)

    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(n_total, generator=g).tolist()
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]
    return train_idx, val_idx


def worker_init_fn(worker_id: int):
    """让每个 worker 的 numpy/random 随机源也跟着 torch 的 seed 走"""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def get_dataloaders(split_seed: int = 42, train_seed: int = config.TRAIN_SEED):
    all_files = sorted(
        f
        for f in os.listdir(config.TRAIN_IMG_DIR)
        if os.path.isfile(os.path.join(config.TRAIN_IMG_DIR, f))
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

    g_loader = torch.Generator().manual_seed(train_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        generator=g_loader,
        num_workers=config.NUM_WORKERS,
        worker_init_fn=worker_init_fn,
        persistent_workers=(config.NUM_WORKERS > 0),
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        worker_init_fn=worker_init_fn,
        persistent_workers=(config.NUM_WORKERS > 0),
        pin_memory=True,
    )

    return train_loader, val_loader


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
        logits = model(images)

        loss = loss_fn(logits, masks)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * images.size(0)
        pix_acc, miou, _ = compute_metrics_from_logits(logits, masks, num_classes)
        total_pix_acc += pix_acc
        total_miou += miou
        count += 1

    return (
        epoch_loss / len(loader.dataset),
        total_pix_acc / count,
        total_miou / count,
    )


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

        logits = model(images)
        loss = loss_fn(logits, masks)

        epoch_loss += loss.item() * images.size(0)

        pix_acc, miou, _ = compute_metrics_from_logits(logits, masks, num_classes)
        total_pix_acc += pix_acc
        total_miou += miou
        count += 1

    return (
        epoch_loss / len(loader.dataset),
        total_pix_acc / count,
        total_miou / count,
    )


def main():
    device = config.DEVICE
    num_classes = config.NUM_CLASSES
    set_global_seed()
    train_loader, val_loader = get_dataloaders()

    model = UNet(
        input_channels=config.IN_CHANNELS,
        num_classes=num_classes,
    ).to(device)
    # ckpt = torch.load(config.CHECKPOINT_PATH_FINAL, map_location=device)
    # model.load_state_dict(ckpt["model_state_dict"], strict=False)
    # print(f"Loaded checkpoint from {config.CHECKPOINT_PATH_FINAL}, epoch={ckpt['epoch']}, val_miou={ckpt['val_miou']:.4f}")

    # model = HybridSegNet(in_ch=config.IN_CHANNELS, out_ch=num_classes).to(device)
    # ckpt = torch.load(config.CHECKPOINT_PATH, map_location=device)
    # model.load_state_dict(ckpt["model_state_dict"], strict=False)
    # print(f"Loaded checkpoint from {config.CHECKPOINT_PATH}, epoch={ckpt['epoch']}, val_miou={ckpt['val_miou']:.4f}")

    loss_fn = get_loss_fn(num_classes=num_classes, use_dice=True, dice_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=config.LR)
    # optimizer = optim.SGD(model.parameters(), lr=config.LR)

    best_val_miou = 0.5
    train_losses, val_losses = [], []
    train_ious, val_ious = [], []

    for epoch in range(1, config.NUM_EPOCHS + 1):
        print(f"\nEpoch [{epoch}/{config.NUM_EPOCHS}]")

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
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_ious.append(train_miou)
        val_ious.append(val_miou)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | PixAcc: {val_pix_acc:.4f} | mIoU: {val_miou:.4f}")

        if val_miou > best_val_miou:
            best_val_miou = val_miou
            ensure_parent_dir(config.CHECKPOINT_PATH)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_miou": val_miou,
                },
                config.CHECKPOINT_PATH,
            )
            print(f"Saved best model to {config.CHECKPOINT_PATH}, mIoU={val_miou:.4f}")

    ensure_parent_dir(config.CHECKPOINT_PATH_FINAL)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_miou": val_miou,
        },
        config.CHECKPOINT_PATH_FINAL,
    )
    print(f"Saved best model to {config.CHECKPOINT_PATH_FINAL}, mIoU={val_miou:.4f}")

    epochs = range(1, len(train_losses) + 1)
    ensure_parent_dir(config.RECORD)
    np.savez(
        config.RECORD,
        train_losses=np.array(train_losses),
        val_losses=np.array(val_losses),
        train_ious=np.array(train_ious),
        val_ious=np.array(val_ious),
    )

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss", linewidth=2, linestyle="--")
    plt.plot(epochs, val_losses, label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    ensure_parent_dir(config.PLOT_LOSS)
    plt.savefig(config.PLOT_LOSS, dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_ious, label="Train IoU", linewidth=2, linestyle="--")
    plt.plot(epochs, val_ious, label="Validation IoU", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.title("Training vs Validation IoU")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    ensure_parent_dir(config.PLOT_IOU)
    plt.savefig(config.PLOT_IOU, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"best mIoU={best_val_miou:.4f}")


if __name__ == "__main__":
    main()
