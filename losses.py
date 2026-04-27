from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _prepare_binary_target(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if targets.ndim == logits.ndim - 1:
        targets = targets.unsqueeze(1)
    return targets.float()


class DiceLoss(nn.Module):
    def __init__(self, num_classes: int = 1, smooth: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.num_classes <= 1 or logits.shape[1] == 1:
            targets = _prepare_binary_target(logits, targets)
            probs = torch.sigmoid(logits)

            probs = probs.flatten(1)
            targets = targets.flatten(1)

            intersection = (probs * targets).sum(dim=1)
            denominator = probs.sum(dim=1) + targets.sum(dim=1)
            dice_score = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
            return 1.0 - dice_score.mean()

        if targets.ndim == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        elif targets.ndim == 4 and targets.shape[1] == logits.shape[1]:
            targets = targets.argmax(dim=1)

        targets = targets.long()
        probs = torch.softmax(logits, dim=1)
        one_hot_targets = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()

        probs = probs.flatten(2)
        one_hot_targets = one_hot_targets.flatten(2)

        intersection = (probs * one_hot_targets).sum(dim=2)
        denominator = probs.sum(dim=2) + one_hot_targets.sum(dim=2)
        dice_score = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice_score.mean()


class CombinedSegmentationLoss(nn.Module):
    def __init__(self, num_classes: int = 1, use_dice: bool = True, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_dice = use_dice
        self.dice_weight = dice_weight
        self.base_loss = nn.BCEWithLogitsLoss() if num_classes <= 1 else nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss(num_classes=num_classes)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.num_classes <= 1 or logits.shape[1] == 1:
            base_targets = _prepare_binary_target(logits, targets)
        else:
            if targets.ndim == 4 and targets.shape[1] == 1:
                base_targets = targets.squeeze(1).long()
            elif targets.ndim == 4 and targets.shape[1] == logits.shape[1]:
                base_targets = targets.argmax(dim=1).long()
            else:
                base_targets = targets.long()

        loss = self.base_loss(logits, base_targets)
        if not self.use_dice:
            return loss

        dice = self.dice_loss(logits, targets)
        return (1.0 - self.dice_weight) * loss + self.dice_weight * dice


def get_loss_fn(num_classes: int = 1, use_dice: bool = True, dice_weight: float = 0.5) -> nn.Module:
    return CombinedSegmentationLoss(
        num_classes=num_classes,
        use_dice=use_dice,
        dice_weight=dice_weight,
    )
