from typing import Dict, List, Tuple

import torch


def _build_confusion_matrix(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    preds = preds.reshape(-1).long()
    targets = targets.reshape(-1).long()
    valid = (targets >= 0) & (targets < num_classes)
    encoded = num_classes * targets[valid] + preds[valid]
    confusion = torch.bincount(encoded, minlength=num_classes * num_classes)
    return confusion.reshape(num_classes, num_classes)


def _metrics_from_confusion(confusion: torch.Tensor, eps: float) -> Tuple[float, float, List[float]]:
    confusion = confusion.float()
    total = confusion.sum()
    pixel_accuracy = (confusion.diag().sum() / (total + eps)).item()

    union = confusion.sum(dim=1) + confusion.sum(dim=0) - confusion.diag()
    class_iou = ((confusion.diag() + eps) / (union + eps)).tolist()
    mean_iou = sum(class_iou) / len(class_iou)
    return pixel_accuracy, mean_iou, class_iou


def compute_metrics_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> Tuple[float, float, Dict[str, List[float]]]:
    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    if num_classes <= 1 or logits.shape[1] == 1:
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).long()
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        binary_targets = (targets >= threshold).long()

        confusion = _build_confusion_matrix(preds, binary_targets, num_classes=2)
        pixel_accuracy, mean_iou, class_iou = _metrics_from_confusion(confusion, eps)
        return pixel_accuracy, mean_iou, {"iou_per_class": class_iou}

    preds = torch.argmax(logits, dim=1)
    if targets.ndim == 4 and targets.shape[1] == 1:
        targets = targets.squeeze(1)
    elif targets.ndim == 4 and targets.shape[1] == logits.shape[1]:
        targets = targets.argmax(dim=1)

    confusion = _build_confusion_matrix(preds, targets, num_classes=num_classes)
    pixel_accuracy, mean_iou, class_iou = _metrics_from_confusion(confusion, eps)
    return pixel_accuracy, mean_iou, {"iou_per_class": class_iou}
