import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch import optim

import config1 as config
from analysis_runtime_utils import build_dataset, build_loader, resolve_checkpoint_path, save_csv, set_seed
from cut_branch import (
    build_finetune_loaders,
    build_metric_row,
    build_prune_map,
    combine_per_sample_tables,
    merge_per_sample_rows,
    predict_reference_with_prune_map,
    resolve_low_impact_root,
    run_one_epoch_with_masks,
    save_prune_compare_figure,
    stage_mask_map_from_prune_map,
    summarize_pruned_deltas,
)
from losses import get_loss_fn
from low_impact_channel_group_search import compute_reference_change_metrics, pick_reference_image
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
        description="Prune the discovered low-impact channels, then finetune the remaining network to study recovery."
    )
    parser.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH_FINAL, help="Checkpoint file.")
    parser.add_argument(
        "--low-impact-root",
        type=str,
        default=None,
        help="Existing low-impact result root. Default: out_low_impact_group_search/<checkpoint_stem>.",
    )
    parser.add_argument("--stage", type=str, default=DEFAULT_STAGE_SPEC, help="Stage spec, for example 'd1' or 'e3+d2'.")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="cpu or cuda.")
    parser.add_argument("--batch-size", type=int, default=8, help="Evaluation batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="Evaluation DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--eval-image-dir", type=str, default=config.TEST_IMG_DIR, help="Evaluation image directory.")
    parser.add_argument("--eval-mask-dir", type=str, default=config.TEST_MASK_DIR, help="Evaluation mask directory.")
    parser.add_argument("--eval-split", type=str, default="all", choices=["all", "train", "val"], help="Optional split within the eval directory.")
    parser.add_argument("--split-seed", type=int, default=config.INITIALIZATION_SEED, help="Seed used for train/val split selection.")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train ratio used for split selection.")
    parser.add_argument("--reference-image", type=str, default=None, help="Optional reference image file name.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap on eval images.")
    parser.add_argument(
        "--prune-set",
        type=str,
        default="low_impact_group",
        choices=["low_impact_group", "complement"],
        help="Which channel set to prune based on the low-impact results.",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Recovery finetuning epochs after pruning.")
    parser.add_argument("--finetune-batch-size", type=int, default=8, help="Finetuning batch size.")
    parser.add_argument("--finetune-num-workers", type=int, default=0, help="Finetuning DataLoader workers.")
    parser.add_argument("--train-image-dir", type=str, default=config.TRAIN_IMG_DIR, help="Training image directory.")
    parser.add_argument("--train-mask-dir", type=str, default=config.TRAIN_MASK_DIR, help="Training mask directory.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on finetuning images.")
    parser.add_argument("--train-split-ratio", type=float, default=0.9, help="Train split ratio for recovery training.")
    parser.add_argument("--lr", type=float, default=config.LR, help="Recovery learning rate.")
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY, help="Recovery weight decay.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Segmentation threshold.")
    parser.add_argument("--output-dir", type=str, default="out_cut_then_recover", help="Top-level output directory.")
    return parser.parse_args()


def resolve_output_root(output_dir: str, checkpoint_path: Path, stage_spec: str, prune_set: str, epochs: int) -> Path:
    root = Path(output_dir) / checkpoint_path.stem / f"{stage_spec}_{prune_set}_ep{epochs}"
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def main() -> None:
    args = parse_args()
    if int(args.epochs) <= 0:
        raise ValueError("--epochs must be positive in cut_then_recover.py")

    set_seed(args.seed)

    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    low_impact_root = resolve_low_impact_root(args.low_impact_root, checkpoint_path)
    stage_names = parse_stage_spec(args.stage)
    output_root = resolve_output_root(args.output_dir, checkpoint_path, args.stage, args.prune_set, int(args.epochs))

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

    prune_map = build_prune_map(
        low_impact_root=low_impact_root,
        stage_names=stage_names,
        model=model,
        device=device,
        prune_set=args.prune_set,
    )
    stage_masks = stage_mask_map_from_prune_map(model=model, device=device, prune_map=prune_map)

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

    eval_image_dir = Path(args.eval_image_dir)
    eval_mask_dir = Path(args.eval_mask_dir)
    reference_name, reference_meta = pick_reference_image(eval_image_dir, eval_mask_dir, args.reference_image, eval_filenames)
    reference_image_path = eval_image_dir / reference_name
    reference_mask_path = eval_mask_dir / reference_name
    reference_image_array, reference_mask_array = load_image_and_mask(reference_image_path, reference_mask_path)

    baseline_prediction = predict_reference_with_prune_map(
        model=model,
        image_path=reference_image_path,
        device=device,
        threshold=args.threshold,
        prune_map=None,
    )
    zero_shot_prediction = predict_reference_with_prune_map(
        model=model,
        image_path=reference_image_path,
        device=device,
        threshold=args.threshold,
        prune_map=prune_map,
    )

    baseline_metrics, baseline_per_sample = evaluate_stage_intervention(
        model=model,
        loader=eval_loader,
        filenames=eval_filenames,
        device=device,
        threshold=args.threshold,
        zero_channels_by_stage=None,
    )
    zero_shot_metrics, zero_shot_per_sample = evaluate_stage_intervention(
        model=model,
        loader=eval_loader,
        filenames=eval_filenames,
        device=device,
        threshold=args.threshold,
        zero_channels_by_stage=prune_map,
    )
    zero_shot_delta_rows, zero_shot_sample_summary = summarize_pruned_deltas(
        baseline_per_sample=baseline_per_sample,
        pruned_per_sample=zero_shot_per_sample,
        prefix="zero_shot",
    )
    zero_shot_reference_change = compute_reference_change_metrics(
        baseline_probability=baseline_prediction["probability"],
        baseline_prediction=baseline_prediction["prediction"],
        ablated_probability=zero_shot_prediction["probability"],
        ablated_prediction=zero_shot_prediction["prediction"],
    )
    zero_shot_row = build_metric_row(
        label="zero_shot_pruned",
        baseline_metrics=baseline_metrics,
        ablated_metrics=zero_shot_metrics,
        sample_summary=zero_shot_sample_summary,
        reference_change=zero_shot_reference_change,
        prune_map=prune_map,
    )

    train_loader, val_loader = build_finetune_loaders(
        image_dir=args.train_image_dir,
        mask_dir=args.train_mask_dir,
        seed=args.seed,
        train_ratio=args.train_split_ratio,
        batch_size=args.finetune_batch_size,
        num_workers=args.finetune_num_workers,
        max_samples=args.max_train_samples,
    )
    recovery_dataset_summary = {
        "train_image_dir": str((Path.cwd() / args.train_image_dir).resolve() if not Path(args.train_image_dir).is_absolute() else Path(args.train_image_dir).resolve()),
        "train_mask_dir": str((Path.cwd() / args.train_mask_dir).resolve() if not Path(args.train_mask_dir).is_absolute() else Path(args.train_mask_dir).resolve()),
        "train_subset_count": int(len(train_loader.dataset)),
        "val_subset_count": int(len(val_loader.dataset)),
        "train_split_ratio": float(args.train_split_ratio),
        "max_train_samples": None if args.max_train_samples is None else int(args.max_train_samples),
    }

    loss_fn = get_loss_fn(num_classes=config.NUM_CLASSES, use_dice=True, dice_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_miou = -math.inf
    best_epoch = 0
    best_state_dict = None
    history_rows: List[Dict[str, object]] = []
    best_ckpt_path = output_root / "recover_best.pth"
    last_ckpt_path = output_root / "recover_last.pth"

    for epoch in range(1, int(args.epochs) + 1):
        train_stats = run_one_epoch_with_masks(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            num_classes=config.NUM_CLASSES,
            threshold=args.threshold,
            stage_masks=stage_masks,
        )
        val_stats = run_one_epoch_with_masks(
            model=model,
            loader=val_loader,
            optimizer=None,
            loss_fn=loss_fn,
            device=device,
            num_classes=config.NUM_CLASSES,
            threshold=args.threshold,
            stage_masks=stage_masks,
        )
        history_rows.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_stats["loss"]),
                "train_pixel_accuracy": float(train_stats["pixel_accuracy"]),
                "train_mean_iou": float(train_stats["mean_iou"]),
                "val_loss": float(val_stats["loss"]),
                "val_pixel_accuracy": float(val_stats["pixel_accuracy"]),
                "val_mean_iou": float(val_stats["mean_iou"]),
            }
        )
        print(
            f"[recover] epoch {epoch}/{args.epochs}: "
            f"train_mIoU={train_stats['mean_iou']:.4f}, val_mIoU={val_stats['mean_iou']:.4f}"
        )
        if float(val_stats["mean_iou"]) > best_val_miou:
            best_val_miou = float(val_stats["mean_iou"])
            best_epoch = int(epoch)
            best_state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": best_state_dict,
                    "prune_map": prune_map,
                    "epoch": int(epoch),
                    "best_val_miou": float(best_val_miou),
                },
                best_ckpt_path,
            )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "prune_map": prune_map,
            "epoch": int(args.epochs),
        },
        last_ckpt_path,
    )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict, strict=False)
    model.eval()

    recovered_prediction = predict_reference_with_prune_map(
        model=model,
        image_path=reference_image_path,
        device=device,
        threshold=args.threshold,
        prune_map=prune_map,
    )
    recovered_metrics, recovered_per_sample = evaluate_stage_intervention(
        model=model,
        loader=eval_loader,
        filenames=eval_filenames,
        device=device,
        threshold=args.threshold,
        zero_channels_by_stage=prune_map,
    )
    recovered_delta_rows, recovered_sample_summary = summarize_pruned_deltas(
        baseline_per_sample=baseline_per_sample,
        pruned_per_sample=recovered_per_sample,
        prefix="finetuned",
    )
    recovered_reference_change = compute_reference_change_metrics(
        baseline_probability=baseline_prediction["probability"],
        baseline_prediction=baseline_prediction["prediction"],
        ablated_probability=recovered_prediction["probability"],
        ablated_prediction=recovered_prediction["prediction"],
    )
    recovered_row = build_metric_row(
        label="finetuned_pruned",
        baseline_metrics=baseline_metrics,
        ablated_metrics=recovered_metrics,
        sample_summary=recovered_sample_summary,
        reference_change=recovered_reference_change,
        prune_map=prune_map,
    )

    metrics_rows = [zero_shot_row, recovered_row]
    per_sample_rows = combine_per_sample_tables(
        merge_per_sample_rows(zero_shot_delta_rows, prefix="zero_shot"),
        merge_per_sample_rows(recovered_delta_rows, prefix="finetuned"),
    )

    metrics_csv = output_root / "metrics.csv"
    per_sample_csv = output_root / "per_sample.csv"
    compare_png = output_root / "compare.png"
    history_csv = output_root / "recover_hist.csv"
    summary_json = output_root / "sum.json"

    save_csv(metrics_rows, metrics_csv)
    save_csv(per_sample_rows, per_sample_csv)
    save_csv(history_rows, history_csv)
    save_prune_compare_figure(
        image_array=reference_image_array,
        mask_array=reference_mask_array,
        baseline_prediction=baseline_prediction["prediction"],
        zero_shot_prediction=zero_shot_prediction["prediction"],
        zero_shot_row=zero_shot_row,
        save_path=compare_png,
        finetuned_prediction=recovered_prediction["prediction"],
        finetuned_row=recovered_row,
    )

    summary_payload = {
        "method_name": "cut_then_recover prune+finetune",
        "checkpoint": str(checkpoint_path),
        "prune_set": args.prune_set,
        "stage_spec": args.stage,
        "stage_names": stage_names,
        "epochs": int(args.epochs),
        "reference_image": reference_name,
        "reference_selection": reference_meta,
        "baseline_metrics": baseline_metrics,
        "prune_map": {stage_name: list(indices) for stage_name, indices in prune_map.items()},
        "zero_shot_pruned": zero_shot_row,
        "recovery_dataset": recovery_dataset_summary,
        "best_recovery_epoch": int(best_epoch),
        "best_val_mean_iou": None if best_epoch == 0 else float(best_val_miou),
        "finetuned_pruned": recovered_row,
        "key_outputs": {
            "metrics_csv": str(metrics_csv.resolve()),
            "per_sample_csv": str(per_sample_csv.resolve()),
            "compare_png": str(compare_png.resolve()),
            "history_csv": str(history_csv.resolve()),
            "best_checkpoint": str(best_ckpt_path.resolve()),
            "last_checkpoint": str(last_ckpt_path.resolve()),
        },
    }
    write_json(summary_json, summary_payload)
    write_method_bundle(
        output_dir=str(output_root),
        method_name="cut_then_recover prune+finetune",
        principle_lines=[
            "First prune the discovered low-impact channel group by keeping those channels permanently masked out.",
            "Then finetune the remaining network on the training set while the same channel mask stays active.",
            "Finally compare zero-shot pruning and recovered pruning on the test set to measure how much performance can be restored.",
        ],
        summary_json=summary_json,
        extra_outputs={
            "wrapper_script": str(Path(__file__).resolve()),
            "low_impact_root": str(low_impact_root),
            "recovery_dataset": recovery_dataset_summary,
        },
    )
    print(
        f"[done] results saved to {output_root} | "
        f"zero_shot_delta_mean_iou={float(zero_shot_row['delta_mean_iou']):.4f} | "
        f"recovered_delta_mean_iou={float(recovered_row['delta_mean_iou']):.4f}"
    )


if __name__ == "__main__":
    main()
