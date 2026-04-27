import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

import config1 as config
from archs_true import UNet as DenseUNet
from unet_cut import STAGE_ORDER, UNetCut


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def load_dense_model(checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    model = DenseUNet(
        input_channels=config.IN_CHANNELS,
        num_classes=config.NUM_CLASSES,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def load_cut_model(
    checkpoint_path: str,
    keep_map: Dict[str, Sequence[int]],
    device: torch.device,
) -> torch.nn.Module:
    model = UNetCut(
        input_channels=config.IN_CHANNELS,
        num_classes=config.NUM_CLASSES,
        keep_map=keep_map,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def load_keep_map_from_checkpoint(checkpoint_path: str) -> Dict[str, List[int]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    keep_map = checkpoint.get("keep_map")
    if keep_map is None:
        raise KeyError(
            f"Checkpoint does not contain keep_map: {checkpoint_path}. "
            "Please use a checkpoint produced by train_cut.py."
        )
    normalized = {}
    for stage_name in STAGE_ORDER:
        if stage_name not in keep_map:
            raise KeyError(f"Checkpoint keep_map is missing stage {stage_name}.")
        normalized[stage_name] = [int(index) for index in keep_map[stage_name]]
    return normalized


def compute_flops(model: torch.nn.Module, input_tensor: torch.Tensor) -> int:
    with torch.inference_mode():
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            with_flops=True,
        ) as profiler:
            _ = model(input_tensor)
    return int(sum(event.flops for event in profiler.key_averages()))


def measure_latency_ms(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> Dict[str, float]:
    model.eval()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        with torch.inference_mode():
            for _ in range(warmup):
                _ = model(input_tensor)
            torch.cuda.synchronize(device)

            timings: List[float] = []
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            for _ in range(iterations):
                start_event.record()
                _ = model(input_tensor)
                end_event.record()
                torch.cuda.synchronize(device)
                timings.append(float(start_event.elapsed_time(end_event)))
    else:
        with torch.inference_mode():
            for _ in range(warmup):
                _ = model(input_tensor)

            timings = []
            for _ in range(iterations):
                start_time = time.perf_counter()
                _ = model(input_tensor)
                end_time = time.perf_counter()
                timings.append((end_time - start_time) * 1000.0)

    return {
        "mean_ms": float(statistics.mean(timings)),
        "std_ms": float(statistics.pstdev(timings)),
        "median_ms": float(statistics.median(timings)),
        "min_ms": float(min(timings)),
        "max_ms": float(max(timings)),
        "iterations": int(iterations),
        "warmup": int(warmup),
    }


def evaluate_model_efficiency(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
    checkpoint_path: str,
    warmup: int,
    iterations: int,
) -> Dict[str, Any]:
    params = count_parameters(model)
    flops = compute_flops(model, input_tensor)
    latency = measure_latency_ms(
        model=model,
        input_tensor=input_tensor,
        device=device,
        warmup=warmup,
        iterations=iterations,
    )

    result = {
        "checkpoint_path": checkpoint_path,
        "checkpoint_size_bytes": int(os.path.getsize(checkpoint_path)),
        "params": int(params),
        "flops": int(flops),
        "gflops": float(flops / 1e9),
        "latency": latency,
    }
    return result


def build_input_tensor(
    batch_size: int,
    channels: int,
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    return torch.randn(batch_size, channels, height, width, device=device)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure Params, FLOPs, and latency for UNet models.")
    parser.add_argument(
        "--dense-checkpoint",
        default=str(Path("checkpoints_inclusion") / "u0_bs16_final.pth"),
        help="Dense baseline checkpoint path.",
    )
    parser.add_argument(
        "--cut-checkpoint",
        default=str(Path("checkpoints_inclusion") / "u0_bs16_cut_all_retrain_best.pth"),
        help="Structured-pruned checkpoint path from train_cut.py.",
    )
    parser.add_argument("--device", default=config.DEVICE, help="cuda or cpu")
    parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size for latency/FLOPs.")
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations before timing.")
    parser.add_argument("--iterations", type=int, default=200, help="Measured timing iterations.")
    parser.add_argument(
        "--output",
        default=str(Path("plots_inclusion") / "u0_bs16_vs_cut_all_retrain_efficiency.json"),
        help="Output JSON summary path.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device(args.device)
    input_tensor = build_input_tensor(
        batch_size=args.batch_size,
        channels=config.IN_CHANNELS,
        height=args.height,
        width=args.width,
        device=device,
    )

    dense_model = load_dense_model(args.dense_checkpoint, device=device)
    cut_keep_map = load_keep_map_from_checkpoint(args.cut_checkpoint)
    cut_model = load_cut_model(
        checkpoint_path=args.cut_checkpoint,
        keep_map=cut_keep_map,
        device=device,
    )

    dense_result = evaluate_model_efficiency(
        model=dense_model,
        input_tensor=input_tensor,
        device=device,
        checkpoint_path=args.dense_checkpoint,
        warmup=args.warmup,
        iterations=args.iterations,
    )
    cut_result = evaluate_model_efficiency(
        model=cut_model,
        input_tensor=input_tensor,
        device=device,
        checkpoint_path=args.cut_checkpoint,
        warmup=args.warmup,
        iterations=args.iterations,
    )

    summary = {
        "device": str(device),
        "torch_version": torch.__version__,
        "input_shape": [args.batch_size, config.IN_CHANNELS, args.height, args.width],
        "note": "FLOPs are reported by torch.profiler and mainly cover supported operators such as Conv2d.",
        "dense": dense_result,
        "structured_pruned": cut_result,
        "ratios": {
            "param_ratio_cut_over_dense": cut_result["params"] / dense_result["params"],
            "flops_ratio_cut_over_dense": cut_result["flops"] / dense_result["flops"],
            "latency_ratio_cut_over_dense": (
                cut_result["latency"]["mean_ms"] / dense_result["latency"]["mean_ms"]
            ),
        },
        "reductions": {
            "param_reduction_pct": 100.0 * (1.0 - cut_result["params"] / dense_result["params"]),
            "flops_reduction_pct": 100.0 * (1.0 - cut_result["flops"] / dense_result["flops"]),
            "latency_reduction_pct": 100.0
            * (1.0 - cut_result["latency"]["mean_ms"] / dense_result["latency"]["mean_ms"]),
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
