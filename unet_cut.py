from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn


STAGE_ORDER: Tuple[str, ...] = ("e1", "e2", "e3", "e4", "e5", "d1", "d2", "d3", "d4")
ORIGINAL_STAGE_CHANNELS: Dict[str, int] = {
    "e1": 32,
    "e2": 64,
    "e3": 128,
    "e4": 256,
    "e5": 512,
    "d1": 256,
    "d2": 128,
    "d3": 64,
    "d4": 32,
}
BLOCK_SPECS: Tuple[Tuple[str, Union[None, str, Tuple[str, str]], str], ...] = (
    ("conv0_0", None, "e1"),
    ("conv1_0", "e1", "e2"),
    ("conv2_0", "e2", "e3"),
    ("conv3_0", "e3", "e4"),
    ("conv4_0", "e4", "e5"),
    ("conv3_1", ("e4", "e5"), "d1"),
    ("conv2_2", ("e3", "d1"), "d2"),
    ("conv1_3", ("e2", "d2"), "d3"),
    ("conv0_4", ("e1", "d3"), "d4"),
)


def default_keep_map() -> Dict[str, List[int]]:
    return {
        stage: list(range(total_channels))
        for stage, total_channels in ORIGINAL_STAGE_CHANNELS.items()
    }


def _normalize_indices(indices: Iterable[int], total_channels: int, stage_name: str) -> List[int]:
    normalized = sorted({int(index) for index in indices})
    if not normalized:
        raise ValueError(f"Stage {stage_name} cannot keep zero channels.")
    if normalized[0] < 0 or normalized[-1] >= total_channels:
        raise ValueError(
            f"Stage {stage_name} keep indices must be within [0, {total_channels - 1}]."
        )
    return normalized


def normalize_keep_map(
    keep_map: Optional[Mapping[str, Iterable[int]]],
) -> Dict[str, List[int]]:
    normalized = default_keep_map()
    if keep_map is None:
        return normalized

    for stage, indices in keep_map.items():
        if stage not in ORIGINAL_STAGE_CHANNELS:
            raise KeyError(f"Unknown stage name: {stage}")
        normalized[stage] = _normalize_indices(
            indices,
            ORIGINAL_STAGE_CHANNELS[stage],
            stage,
        )
    return normalized


def make_keep_map_from_drop_map(
    drop_map: Optional[Mapping[str, Iterable[int]]],
) -> Dict[str, List[int]]:
    keep_map = default_keep_map()
    if drop_map is None:
        return keep_map

    for stage, dropped_indices in drop_map.items():
        if stage not in ORIGINAL_STAGE_CHANNELS:
            raise KeyError(f"Unknown stage name: {stage}")
        dropped = set(_normalize_indices(dropped_indices, ORIGINAL_STAGE_CHANNELS[stage], stage))
        kept = [
            channel_index
            for channel_index in range(ORIGINAL_STAGE_CHANNELS[stage])
            if channel_index not in dropped
        ]
        if not kept:
            raise ValueError(f"Stage {stage} would become empty after dropping channels.")
        keep_map[stage] = kept
    return keep_map


def summarize_keep_map(keep_map: Mapping[str, Sequence[int]]) -> Dict[str, Dict[str, int]]:
    summary: Dict[str, Dict[str, int]] = {}
    for stage in STAGE_ORDER:
        kept = len(keep_map[stage])
        total = ORIGINAL_STAGE_CHANNELS[stage]
        summary[stage] = {
            "kept": kept,
            "dropped": total - kept,
            "original": total,
        }
    return summary


def load_drop_map_from_low_impact_results(
    low_impact_root: Union[str, Path],
    stages: Optional[Iterable[str]] = None,
) -> Dict[str, List[int]]:
    root = Path(low_impact_root)
    selected_stages = list(stages) if stages is not None else list(STAGE_ORDER)
    drop_map: Dict[str, List[int]] = {}

    for stage in selected_stages:
        csv_path = root / stage / "selected_group_channels.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing selected_group_channels.csv for stage {stage}: {csv_path}")

        stage_indices: List[int] = []
        with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                stage_indices.append(int(row["channel_index_zero_based"]))

        drop_map[stage] = _normalize_indices(
            stage_indices,
            ORIGINAL_STAGE_CHANNELS[stage],
            stage,
        )
    return drop_map


class VGGBlock(nn.Module):
    def __init__(self, in_channels: int, middle_channels: int, out_channels: int) -> None:
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, middle_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(middle_channels)
        self.conv2 = nn.Conv2d(middle_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        return out


class UNetCut(nn.Module):
    """
    Structured-pruned UNet that physically removes channels from each stage.

    Stage naming follows the existing experiments:
    e1-e5: encoder stages from shallow to deep
    d1-d4: decoder stages from deep to shallow
    """

    def __init__(
        self,
        num_classes: int = 1,
        input_channels: int = 3,
        keep_map: Optional[Mapping[str, Iterable[int]]] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.keep_map = normalize_keep_map(keep_map)
        self.stage_channels = {
            stage: len(self.keep_map[stage])
            for stage in STAGE_ORDER
        }

        c = self.stage_channels
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

        self.conv0_0 = VGGBlock(input_channels, c["e1"], c["e1"])
        self.conv1_0 = VGGBlock(c["e1"], c["e2"], c["e2"])
        self.conv2_0 = VGGBlock(c["e2"], c["e3"], c["e3"])
        self.conv3_0 = VGGBlock(c["e3"], c["e4"], c["e4"])
        self.conv4_0 = VGGBlock(c["e4"], c["e5"], c["e5"])

        self.conv3_1 = VGGBlock(c["e4"] + c["e5"], c["d1"], c["d1"])
        self.conv2_2 = VGGBlock(c["e3"] + c["d1"], c["d2"], c["d2"])
        self.conv1_3 = VGGBlock(c["e2"] + c["d2"], c["d3"], c["d3"])
        self.conv0_4 = VGGBlock(c["e1"] + c["d3"], c["d4"], c["d4"])

        self.final = nn.Conv2d(c["d4"], num_classes, kernel_size=1)

    def forward(self, input_tensor: torch.Tensor):
        x0_0 = self.conv0_0(input_tensor)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x4_0 = self.conv4_0(self.pool(x3_0))

        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], dim=1))
        x2_2 = self.conv2_2(torch.cat([x2_0, self.up(x3_1)], dim=1))
        x1_3 = self.conv1_3(torch.cat([x1_0, self.up(x2_2)], dim=1))
        x0_4 = self.conv0_4(torch.cat([x0_0, self.up(x1_3)], dim=1))

        output = self.final(x0_4)
        return output, [x0_0, x1_0, x2_0, x3_0, x4_0], [x3_1, x2_2, x1_3, x0_4]


UNet = UNetCut


def _strip_arch_wrapper_prefix(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return {}
    if all(key.startswith("model.") for key in state_dict.keys()):
        return {key[len("model."):]: value for key, value in state_dict.items()}
    return dict(state_dict)


def extract_model_state_dict(checkpoint_or_state_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if "model_state_dict" in checkpoint_or_state_dict:
        model_state_dict = checkpoint_or_state_dict["model_state_dict"]
    else:
        model_state_dict = checkpoint_or_state_dict
    return _strip_arch_wrapper_prefix(model_state_dict)


def _slice_conv(
    state_dict: Mapping[str, torch.Tensor],
    prefix: str,
    out_indices: Optional[Sequence[int]],
    in_indices: Optional[Sequence[int]],
) -> Dict[str, torch.Tensor]:
    weight = state_dict[f"{prefix}.weight"]
    if out_indices is not None:
        weight = weight[list(out_indices), :, :, :]
    if in_indices is not None:
        weight = weight[:, list(in_indices), :, :]

    sliced = {f"{prefix}.weight": weight.clone()}
    bias_key = f"{prefix}.bias"
    if bias_key in state_dict:
        bias = state_dict[bias_key]
        if out_indices is not None:
            bias = bias[list(out_indices)]
        sliced[bias_key] = bias.clone()
    return sliced


def _slice_batch_norm(
    state_dict: Mapping[str, torch.Tensor],
    prefix: str,
    indices: Sequence[int],
) -> Dict[str, torch.Tensor]:
    sliced: Dict[str, torch.Tensor] = {}
    for suffix in ("weight", "bias", "running_mean", "running_var"):
        key = f"{prefix}.{suffix}"
        sliced[key] = state_dict[key][list(indices)].clone()
    num_batches_key = f"{prefix}.num_batches_tracked"
    if num_batches_key in state_dict:
        sliced[num_batches_key] = state_dict[num_batches_key].clone()
    return sliced


def _dense_input_indices(
    input_stage: Union[None, str, Tuple[str, str]],
    keep_map: Mapping[str, Sequence[int]],
) -> Optional[List[int]]:
    if input_stage is None:
        return None
    if isinstance(input_stage, str):
        return list(keep_map[input_stage])

    left_stage, right_stage = input_stage
    left_indices = list(keep_map[left_stage])
    right_offset = ORIGINAL_STAGE_CHANNELS[left_stage]
    right_indices = [right_offset + index for index in keep_map[right_stage]]
    return left_indices + right_indices


def slice_dense_unet_state_dict(
    dense_state_dict: Mapping[str, torch.Tensor],
    keep_map: Mapping[str, Sequence[int]],
) -> Dict[str, torch.Tensor]:
    keep_map = normalize_keep_map(keep_map)
    dense_state_dict = extract_model_state_dict(dense_state_dict)
    pruned_state_dict: Dict[str, torch.Tensor] = {}

    for block_name, input_stage, output_stage in BLOCK_SPECS:
        output_indices = list(keep_map[output_stage])
        input_indices = _dense_input_indices(input_stage, keep_map)

        pruned_state_dict.update(
            _slice_conv(
                dense_state_dict,
                f"{block_name}.conv1",
                out_indices=output_indices,
                in_indices=input_indices,
            )
        )
        pruned_state_dict.update(
            _slice_batch_norm(
                dense_state_dict,
                f"{block_name}.bn1",
                indices=output_indices,
            )
        )
        pruned_state_dict.update(
            _slice_conv(
                dense_state_dict,
                f"{block_name}.conv2",
                out_indices=output_indices,
                in_indices=output_indices,
            )
        )
        pruned_state_dict.update(
            _slice_batch_norm(
                dense_state_dict,
                f"{block_name}.bn2",
                indices=output_indices,
            )
        )

    pruned_state_dict.update(
        _slice_conv(
            dense_state_dict,
            "final",
            out_indices=None,
            in_indices=keep_map["d4"],
        )
    )
    return pruned_state_dict


def load_pruned_weights_from_dense_checkpoint(
    model: UNetCut,
    checkpoint_path: Union[str, Path],
    map_location: Union[str, torch.device] = "cpu",
    strict: bool = True,
) -> Mapping[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    pruned_state_dict = slice_dense_unet_state_dict(checkpoint, model.keep_map)
    model.load_state_dict(pruned_state_dict, strict=strict)
    return checkpoint


def build_model_from_low_impact_results(
    low_impact_root: Union[str, Path],
    checkpoint_path: Union[str, Path, None] = None,
    input_channels: int = 3,
    num_classes: int = 1,
    map_location: Union[str, torch.device] = "cpu",
    stages: Optional[Iterable[str]] = None,
) -> UNetCut:
    drop_map = load_drop_map_from_low_impact_results(low_impact_root, stages=stages)
    keep_map = make_keep_map_from_drop_map(drop_map)
    model = UNetCut(
        input_channels=input_channels,
        num_classes=num_classes,
        keep_map=keep_map,
    )
    if checkpoint_path is not None:
        load_pruned_weights_from_dense_checkpoint(model, checkpoint_path, map_location=map_location)
    return model
