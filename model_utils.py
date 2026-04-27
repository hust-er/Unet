import importlib
import importlib.util
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch


ENCODER_STAGE_NAMES = ["e1", "e2", "e3", "e4", "e5"]
DECODER_STAGE_NAMES = ["d1", "d2", "d3", "d4"]
ALL_STAGE_NAMES = ENCODER_STAGE_NAMES + DECODER_STAGE_NAMES


def import_module_from_arg(module_arg: str):
    module_path = Path(module_arg)
    if module_path.suffix == ".py" and module_path.exists():
        spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not import module from file: {module_arg}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(module_arg)


def instantiate_model(
    model_module_arg: str,
    model_class_name: str,
    in_channels: int,
    num_classes: int,
    extra_json: Optional[str],
    device: torch.device,
) -> torch.nn.Module:
    module = import_module_from_arg(model_module_arg)
    if not hasattr(module, model_class_name):
        available = [name for name in dir(module) if not name.startswith("_")]
        raise AttributeError(
            f"Model class '{model_class_name}' was not found in {model_module_arg}. Available names: {available}"
        )
    model_class = getattr(module, model_class_name)
    extra_kwargs = json.loads(extra_json) if extra_json else {}
    model = model_class(input_channels=in_channels, num_classes=num_classes, **extra_kwargs).to(device)
    return model


def strip_prefix_if_present(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if all(key.startswith(prefix) for key in state_dict.keys()):
        return {key[len(prefix) :]: value for key, value in state_dict.items()}
    return state_dict


def add_prefix(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    return {f"{prefix}{key}": value for key, value in state_dict.items()}


def _score_state_dict_variant(model_keys, variant_keys) -> Tuple[int, int]:
    matched = len(model_keys.intersection(variant_keys))
    extra = len(set(variant_keys) - model_keys)
    return matched, -extra


def normalize_checkpoint_state_for_model(
    state_dict: Dict[str, torch.Tensor],
    model: torch.nn.Module,
) -> Dict[str, torch.Tensor]:
    model_keys = set(model.state_dict().keys())
    state_no_module = strip_prefix_if_present(state_dict, "module.")

    variants = [
        state_no_module,
        strip_prefix_if_present(state_no_module, "model."),
        add_prefix(state_no_module, "model."),
    ]

    deduped_variants = []
    seen = set()
    for variant in variants:
        variant_key_tuple = tuple(sorted(variant.keys()))
        if variant_key_tuple in seen:
            continue
        seen.add(variant_key_tuple)
        deduped_variants.append(variant)

    best_variant = max(
        deduped_variants,
        key=lambda variant: _score_state_dict_variant(model_keys, set(variant.keys())),
    )
    return best_variant


def load_model_from_checkpoint(
    checkpoint_path: Path,
    model_module_arg: str,
    model_class_name: str,
    in_channels: int,
    num_classes: int,
    device: torch.device,
    extra_json: Optional[str] = None,
) -> torch.nn.Module:
    model = instantiate_model(
        model_module_arg=model_module_arg,
        model_class_name=model_class_name,
        in_channels=in_channels,
        num_classes=num_classes,
        extra_json=extra_json,
        device=device,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    normalized_state = normalize_checkpoint_state_for_model(state_dict, model)
    missing_keys, unexpected_keys = model.load_state_dict(normalized_state, strict=False)

    if missing_keys or unexpected_keys:
        print("Warning: checkpoint did not match the model exactly.")
        if missing_keys:
            print("Missing keys:")
            for key in missing_keys:
                print(f"  {key}")
        if unexpected_keys:
            print("Unexpected keys:")
            for key in unexpected_keys:
                print(f"  {key}")

    model.eval()
    return model


def run_model_forward(model: torch.nn.Module, image_tensor: torch.Tensor):
    if hasattr(model, "forward_features"):
        outputs = model.forward_features(image_tensor)
    else:
        outputs = model(image_tensor)

    if isinstance(outputs, (tuple, list)):
        logits = outputs[0]
        encoder_features = outputs[1] if len(outputs) > 1 else None
        decoder_features = outputs[2] if len(outputs) > 2 else None
    else:
        logits = outputs
        encoder_features = None
        decoder_features = None

    return logits, encoder_features, decoder_features


def extract_named_features(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
):
    with torch.no_grad():
        logits, encoder_features, decoder_features = run_model_forward(model, image_tensor)

    if encoder_features is None or decoder_features is None:
        raise RuntimeError(
            "This analysis expects the model output to provide encoder and decoder feature maps."
        )

    named_features = {}
    for stage_name, feature in zip(ENCODER_STAGE_NAMES, encoder_features):
        named_features[stage_name] = feature[0].detach()
    for stage_name, feature in zip(DECODER_STAGE_NAMES, decoder_features):
        named_features[stage_name] = feature[0].detach()
    return logits.detach(), named_features


def get_unet_backbone(model: torch.nn.Module) -> torch.nn.Module:
    backbone = getattr(model, "backbone", None)
    if backbone is not None:
        return backbone
    nested_model = getattr(model, "model", None)
    if nested_model is not None:
        return nested_model
    return model
