"""Load local floating or packed text weights before optional layerwise quantization."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn

from unituner.artifacts.formats.quantization import FORMATS, canonical_quantization
from unituner.artifacts.quantization import read_weight, tensor_json
from unituner.artifacts.quantized_loading import load_quantized_model
from unituner.artifacts.tensors import TensorReader, resolve_shards
from unituner.artifacts.validation import all_finite
from unituner.config.text import TextEncodingConfig
from unituner.models.components.weight_quantization import quantize_model
from unituner.precision import FLOAT_DTYPES


def replace_vision_rotary(vision: nn.Module, rotary: nn.Module) -> None:
    """Replace the registered vision RoPE under its installed Transformers name."""
    names = [name for name, child in vision.named_children() if isinstance(child, type(rotary))]
    if len(names) != 1:
        raise ValueError(f"Expected one {type(rotary).__name__} child, found {names}")
    vision.set_submodule(names[0], rotary)


def text_weight_keys(path: Path) -> tuple[str, ...]:
    """Inspect every standard shard header without materializing tensor payloads."""
    keys = []
    for shard in resolve_shards(path):
        with TensorReader(shard) as reader:
            keys.extend(reader.keys())
    return tuple(keys)


def language_weight_prefix(path: Path, prefixes: tuple[str, ...]) -> str:
    """Detect a known language namespace from all shard headers, never config guesses.

    Mixed language namespaces are ambiguous and rejected. Missing tensors still
    reach the loader's strict inventory validation, including quantized sidecars.
    """
    return _language_prefix(text_weight_keys(path), prefixes)


def _language_prefix(keys: Iterable[str], prefixes: tuple[str, ...]) -> str:
    found = {
        prefix
        for key in keys
        for prefix in prefixes
        if key.startswith(tuple(prefix + part for part in ("layers.", "embed_tokens.", "norm.")))
    }
    if len(found) > 1:
        raise ValueError(f"Ambiguous text language namespaces: {sorted(found)}")
    return next(iter(found), prefixes[0])


def qwen_vl_source_format(path: Path) -> Literal["native", "transformers", "qwen"]:
    """Identify native base, HF conditional, or legacy/Comfy mixed Qwen-VL keys."""
    prefix = language_weight_prefix(path, ("language_model.", "model.language_model.", "model."))
    if prefix == "language_model.":
        return "native"
    return "transformers" if prefix == "model.language_model." else "qwen"


def qwen_vl_base_key(key: str) -> str:
    """Map explicit Qwen/Comfy language and vision namespaces to base-model keys.

    Comfy files combine model.layers/embed_tokens/norm with model.visual;
    older Qwen files use the same language prefix and unprefixed visual keys.
    Check vision first so it never becomes language_model.visual. Callers keep
    their own inventory, duplicate, shape and source-format validation.
    """
    if key.startswith("model.visual."):
        return key.removeprefix("model.")
    if key.startswith("model."):
        return "language_model." + key.removeprefix("model.")
    return key


def text_weight_path(directory: Path) -> Path:
    """Resolve a local model file or the first standard shard without Hub lookup."""
    if directory.is_file():
        return directory
    if not directory.is_dir():
        raise FileNotFoundError(f"Text encoder does not exist: {directory}")
    path = directory / "model.safetensors"
    if path.is_file():
        return path
    shards = sorted(directory.glob("model-00001-of-*.safetensors"))
    if len(shards) != 1:
        raise ValueError("Text weights require model.safetensors or one standard first shard")
    return shards[0]


def text_dtype(config: TextEncodingConfig, default: torch.dtype) -> torch.dtype:
    """Resolve floating computation separately from packed weight storage."""
    if config.precision is None:
        return default
    return FLOAT_DTYPES[config.precision]


def resolve_tied_text_weights(tensors: dict[str, Tensor], keys: tuple[str, ...], *, label: str) -> None:
    """Compare declared aliases in their decoded basis and restore dense sharing.

    Copying only INT8 codes loses scales/rotation; tying a packed Linear to a
    dense embedding corrupts its layout. Decode these shared tables before the
    ordinary strict loader, leaving unrelated projections packed.
    """
    decoded = {}
    owned = set()
    for key in keys:
        if key not in tensors:
            continue
        metadata = key.removesuffix("weight") + "comfy_quant"
        if metadata in tensors:
            from comfy_kitchen import use_backend

            config = tensor_json(tensors[metadata])
            name = config.get("format")
            spec = FORMATS.get(name) if isinstance(name, str) else None
            if spec is None or spec.calibrated:
                raise ValueError(f"{label}: tied weights require a calibration-free layout")
            prefix = key.removesuffix("weight")
            if any(prefix + sidecar in tensors for sidecar in ("input_scale", "pre_quant_scale")):
                raise ValueError(f"{label}: tied weights do not accept static input scaling")
            packed = read_weight(key, tensors.__getitem__, config, device=torch.device("cpu"))
            with use_backend("eager"):
                decoded[key] = packed.dequantize()
            owned.update((*packed.state_dict(key), metadata))
        else:
            decoded[key] = tensors[key]
    if not decoded:
        return
    reference = next(iter(decoded.values()))
    if any(value.dtype != reference.dtype or not torch.equal(value, reference) for value in decoded.values()):
        raise ValueError(f"{label}: tied embedding values conflict")
    for key in owned:
        del tensors[key]
    tensors.update(dict.fromkeys(keys, reference))


def load_text_state(
    model: nn.Module,
    tensors: Mapping[str, Tensor],
    *,
    dtype: torch.dtype,
    label: str,
    expected: Mapping[str, Tensor] | None = None,
    selected_prefix: str = "",
) -> None:
    """Validate full source inventory, including discarded branches, and assign on CPU.

    Namespace normalization and declared tied aliases belong to each encoder.
    Packed shapes are logical shapes, never byte widths. Only complete canonical
    calibration-free layouts are accepted; unknown sidecars fail strict loading.
    """
    topology = model.state_dict() if expected is None else expected
    try:
        sidecars: dict[str, str] = {}
        shapes: dict[str, torch.Size] = {}
        for key, value in tensors.items():
            if not key.endswith(".comfy_quant"):
                continue
            prefix = key.removesuffix("comfy_quant")
            config = tensor_json(value)
            format_name = config.get("format")
            spec = FORMATS.get(format_name) if isinstance(format_name, str) else None
            if spec is None or spec.calibrated:
                raise ValueError(f"{key}: requires a calibration-free weight layout")
            weight = read_weight(prefix + "weight", tensors.__getitem__, config, device=torch.device("cpu"))
            if not all_finite(weight._qdata):
                raise ValueError(f"{key}: nonfinite packed weight")
            shapes[prefix + "weight"] = weight.shape
            for name in (*weight.state_dict(prefix + "weight"), key):
                sidecars[name] = prefix + "weight"
        logical = (set(tensors) - sidecars.keys()) | shapes.keys()
        if logical != set(topology):
            raise ValueError(
                f"keys differ: missing={sorted(set(topology) - logical)}, extra={sorted(logical - set(topology))}"
            )
        for key in logical:
            if key in shapes:
                if shapes[key] != topology[key].shape:
                    raise ValueError(f"packed logical shape differs: {key}")
            else:
                value = tensors[key]
                if (
                    value.shape != topology[key].shape
                    or not value.is_floating_point()
                    or not all_finite(value)
                    or not all_finite(value, dtype=dtype)
                ):
                    raise ValueError(f"invalid tensor shape/type; values invalid: {key}")
        selected = {selected_prefix + key for key in model.state_dict()}
        state = {
            key.removeprefix(selected_prefix): value
            for key, value in tensors.items()
            if sidecars.get(key, key) in selected
        }
        if not load_quantized_model(model, state, device=torch.device("cpu"), dtype=dtype):
            model.load_state_dict(
                {key: value.to(device="cpu", dtype=dtype) for key, value in state.items()}, strict=True, assign=True
            )
        _adapt_text_modules(model)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{label} {error}") from error


def _adapt_text_modules(model: nn.Module) -> None:
    from unituner.models.components.quantized import QuantizedLinear
    from unituner.models.flux.text.layers import T5TextFeedForward

    for name, layer in tuple(model.named_modules()):
        if type(layer).__name__ in ("T5DenseActDense", "T5DenseGatedActDense") and isinstance(
            getattr(layer, "wo", None), QuantizedLinear
        ):
            model.set_submodule(name, T5TextFeedForward(layer))


def prepare_text_model(model: nn.Module, config: TextEncodingConfig, *, family: str, device: torch.device) -> None:
    """Preserve packed source layers, optionally quantize dense ones, then place the encoder."""
    from unituner.models.components.quantized import QuantizedLinear

    precision = canonical_quantization(config.quantization)
    for name, layer in model.named_modules():
        if not isinstance(layer, QuantizedLinear):
            continue
        if precision != "none":
            try:
                layer.validate_quantization(
                    precision,
                    rotation_size=config.quantization_rotation_size,
                    group_size=config.quantization_group_size,
                )
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
    model.eval().requires_grad_(False)
    if config.quantization != "none":
        quantize_model(
            model,
            precision,
            family=family,
            rotation_size=config.quantization_rotation_size,
            group_size=config.quantization_group_size,
            device=device,
        )
    _adapt_text_modules(model)
    nn.Module.to(model, device=device).eval().requires_grad_(False)


def validate_cache_text(model: nn.Module) -> None:
    """Require frozen floating computations while accepting layout-specific packed dtypes."""
    from unituner.models.components.quantized import QuantizedLinear

    if any(module.training for module in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Cache text encoders must be frozen and in eval mode")
    for module in model.modules():
        if isinstance(module, QuantizedLinear):
            if module.compute_dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise ValueError("Cache text requires floating computation")
            continue
        if any(p.dtype not in (torch.float32, torch.float16, torch.bfloat16) for p in module.parameters(recurse=False)):
            raise ValueError("Cache text has unsupported floating parameters")


def text_execution(model: nn.Module) -> dict:
    """Record effective computation and packed layouts in cache execution identity."""
    from unituner.models.components.quantized import QuantizedLinear

    execution = {
        "floating_dtypes": sorted(
            {
                str(p.dtype)
                for m in model.modules()
                if not isinstance(m, QuantizedLinear)
                for p in m.parameters(recurse=False)
            }
        ),
        "quantized": {
            name: {"layout": layer.config, "compute_dtype": str(layer.compute_dtype)}
            for name, layer in model.named_modules()
            if isinstance(layer, QuantizedLinear)
        },
    }

    return {} if execution["floating_dtypes"] == ["torch.float32"] and not execution["quantized"] else execution
