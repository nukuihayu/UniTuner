"""Publish LoRA in official Diffusers/PEFT names with exact effective scaling."""

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from unituner.artifacts.formats.peft import peft_lora_scale
from unituner.artifacts.formats.transformer import official_projection_sources
from unituner.models.catalog import ModelFamily


def _projection_rows(count: int, rows: int, width: int) -> tuple[int, ...]:
    """Use output geometry for QKV, including H3 inner widths distinct from hidden size."""
    if count == 1:
        return (rows,)
    if count == 3 and rows % 3 == 0:
        return (rows // 3,) * 3
    if count == 4 and rows > 3 * width:
        return (width, width, width, rows - 3 * width)
    raise ValueError("Unsupported official LoRA projection boundaries")


def diffusers_lora_state(state: Mapping[str, Tensor], target_names: Sequence[str], *, family: str) -> dict[str, Tensor]:
    """Split fused native output factors and bake alpha/r into PEFT's B factor.

    The portable Diffusers loader initializes vanilla LoRA with alpha=rank.
    Baking the original scaling preserves delta without depending on consumer
    interpretation of Kohya alpha tensors or descriptive safetensors metadata.
    No dense update, model copy or SVD is needed; source factors stay untouched.
    """
    expected = {f"{i}.{part}" for i in range(len(target_names)) for part in ("down", "up", "alpha")}
    ModelFamily(family)
    if state.keys() != expected:
        raise ValueError("Diffusers export requires complete vanilla LoRA factors")
    result = {}
    for index, name in enumerate(target_names):
        down, up, alpha = (state[f"{index}.{part}"] for part in ("down", "up", "alpha"))
        paths = official_projection_sources(family, name + ".weight")
        rows = up.shape[0]
        sizes = _projection_rows(len(paths), rows, down.shape[1])
        compute_dtype = torch.float64 if up.dtype == torch.float64 else torch.float32
        scaled_up = up.to(compute_dtype) * (alpha.to(compute_dtype) / down.shape[0])
        if family == "minimax-h3" and name.endswith(".mlp.fc1"):
            if rows % 2:
                raise ValueError("MiniMaxH3 SwiGLU output width must be even")
            gate, value = scaled_up.chunk(2, dim=0)
            scaled_up = torch.cat((value, gate), dim=0)
        for path, piece in zip(paths, scaled_up.split(sizes), strict=True):
            prefix = "transformer." + path.removesuffix(".weight")
            a_key, b_key = prefix + ".lora_A.weight", prefix + ".lora_B.weight"
            if a_key in result or b_key in result:
                raise ValueError(f"Duplicate official LoRA projection: {path}")
            result[a_key], result[b_key] = down, piece
    return result


def native_lora_state(
    state: Mapping[str, Tensor],
    targets: Mapping[str, torch.nn.Linear],
    *,
    family: str,
    rank: int,
    metadata: Mapping[str, str],
) -> dict[str, Tensor]:
    """Invert UniTuner PEFT exports, preserving baked scaling and shared fused inputs."""
    remaining = dict(state)
    result = {}
    for name, projection in targets.items():
        sources = official_projection_sources(family, name + ".weight")
        stems = ["transformer." + source.removesuffix(".weight") for source in sources]
        keys = [(stem + ".lora_A.weight", stem + ".lora_B.weight") for stem in stems]
        if not any(key in remaining for pair in keys for key in pair):
            continue
        if not all(key in remaining for pair in keys for key in pair):
            raise ValueError(f"Incomplete Diffusers LoRA factors for {name}")
        width = projection.in_features
        rows = projection.out_features
        sizes = _projection_rows(len(keys), rows, width)
        down = remaining[keys[0][0]]
        pieces = []
        for (a, b), size in zip(keys, sizes, strict=True):
            factor, up = remaining.pop(a), remaining.pop(b)
            if (
                factor.shape != (rank, width)
                or up.shape != (size, rank)
                or not factor.is_floating_point()
                or not up.is_floating_point()
            ):
                raise ValueError(f"Invalid Diffusers LoRA shape or dtype for {name}")
            if factor is not down and not torch.equal(factor, down):
                raise ValueError(
                    f"Independent Diffusers input factors cannot be joined at the configured rank for {name}"
                )
            scale = peft_lora_scale(metadata, a.removesuffix(".lora_A.weight"), rank)
            if scale != 1:
                up = up.to(torch.float64 if up.dtype == torch.float64 else torch.float32) * scale
            pieces.append(up)
        up = torch.cat(pieces) if len(pieces) > 1 else pieces[0]
        if family == "minimax-h3" and name.endswith(".mlp.fc1"):
            if rows % 2:
                raise ValueError("Invalid MiniMaxH3 SwiGLU output width")
            value, gate = up.chunk(2)
            up = torch.cat((gate, value))
        result[name + ".lora_down.weight"] = down
        result[name + ".lora_up.weight"] = up
        result[name + ".alpha"] = torch.tensor(float(rank), dtype=torch.float32, device="cpu")
    if remaining:
        raise ValueError(f"Unrecognized Diffusers LoRA tensors: {sorted(remaining)}")
    return result
