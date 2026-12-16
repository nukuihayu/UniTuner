"""Load a local Qwen3-VL language tower without the multimodal vision weights."""

from pathlib import Path

import torch
from torch import Tensor
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel, Qwen3VLTextRotaryEmbedding

from unituner.artifacts.tensors import iter_tensors
from unituner.config.text import TextEncodingConfig
from unituner.models.components.text_loading import (
    language_weight_prefix,
    load_text_state,
    prepare_text_model,
    text_weight_path,
)


def load_language_tower(
    directory: Path,
    config: Qwen3VLTextConfig,
    text_config: TextEncodingConfig,
    device: torch.device,
    dtype: torch.dtype,
    *,
    label: str = "Qwen3-VL",
) -> Qwen3VLTextModel:
    config._attn_implementation = "sdpa"
    path = text_weight_path(directory)
    with torch.device("meta"):
        model = Qwen3VLTextModel(config)
    prefix = language_weight_prefix(path, ("model.language_model.", "language_model.", "model.", ""))
    tensors: dict[str, Tensor] = {}
    for original, tensor in iter_tensors(path):
        if original.startswith(("model.visual.", "visual.", "lm_head.")):
            continue
        if not original.startswith(prefix):
            raise ValueError(f"Unexpected {label} text weight namespace: {original}")
        key = original[len(prefix) :]
        if key in tensors:
            raise ValueError(f"Duplicate {label} text tensor: {original}")
        tensors[key] = tensor
    load_text_state(model, tensors, dtype=dtype, label=f"{label} text tensor")
    with torch.device("cpu"):
        model.rotary_emb = Qwen3VLTextRotaryEmbedding(config)
    prepare_text_model(model, text_config, family="qwen3-vl", device=device)
    return model
