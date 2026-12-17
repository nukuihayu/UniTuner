"""Interleave 13 pre-final-norm Qwen3-VL decoder activations in channel-major order."""

from pathlib import Path

import torch
from torch import nn

from unituner.config.text import TextEncodingConfig
from unituner.models.components.conditioning import Caption
from unituner.models.ideogram46.transformer import QWEN_LAYERS


class Ideogram46TextEncoder:
    max_length = 2048

    def __init__(self, model: nn.Module, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def encode_prompt(self, prompt: str, *, has_reference: bool = False) -> Caption:
        chat = f"<|im_start|>user\n{prompt}<|im_end|>\n"
        if not has_reference:
            chat += "<|im_start|>assistant\n"
        ids = self.tokenizer(chat, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if not 0 < ids.shape[1] <= self.max_length:
            raise ValueError("Ideogram 4.6 requires 1 to 2048 chat tokens")
        device = next(self.model.parameters()).device
        # hidden_states[-1] includes the final RMSNorm. Capture decoder outputs directly.
        captured = []

        def capture(module, inputs, output):
            captured.append(output[0] if isinstance(output, tuple) else output)

        hooks = []
        try:
            for index in QWEN_LAYERS:
                hooks.append(self.model.layers[index].register_forward_hook(capture))
            self.model(input_ids=ids.to(device), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        return Caption(torch.stack(captured, dim=-1).flatten(2).float().cpu())


def load_ideogram46_text(
    directory: Path, *, device: torch.device, text_config: TextEncodingConfig
) -> Ideogram46TextEncoder:
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

    from unituner.models.components.qwen3_vl import load_language_tower
    from unituner.models.components.text_artifacts import text_config_path
    from unituner.models.components.text_loading import text_dtype
    from unituner.models.text_assets import tokenizer_directory

    source = AutoConfig.from_pretrained(
        str(text_config_path(directory, "ideogram4-6")), local_files_only=True, trust_remote_code=False
    )
    config = getattr(source, "text_config", source)
    if not isinstance(config, Qwen3VLTextConfig) or config.num_hidden_layers != 36:
        raise ValueError("Ideogram 4.6 requires 36 Qwen3-VL decoder layers")
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_directory(text_config, "ideogram4-6", directory)), local_files_only=True, trust_remote_code=False
    )
    model = load_language_tower(directory, config, text_config, device, text_dtype(text_config, torch.bfloat16))
    return Ideogram46TextEncoder(model, tokenizer)
