"""Native CFG-free Ideogram 4.6 sampling and clean reference encoding."""

import math
from itertools import pairwise
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor

from unituner.config.sampling import SamplingConfig, validate_image_sampling
from unituner.models.components.conditioning import Caption
from unituner.models.ideogram46.transformer import Ideogram46Transformer
from unituner.models.ideogram46.vae import Ideogram46VAE
from unituner.precision import sampling_context


@torch.no_grad()
def build_references(vae: Ideogram46VAE, paths: tuple[str, ...]) -> tuple[Tensor, ...]:
    """Follow the release's independent 32px grids, RGB conversion and bicubic resize."""
    refs = []
    tokens = 0
    for path in paths:
        with Image.open(Path(path)) as source:
            w, h = source.size
            scale = min(1.0, 4096 / math.sqrt(w * h))
            width, height = (max(32, int(side * scale) // 32 * 32) for side in (w, h))
            tokens += width * height // 1024
            if tokens > 20480:
                raise ValueError("Too many Ideogram reference tokens")
            image = source.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
            pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(height, width, 3)
            pixels = pixels.permute(2, 0, 1)[None].to(next(vae.parameters()).device, dtype=torch.float32)
            refs.append(vae.encode(pixels / 127.5 - 1))
    return tuple(refs)


def schedule(width: int, height: int, steps: int = 12) -> Tensor:
    """Official V4_6_TURBO_12 schedule, in increasing model-time order."""
    u = torch.linspace(0, 1, steps + 1, dtype=torch.float32, device="cpu").double()
    mu = 1.25 + 0.25 * math.log(width * height / 512**2)
    t = 1 - torch.sigmoid(mu + 2.25 * torch.special.ndtri(u))
    return t.clamp(1 / (1 + math.exp(9)), 1 / (1 + math.exp(-7.5))).float().flip(0)


@torch.no_grad()
def generate_latents(
    model: Ideogram46Transformer, caption: Caption, sampling: SamplingConfig, references: tuple[Tensor, ...]
) -> Tensor:
    validate_image_sampling(sampling, family="ideogram4-6", variant="dev")
    if len(references) != len(sampling.reference_images) or caption.features.shape[0] != 1:
        raise ValueError("Ideogram sampling requires one caption and all specified references")
    device = model.embed_image_indicator.weight.device
    generator = torch.Generator(device=device).manual_seed(sampling.seed)
    h, w = sampling.height // 16, sampling.width // 16
    # Draw in token-major order for seed parity with the public pipeline.
    x = torch.randn(1, h, w, model.config.in_channels, generator=generator, device=device, dtype=torch.float32).permute(
        0, 3, 1, 2
    )
    text = caption.features.to(device)
    mask = None if caption.mask is None else caption.mask.to(device)
    refs = tuple(ref.to(device) for ref in references)
    times = schedule(sampling.width, sampling.height, sampling.steps or 12).to(device)
    with sampling_context(model, device):
        for t, s in pairwise(times):
            x = x + model(x, t.reshape(1), text, mask, refs) * (s - t)
    return x
