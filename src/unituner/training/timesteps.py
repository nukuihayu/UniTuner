"""Build model-specific training noise grids independently of inference schedules."""

import math

import torch
from torch import Tensor

from unituner.models.catalog import IMAGE_FAMILIES, image_family_spec


def training_sigma_grid(family: str, sampling: str, *, device: torch.device) -> Tensor | None:
    """Return 1000 descending FP32 sigmas; None selects continuous uniform sampling."""
    from unituner.training.audit import current_audit

    if family in ("flux", "flux2"):
        raise ValueError("FLUX.1 and FLUX.2 training require per-batch Musubi sampling")
    if sampling == "uniform":
        if audit := current_audit():
            audit.record_noise_grid(family, sampling, None)
        return None
    if family == "ideogram4-6":
        raise ValueError("Ideogram 4.6 shifted sampling requires per-batch latent resolution")
    if family in IMAGE_FAMILIES:
        family = image_family_spec(family).backbone
    defaults = {
        "flux3": 6.93,
        "wan": 5.0,
        "z-image": 3.0,
        "qwen-image": math.exp(0.8),
        "qwen-image-2-1": math.exp(0.8),
        "moss-image": 1.0,
        "krea2": math.exp(0.8),
    }
    if sampling != "shifted":
        raise ValueError("Training timestep sampling must be shifted or uniform")
    factor = defaults[family]
    if family == "moss-image":
        values = torch.linspace(1.0, factor / (1000 + factor - 1), 1000, dtype=torch.float32, device="cpu")
    else:
        values = torch.linspace(1.0, 0.0, 1001, dtype=torch.float32, device="cpu")[:-1]
    if family in ("qwen-image", "qwen-image-2-1", "krea2"):
        values = factor / (factor + (1 / values - 1))
    else:
        values = factor * values / (1 + (factor - 1) * values)
    if family in ("qwen-image", "qwen-image-2-1"):
        remainder = 1 - values
        values = 1 - remainder / (remainder[-1] / 0.98)
    values = values.to(device)
    if audit := current_audit():
        audit.record_noise_grid(family, sampling, values)
    return values


def sample_musubi_flux_sigmas(latents: Tensor, family: str) -> Tensor:
    """Sample Musubi's dynamic FLUX shift in the target image token space."""
    height, width = latents.shape[-2:]
    if family == "flux":
        height, width = height // 2, width // 2
    elif family != "flux2":
        raise ValueError("Musubi shift requires FLUX.1 or FLUX.2")
    slope = (1.15 - 0.5) / (4096 - 256)
    mu = slope * (height * width) + (0.5 - slope * 256)
    shift = math.exp(mu)
    t = torch.randn(latents.shape[0], dtype=torch.float32, device=latents.device).sigmoid()
    return (t * shift) / (1 + (shift - 1) * t)


def sample_sigmas(batch_size: int, *, device: torch.device, grid: Tensor | None) -> Tensor:
    if grid is None:
        return torch.rand(batch_size, device=device)
    return grid[torch.randint(len(grid), (batch_size,), device=device)]
