"""Combine restoration terms without owning feature extractors or optimizer phases."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from unituner.config.restoration import RestorationLossWeights
from unituner.training.losses.adversarial import gan_loss
from unituner.training.losses.histogram import histogram_loss
from unituner.training.losses.ms_ssim import ms_ssim_loss
from unituner.training.losses.phase import phase_loss


@dataclass(frozen=True, slots=True)
class RestorationLoss:
    """Carry the differentiable total and independently detached FP32 term metrics."""

    total: Tensor
    metrics: dict[str, Tensor]


def _log_fft_loss(generated: Tensor, target: Tensor) -> Tensor:
    """Match log magnitudes with extra weight on higher spatial frequencies."""
    height, width = generated.shape[-2:]
    fy = torch.fft.fftfreq(height, device=generated.device, dtype=torch.float32)[:, None]
    fx = torch.fft.rfftfreq(width, device=generated.device, dtype=torch.float32)[None, :]
    radial_weight = 1.0 + 3.2 * (fy.square() + fx.square()).sqrt()
    generated_spectrum = torch.fft.rfft2(generated, norm="ortho").abs().log1p()
    target_spectrum = torch.fft.rfft2(target, norm="ortho").abs().log1p()
    return ((generated_spectrum - target_spectrum).abs() * radial_weight).mean()


def generator_loss(
    generated: Tensor,
    target: Tensor,
    low_latent: Tensor,
    noisy_high: Tensor | None,
    weights: RestorationLossWeights,
    *,
    perceptual: Tensor | None = None,
    discriminator_logits: tuple[Tensor, ...] | None = None,
    histogram_bins: int = 32,
    phase_period: int = 16,
    phase_cycles: int = 8,
    phase_epsilon: float = 1e-3,
) -> RestorationLoss:
    """Sum FP32 restoration terms and optional color/periodic residual constraints.

    RGB generated/target tensors share nonempty BCHW layout/device in [-1,1].
    Target and the HQ normalized latent are detached internally. Optional Dv3D
    is an already computed scalar loss, retaining its image gradients;
    the method owns frozen feature models. GAN logits must come from a forward
    with discriminator parameters frozen, preserving image gradients and mutable
    spectral-normalization buffers. Missing enabled terms fail explicitly.
    """
    if (
        generated.ndim != 4
        or generated.shape[1] != 3
        or generated.shape != target.shape
        or not generated.numel()
        or generated.device != target.device
        or not generated.is_floating_point()
        or not target.is_floating_point()
    ):
        raise ValueError("Restoration requires matching nonempty floating RGB BCHW images/device")
    if weights.dv3d and (perceptual is None or perceptual.ndim != 0 or perceptual.device != generated.device):
        raise ValueError("Dv3D requires its scalar feature loss on the image device")
    if weights.gan and discriminator_logits is None:
        raise ValueError("GAN requires generator-phase discriminator logits")
    if weights.lrr and (
        noisy_high is None or low_latent.shape != noisy_high.shape or low_latent.device != noisy_high.device
    ):
        raise ValueError("LRR requires matching LQ and frozen HQ target latents")
    with torch.autocast(generated.device.type, enabled=False):
        zero = generated.new_zeros((), dtype=torch.float32)
        terms = {
            "l1": F.l1_loss(generated.float(), target.detach().float()) if weights.l1 else zero,
            "lrr": F.mse_loss(low_latent.float(), noisy_high.detach().float())
            if weights.lrr and noisy_high is not None
            else zero,
            "dv3d": perceptual.float() if weights.dv3d and perceptual is not None else zero,
            "gan": gan_loss(discriminator_logits, True) if weights.gan and discriminator_logits is not None else zero,
            "histogram": histogram_loss(generated, target, histogram_bins) if weights.histogram else zero,
        }
        coefficients = {
            "l1": weights.l1,
            "lrr": weights.lrr,
            "dv3d": weights.dv3d,
            "gan": weights.gan,
            "histogram": weights.histogram,
        }
        total = sum((coefficients[name] * value for name, value in terms.items()), start=zero)
        # Keep the primary loss graph/order intact before adding this auxiliary term.
        phase = zero
        if weights.phase:
            phase = phase_loss(generated, target, period=phase_period, cycles=phase_cycles, epsilon=phase_epsilon)
            total = total + weights.phase * phase
        terms["phase"] = phase
        ms_ssim = ms_ssim_loss(generated, target) if weights.ms_ssim else zero
        if weights.ms_ssim:
            total = total + weights.ms_ssim * ms_ssim
        terms["ms_ssim"] = ms_ssim
        if weights.charbonnier or weights.mse or weights.log_fft:
            rgb = generated.float()
            expected = target.detach().float()
            if weights.charbonnier or weights.mse:
                squared_error = (rgb - expected).square()
                if weights.charbonnier:
                    terms["charbonnier"] = (squared_error + 1e-6).sqrt().mean()
                    total = total + weights.charbonnier * terms["charbonnier"]
                if weights.mse:
                    terms["mse"] = squared_error.mean()
                    total = total + weights.mse * terms["mse"]
            if weights.log_fft:
                terms["log_fft"] = _log_fft_loss(rgb, expected)
                total = total + weights.log_fft * terms["log_fft"]
    return RestorationLoss(total, {name: value.detach() for name, value in terms.items()})
