"""Train Ideogram 4.6 with resolution-dependent logit-normal flow matching."""

import math

import torch
from torch import Tensor, nn

from unituner.execution.regions import ModelRegion, ModelRegions
from unituner.models.ideogram46.transformer import Ideogram46Transformer, adapter_projections
from unituner.training.contracts import ImageFlowPrediction, ImageFlowRequest, StepResult
from unituner.training.losses.wavelet import WaveletLoss, image_flow_loss


def sample_ideogram_sigmas(latents: Tensor) -> Tensor:
    """Map a uniform variate to the noise fraction for a stride-16 target grid."""
    h, w = latents.shape[-2:]
    mean = 0.5 * math.log(h * w / 1024)
    u = torch.rand(latents.shape[0], device=latents.device, dtype=torch.float32)
    if u.device.type == "mps":
        u = u.cpu()
    t = 1 - torch.sigmoid(mean + 1.5 * torch.special.ndtri(u.double()))
    t = t.clamp(1 / (1 + math.exp(9)), 1 / (1 + math.exp(-7.5)))
    return 1 - t.to(device=latents.device, dtype=torch.float32)


class Ideogram46Binding:
    def __init__(self, model: Ideogram46Transformer, *, wavelet: WaveletLoss | None = None):
        self.model = model
        self.wavelet = wavelet
        self.regions = ModelRegions(tuple(ModelRegion(layer, i, "visual") for i, layer in enumerate(model.layers)))

    def adapter_targets(self) -> dict[str, nn.Linear]:
        return adapter_projections(self.model)

    def predict(self, request: ImageFlowRequest) -> ImageFlowPrediction:
        clean, noise, sigma = request.latents, request.noise, request.sigma
        if (
            clean.ndim != 4
            or clean.shape != noise.shape
            or clean.device != noise.device
            or clean.dtype != noise.dtype
            or not clean.is_floating_point()
        ):
            raise ValueError("Expected matching floating BCHW latents and noise")
        if (
            sigma.shape != (clean.shape[0],)
            or sigma.device != clean.device
            or not sigma.is_floating_point()
            or not torch.all((sigma >= 0) & (sigma <= 1))
        ):
            raise ValueError("Expected finite B sigmas in [0,1]")
        fraction = sigma.to(clean.dtype)[:, None, None, None]
        noisy = (1 - fraction) * clean + fraction * noise
        time = 1 - sigma
        raw = self.model(noisy, time, request.captions, request.caption_mask, request.references)
        return ImageFlowPrediction(-raw, noise - clean, time)

    def step(self, request: ImageFlowRequest) -> StepResult:
        result = self.predict(request)
        loss = image_flow_loss(result.prediction, result.target, request.sigma, self.wavelet)
        return StepResult(loss, request.latents.shape[0])
