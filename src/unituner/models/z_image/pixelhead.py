"""Reconstruct RGB from one Z-Image restoration pass and aligned LQ pixels."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class NAFBlock(nn.Module):
    """Gated spatial and channel mixing with residual branches."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Conv2d(width, 2 * width, 1)
        self.spatial = nn.Conv2d(2 * width, 2 * width, 3, padding=1, groups=2 * width)
        self.attention = nn.Conv2d(width, width, 1)
        self.project = nn.Conv2d(width, width, 1)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn_expand = nn.Conv2d(width, 2 * width, 1)
        self.ffn_project = nn.Conv2d(width, width, 1)
        self.beta = nn.Parameter(torch.zeros(width, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(width, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        left, right = self.spatial(self.expand(self.norm(x.movedim(1, -1)).movedim(-1, 1))).chunk(2, dim=1)
        mixed = left * right
        x = x + self.beta * self.project(mixed * self.attention(mixed.mean(dim=(2, 3), keepdim=True)))
        left, right = self.ffn_expand(self.ffn_norm(x.movedim(1, -1)).movedim(-1, 1)).chunk(2, dim=1)
        return x + self.gamma * self.ffn_project(left * right)


def _up(source: int, target: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(source, 4 * target, 3, padding=1), nn.PixelShuffle(2))


class SRCnet(nn.Module):
    """Predict RGB subpixel residuals from two scales of reconstruction features."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(32 + 12, 32, 3, padding=1)
        self.encoder_half = NAFBlock(32)
        self.down_quarter = nn.Conv2d(32, 64, 2, stride=2)
        self.fuse_quarter = nn.Conv2d(3 * 64, 64, 1)
        self.encoder_quarter = nn.Sequential(NAFBlock(64), NAFBlock(64))
        self.down_eighth = nn.Conv2d(64, 128, 2, stride=2)
        self.middle = nn.Sequential(NAFBlock(128), NAFBlock(128))
        self.up_quarter = _up(128, 64)
        self.decoder_quarter = nn.Sequential(NAFBlock(64), NAFBlock(64))
        self.up_half = _up(64, 32)
        self.decoder_half = NAFBlock(32)
        self.output = nn.Conv2d(32, 12, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, base: Tensor, half: Tensor, quarter: Tensor, lq: Tensor) -> Tensor:
        half_skip = self.encoder_half(self.stem(torch.cat((base, half), dim=1)))
        fused = self.fuse_quarter(torch.cat((self.down_quarter(half_skip), quarter, lq), dim=1))
        quarter_skip = self.encoder_quarter(fused)
        x = self.middle(self.down_eighth(quarter_skip))
        x = self.decoder_quarter(self.up_quarter(x) + quarter_skip)
        return self.output(self.decoder_half(self.up_half(x) + half_skip))


class VaeSRCnet(nn.Module):
    """Refine decoded RGB using the same SRCnet topology and aligned LQ pixels."""

    def __init__(self) -> None:
        super().__init__()
        self.half_projection = nn.Conv2d(12, 32, 3, padding=1)
        self.quarter_projection = nn.Conv2d(48, 64, 3, padding=1)
        self.lq_projection = nn.Conv2d(48, 64, 3, padding=1)
        self.refiner = SRCnet()

    def forward(self, decoded: Tensor, low: Tensor) -> Tensor:
        if decoded.shape != low.shape or any(size % 8 for size in decoded.shape[-2:]):
            raise ValueError("VAE SRCnet requires aligned decoded/LQ tensors with dimensions divisible by 8")
        dtype = self.half_projection.weight.dtype
        base = F.pixel_unshuffle(decoded.to(dtype), 2)
        half = self.half_projection(base)
        quarter = self.quarter_projection(F.pixel_unshuffle(base, 2))
        lq = self.lq_projection(F.pixel_unshuffle(low.to(dtype), 4))
        residual = self.refiner(base, half, quarter, lq)
        return decoded + F.pixel_shuffle(residual, 2).to(decoded.dtype)


class RestorationPixelHead(nn.Module):
    """Read pre-head tokens and restore a same-size RGB image without a VAE decoder."""

    def __init__(self, feature_width: int, latent_channels: int) -> None:
        super().__init__()
        self.token_projection = nn.Conv2d(feature_width, 192, 1)
        self.up_eighth = _up(192, 128)
        self.latent_projection = nn.Conv2d(latent_channels, 128, 3, padding=1)
        self.fuse_eighth = nn.Conv2d(256, 128, 1)
        self.eighth = nn.Sequential(*(NAFBlock(128) for _ in range(4)))
        self.lq = nn.Conv2d(48, 64, 3, padding=1)
        self.up_quarter = _up(128, 64)
        self.lq_gate = nn.Conv2d(128, 64, 1)
        self.quarter = nn.Sequential(NAFBlock(64), NAFBlock(64))
        self.up_half = _up(64, 32)
        self.half_refine = NAFBlock(32)
        self.output = nn.Conv2d(32, 12, 3, padding=1)

    def forward(self, pixels: Tensor, features: Tensor, latents: Tensor) -> Tensor:
        """Return RGB in the restoration loss convention, with the LQ input size."""
        height, width = pixels.shape[-2:]
        if (height, width) != (features.shape[-2] * 16, features.shape[-1] * 16) or (height, width) != (
            latents.shape[-2] * 8,
            latents.shape[-1] * 8,
        ):
            raise ValueError("PixelHead requires factor-8 latents and 2x2 latent patches aligned to the input")
        dtype = self.token_projection.weight.dtype
        lq = self.lq(F.pixel_unshuffle(pixels.to(dtype), 4))
        tokens = self.up_eighth(self.token_projection(features.to(dtype)))
        latent_features = self.latent_projection(latents.to(dtype))
        eighth = self.eighth(self.fuse_eighth(torch.cat((tokens, latent_features), dim=1)))
        quarter = self.up_quarter(eighth)
        gate = self.lq_gate(torch.cat((quarter, lq), dim=1)).sigmoid()
        quarter = self.quarter(quarter + gate * lq)
        half = self.half_refine(self.up_half(quarter))
        return F.pixel_shuffle(self.output(half), 2)
