"""Refine Z-Image VAE reconstructions against aligned LQ pixels."""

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

    def forward(self, base: Tensor, half: Tensor, quarter: Tensor, lq: Tensor, guidance: Tensor) -> Tensor:
        half_skip = self.encoder_half(self.stem(torch.cat((base, half), dim=1)))
        fused = self.fuse_quarter(torch.cat((self.down_quarter(half_skip), quarter, lq), dim=1))
        quarter_skip = self.encoder_quarter(fused)
        x = self.middle(self.down_eighth(quarter_skip) + guidance)
        x = self.decoder_quarter(self.up_quarter(x) + quarter_skip)
        return self.output(self.decoder_half(self.up_half(x) + half_skip))


class VaeSRCnet(nn.Module):
    """Refine decoded RGB with aligned LQ pixels and DiT image features."""

    def __init__(self, *, feature_width: int) -> None:
        super().__init__()
        self.half_projection = nn.Conv2d(12, 32, 3, padding=1)
        self.quarter_projection = nn.Conv2d(48, 64, 3, padding=1)
        self.lq_projection = nn.Conv2d(48, 64, 3, padding=1)
        self.refiner = SRCnet()
        self.pre_head_norm = nn.LayerNorm(feature_width)
        self.pre_head_projection = nn.Sequential(
            nn.Conv2d(feature_width, 96, 1), nn.PixelShuffle(2), nn.Conv2d(24, 128, 1)
        )
        last = self.pre_head_projection[2]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, decoded: Tensor, low: Tensor, features: Tensor) -> Tensor:
        if decoded.shape != low.shape or any(size % 8 for size in decoded.shape[-2:]):
            raise ValueError("VAE SRCnet requires aligned decoded/LQ tensors with dimensions divisible by 8")
        dtype = self.half_projection.weight.dtype
        base = F.pixel_unshuffle(decoded.to(dtype), 2)
        half = self.half_projection(base)
        quarter = self.quarter_projection(F.pixel_unshuffle(base, 2))
        lq = self.lq_projection(F.pixel_unshuffle(low.to(dtype), 4))
        normalized = self.pre_head_norm(features.to(dtype).movedim(1, -1)).movedim(-1, 1)
        guidance = self.pre_head_projection(normalized)
        bottleneck_size = (decoded.shape[-2] // 8, decoded.shape[-1] // 8)
        if guidance.shape[-2:] != bottleneck_size:
            # Nonstandard VAE spatial factors can change the native feature grid.
            guidance = F.interpolate(guidance, size=bottleneck_size, mode="bilinear", align_corners=False)
        residual = self.refiner(base, half, quarter, lq, guidance)
        return decoded + F.pixel_shuffle(residual, 2).to(decoded.dtype)
