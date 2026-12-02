"""Refine restoration RGB reconstructions against aligned LQ pixels."""

from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class NAFBlock(nn.Module):
    """Gated spatial and channel mixing with residual branches."""

    def __init__(self, width: int, *, groups: int) -> None:
        super().__init__()
        self.groups = groups
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Conv2d(width, 2 * width, 1, groups=groups)
        self.spatial = nn.Conv2d(2 * width, 2 * width, 3, padding=1, groups=2 * width)
        self.attention = nn.Conv2d(width, width, 1)
        self.project = nn.Conv2d(width, width, 1, groups=groups)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn_expand = nn.Conv2d(width, 2 * width, 1, groups=groups)
        self.ffn_project = nn.Conv2d(width, width, 1, groups=groups)
        self.beta = nn.Parameter(torch.zeros(width, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(width, 1, 1))

    def _gate(self, expanded: Tensor) -> Tensor:
        # The doubled channels are contiguous within each convolution group.
        left, right = expanded.unflatten(1, (self.groups, 2, -1)).unbind(dim=2)
        return (left * right).flatten(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        mixed = self._gate(self.spatial(self.expand(self.norm(x.movedim(1, -1)).movedim(-1, 1))))
        x = x + self.beta.to(x.dtype) * self.project(mixed * self.attention(mixed.mean(dim=(2, 3), keepdim=True)))
        mixed = self._gate(self.ffn_expand(self.ffn_norm(x.movedim(1, -1)).movedim(-1, 1)))
        return x + self.gamma.to(x.dtype) * self.ffn_project(mixed)


class DetailRefiner(nn.Module):
    """Compare aligned 4x4 pixel blocks and gate the local correction."""

    def __init__(self) -> None:
        super().__init__()
        self.observation = nn.Conv2d(96, 32, 1)
        self.context = nn.Conv2d(256, 32, 1)
        self.spatial = nn.Conv2d(32, 32, 3, padding=1, groups=32)
        self.residual = nn.Conv2d(32, 48, 1)
        self.gate = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, base: Tensor, low: Tensor, context: Tensor) -> Tensor:
        patches = F.pixel_unshuffle(torch.cat((base, low), dim=1), 4)
        mixed = self.observation(patches) + self.context(context)
        mixed = mixed + F.gelu(self.spatial(mixed))
        return F.pixel_shuffle(self.residual(mixed) * self.gate(mixed).sigmoid(), 4)


class SRCnet(nn.Module):
    """Five-scale structure reconstruction and quarter-scale detail correction."""

    def __init__(self) -> None:
        super().__init__()
        widths = (64, 128, 256, 512, 1024)
        encoder_depths = (1, 1, 2, 3)
        decoder_depths = (2, 2, 1)

        def stage(width: int, depth: int) -> nn.Sequential:
            groups = 32 if width == widths[0] else 16
            return nn.Sequential(*(NAFBlock(width, groups=groups) for _ in range(depth)))

        pairs = tuple(pairwise(widths))
        self.stem = nn.Conv2d(6, widths[0], 1)
        self.encoders = nn.ModuleList(
            stage(width, depth) for width, depth in zip(widths[:-1], encoder_depths, strict=True)
        )
        self.down = nn.ModuleList(nn.Conv2d(4 * fine, coarse, 1, groups=8) for fine, coarse in pairs)
        self.middle = stage(widths[-1], 4)
        self.up = nn.ModuleList(nn.Conv2d(coarse, 4 * fine, 1, groups=8) for fine, coarse in reversed(pairs))
        self.decoders = nn.ModuleList(
            stage(width, depth) for width, depth in zip(reversed(widths[1:-1]), decoder_depths, strict=True)
        )
        self.detail = DetailRefiner()
        self.output = nn.Conv2d(widths[0], 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, base: Tensor, low: Tensor, guidance: Tensor) -> Tensor:
        x = self.stem(torch.cat((base, low), dim=1))
        skips = []
        for encoder, down in zip(self.encoders, self.down, strict=True):
            x = encoder(x)
            skips.append(x)
            x = down(F.pixel_unshuffle(x, 2))
        x = self.middle(x + guidance)
        for index, decoder in enumerate(self.decoders):
            x = decoder(F.pixel_shuffle(self.up[index](x), 2) + skips.pop())
            if index == 1:
                detail = self.detail(base, low, x)
        # Project the last skip and upsampled features together to RGB.
        x = F.pixel_shuffle(self.up[-1](x), 2) + skips.pop()
        return self.output(x) + detail


class RestorationSRCnet(nn.Module):
    """Refine base RGB with aligned LQ pixels and native DiT image features."""

    def __init__(self, *, feature_width: int) -> None:
        super().__init__()
        self.refiner = SRCnet()
        self.pre_head_norm = nn.LayerNorm(feature_width)
        self.pre_head_projection = nn.Sequential(nn.Conv2d(feature_width, 128, 1), nn.GELU(), nn.Conv2d(128, 1024, 1))

    def forward(self, decoded: Tensor, low: Tensor, features: Tensor) -> Tensor:
        if decoded.shape != low.shape or decoded.ndim != 4 or decoded.shape[1] != 3:
            raise ValueError("SRCnet requires aligned RGB decoded/LQ tensors")
        dtype = self.refiner.stem.weight.dtype
        height, width = decoded.shape[-2:]
        pad = (0, -width % 16, 0, -height % 16)
        base = F.pad(decoded.to(dtype), pad, mode="replicate") if any(pad) else decoded.to(dtype)
        aligned = F.pad(low.to(dtype), pad, mode="replicate") if any(pad) else low.to(dtype)
        normalized = self.pre_head_norm(features.to(dtype).movedim(1, -1)).movedim(-1, 1)
        guidance = self.pre_head_projection(normalized)
        grid = (base.shape[-2] // 16, base.shape[-1] // 16)
        if guidance.shape[-2:] != grid:
            guidance = F.interpolate(guidance, size=grid, mode="bilinear", align_corners=False)
        residual = self.refiner(base, aligned, guidance)
        return decoded + residual[..., :height, :width].to(decoded.dtype)
