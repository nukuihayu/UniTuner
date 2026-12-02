"""Reconstruct RGB from one Z-Image restoration pass and aligned LQ pixels."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from unituner.models.components.pixelhead_profiles import VAE_SRCNET_LEGACY, VAE_SRCNET_PRE_HEAD, PixelHeadProfile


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

    def forward(
        self, base: Tensor, half: Tensor, quarter: Tensor, lq: Tensor, guidance: Tensor | None = None
    ) -> Tensor:
        half_skip = self.encoder_half(self.stem(torch.cat((base, half), dim=1)))
        fused = self.fuse_quarter(torch.cat((self.down_quarter(half_skip), quarter, lq), dim=1))
        quarter_skip = self.encoder_quarter(fused)
        x = self.down_eighth(quarter_skip)
        if guidance is not None:
            x = x + guidance
        x = self.middle(x)
        x = self.decoder_quarter(self.up_quarter(x) + quarter_skip)
        return self.output(self.decoder_half(self.up_half(x) + half_skip))


class VaeSRCnet(nn.Module):
    """Refine decoded RGB with aligned LQ pixels and optional DiT image features."""

    def __init__(self, *, feature_width: int | None = None) -> None:
        super().__init__()
        self.half_projection = nn.Conv2d(12, 32, 3, padding=1)
        self.quarter_projection = nn.Conv2d(48, 64, 3, padding=1)
        self.lq_projection = nn.Conv2d(48, 64, 3, padding=1)
        self.refiner = SRCnet()
        self.pre_head_norm = None if feature_width is None else nn.LayerNorm(feature_width)
        self.pre_head_projection = (
            None
            if feature_width is None
            else nn.Sequential(nn.Conv2d(feature_width, 96, 1), nn.PixelShuffle(2), nn.Conv2d(24, 128, 1))
        )
        if self.pre_head_projection is not None:
            last = self.pre_head_projection[2]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    @property
    def architecture(self) -> str:
        return VAE_SRCNET_LEGACY if self.pre_head_projection is None else VAE_SRCNET_PRE_HEAD

    def forward(self, decoded: Tensor, low: Tensor, features: Tensor | None = None) -> Tensor:
        if decoded.shape != low.shape or any(size % 8 for size in decoded.shape[-2:]):
            raise ValueError("VAE SRCnet requires aligned decoded/LQ tensors with dimensions divisible by 8")
        dtype = self.half_projection.weight.dtype
        base = F.pixel_unshuffle(decoded.to(dtype), 2)
        half = self.half_projection(base)
        quarter = self.quarter_projection(F.pixel_unshuffle(base, 2))
        lq = self.lq_projection(F.pixel_unshuffle(low.to(dtype), 4))
        guidance = None
        if self.pre_head_norm is not None and self.pre_head_projection is not None:
            if features is None:
                raise ValueError("VAE SRCnet requires DiT pre-head image features")
            normalized = self.pre_head_norm(features.to(dtype).movedim(1, -1)).movedim(-1, 1)
            guidance = self.pre_head_projection(normalized)
            bottleneck_size = (decoded.shape[-2] // 8, decoded.shape[-1] // 8)
            if guidance.shape[-2:] != bottleneck_size:
                # Nonstandard VAE spatial factors can change the native feature grid.
                guidance = F.interpolate(guidance, size=bottleneck_size, mode="bilinear", align_corners=False)
        residual = self.refiner(base, half, quarter, lq, guidance)
        return decoded + F.pixel_shuffle(residual, 2).to(decoded.dtype)


class ConvNeXtBlock(nn.Module):
    """Mix neighboring image tokens with a depthwise convolution and channel MLP."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.spatial = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 4 * width)
        self.project = nn.Linear(4 * width, width)
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        mixed = self.norm(self.spatial(x).movedim(1, -1))
        mixed = self.project(F.gelu(self.expand(mixed)))
        return x + (mixed * self.scale.to(mixed.dtype)).movedim(-1, 1)


def _rgb_to_rgb4(prediction: Tensor, patch: int) -> Tensor:
    batch, _, height, width = prediction.shape
    tiles = patch // 4
    # Each axis has a coarse block index followed by its fine pixel phase.
    return (
        prediction.reshape(batch, 3, tiles, 4, tiles, 4, height, width)
        .permute(0, 1, 3, 5, 6, 2, 7, 4)
        .reshape(batch, 48, height * tiles, width * tiles)
    )


class RestorationPixelHead(nn.Module):
    """Predict image patches on the DiT grid and refine them against aligned LQ pixels."""

    def __init__(
        self,
        feature_width: int,
        latent_channels: int,
        *,
        profile: PixelHeadProfile,
        latent_patch: int = 2,
        pixel_stride: int = 16,
    ) -> None:
        super().__init__()
        self.latent_patch = latent_patch
        self.pixel_stride = pixel_stride
        width = profile.width
        self.token_projection = nn.Conv2d(feature_width, width, 1)
        self.latent_projection = nn.Conv2d(latent_patch**2 * latent_channels, width, 1)
        self.token_norm = nn.LayerNorm(feature_width)
        self.trunk = nn.Sequential(*(ConvNeXtBlock(width) for _ in range(profile.blocks)))
        self.feature_up = nn.Sequential(nn.Conv2d(width, 4 * profile.fine_width, 1), nn.PixelShuffle(2))
        self.fine_trunk = nn.Sequential(*(ConvNeXtBlock(profile.fine_width) for _ in range(profile.fine_blocks)))
        self.rgb = nn.Conv2d(profile.fine_width, 3 * (pixel_stride // 2) ** 2, 1)
        self.refine_fusion = nn.Conv2d(96, 48, 1)
        self.refine = NAFBlock(48)
        self.coarse = nn.Sequential(nn.Conv2d(48, 64, 2, stride=2), NAFBlock(64))
        self.coarse_up = nn.Sequential(nn.Conv2d(64, 192, 1), nn.PixelShuffle(2))
        self.residual = nn.Conv2d(48, 48, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, pixels: Tensor, features: Tensor, latents: Tensor) -> Tensor:
        """Decode aligned normalized RGB with one final PixelShuffle."""
        token_h, token_w = features.shape[-2:]
        if pixels.shape[-2:] != (token_h * self.pixel_stride, token_w * self.pixel_stride) or latents.shape[-2:] != (
            token_h * self.latent_patch,
            token_w * self.latent_patch,
        ):
            raise ValueError("PixelHead requires aligned RGB, native image tokens and restored latents")
        dtype = self.token_projection.weight.dtype
        features = self.token_norm(features.to(dtype).movedim(1, -1)).movedim(-1, 1)
        tokens = self.token_projection(features)
        latent_patches = self.latent_projection(F.pixel_unshuffle(latents.to(dtype), self.latent_patch))
        trunk = self.trunk(tokens + latent_patches)
        base4 = _rgb_to_rgb4(self.rgb(self.fine_trunk(self.feature_up(trunk))), self.pixel_stride // 2)
        lq4 = F.pixel_unshuffle(pixels.to(base4.dtype), 4)
        fine = self.refine(self.refine_fusion(torch.cat((base4, lq4), dim=1)))
        fine = fine + self.coarse_up(self.coarse(fine))
        return F.pixel_shuffle(base4 + self.residual(fine), 4)
