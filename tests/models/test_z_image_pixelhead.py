"""Check RGB patch alignment and gradients through the unified decoder."""

import torch
from torch.nn import functional as F

from unituner.models.catalog import ModelFamily
from unituner.models.components.pixelhead_profiles import PIXELHEAD_PROFILES
from unituner.models.z_image.pixelhead import RestorationPixelHead, _rgb_to_rgb4


def test_rgb_patch_repacking_preserves_spatial_and_channel_order() -> None:
    prediction = torch.arange(2 * 192 * 2 * 3).reshape(2, 192, 2, 3).float()
    rgb = F.pixel_shuffle(prediction, 8)
    packed = _rgb_to_rgb4(prediction, 8)
    torch.testing.assert_close(packed, F.pixel_unshuffle(rgb, 4), rtol=0, atol=0)
    torch.testing.assert_close(F.pixel_shuffle(packed, 4), rgb, rtol=0, atol=0)


def test_zero_residual_starts_at_base_and_trains_with_the_trunk() -> None:
    head = RestorationPixelHead(24, 16, profile=PIXELHEAD_PROFILES[ModelFamily.Z_IMAGE])
    assert head.token_projection.out_channels == 1024
    assert head.rgb.in_channels == 512 and head.rgb.out_channels == 192
    assert len(head.trunk) == 2 and len(head.fine_trunk) == 1
    for block in (*head.trunk, *head.fine_trunk):
        assert block.spatial.kernel_size == (3, 3)
        assert block.spatial.groups == block.expand.in_features
        assert block.expand.out_features == 4 * block.expand.in_features
        torch.testing.assert_close(block.scale, torch.ones_like(block.scale))
    low = torch.randn(1, 3, 32, 48)
    tokens = torch.randn(1, 24, 2, 3, requires_grad=True)
    latents = torch.randn(1, 16, 4, 6, requires_grad=True)
    with torch.no_grad():
        normalized = head.token_norm(tokens.movedim(1, -1)).movedim(-1, 1)
        features = head.token_projection(normalized) + head.latent_projection(F.pixel_unshuffle(latents, 2))
        refined = head.fine_trunk(head.feature_up(head.trunk(features)))
        base = F.pixel_shuffle(head.rgb(refined), 8)
    output = head(low, tokens, latents)
    torch.testing.assert_close(output, base, rtol=0, atol=0)
    output.square().mean().backward()
    for gradient in (tokens.grad, latents.grad, head.residual.weight.grad):
        assert gradient is not None and torch.isfinite(gradient).all() and torch.count_nonzero(gradient)

    with torch.no_grad():
        head.residual.weight.sub_(0.01 * head.residual.weight.grad)
    head.zero_grad(set_to_none=True)
    head(low, tokens, latents).square().mean().backward()
    for layer in (head.refine, head.coarse[0], head.coarse[1], head.coarse_up[0]):
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)
            for p in layer.parameters()
        )
