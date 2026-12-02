"""Check DWD patch phase ordering and gradients."""

import torch
from torch.nn import functional as F

from unituner.models.components.restoration_pixelhead import RestorationPixelHead, _oklab_to_srgb


def test_pixelhead_matches_token_projection_and_patch_layout() -> None:
    head = RestorationPixelHead(24, 16)
    tokens = torch.randn(2, 24, 2, 3, requires_grad=True)
    patches = F.linear(tokens.permute(0, 2, 3, 1), head.head.weight, head.head.bias)
    expected_oklab = patches.reshape(2, 2, 3, 3, 16, 16).permute(0, 3, 1, 4, 2, 5).reshape(2, 3, 32, 48)
    output = head(tokens, torch.rand(2, 3, 32, 48))
    torch.testing.assert_close(output, _oklab_to_srgb(expected_oklab), rtol=0, atol=0)
    output.square().mean().backward()
    for gradient in (tokens.grad, head.head.weight.grad, head.srcnet.refiner.detail.residual.weight.grad):
        assert gradient is not None and torch.isfinite(gradient).all() and torch.count_nonzero(gradient)
