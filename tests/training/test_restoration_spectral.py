"""Verify the image and frequency objectives on the restoration path."""

import torch

from unituner.config.restoration import RestorationLossWeights
from unituner.config.wavelet import WaveletLossConfig
from unituner.training.losses.restoration import generator_loss
from unituner.training.losses.wavelet import WaveletLoss


def test_bf16_image_losses_keep_fp32_values_and_train_on_tile_errors():
    weights = RestorationLossWeights(l1=0.0, lrr=0.0, gan=0.0, dv3d=0.0, charbonnier=0.75, mse=0.35, log_fft=0.08)
    wavelet = WaveletLoss(WaveletLossConfig(wavelet="haar", levels=2, ll_level_threshold=1), device="cpu")
    target = torch.zeros(1, 3, 32, 48, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        same = generator_loss(target, target, target, None, weights)
        torch.testing.assert_close(same.total, torch.tensor(0.00075))
        torch.testing.assert_close(wavelet(target, target), torch.zeros(()))
        image = target.detach().clone()
        image[..., ::8] = 0.5
        image.requires_grad_()
        result = generator_loss(image, target, target, None, weights)
        haar = wavelet(image, target.detach())
        total = result.total + haar
    expected_mse = torch.tensor(0.25 / 8)
    expected_charbonnier = 0.875 * 0.001 + (0.125 * torch.sqrt(torch.tensor(0.25 + 1e-6)))
    torch.testing.assert_close(result.metrics["mse"], expected_mse)
    torch.testing.assert_close(result.metrics["charbonnier"], expected_charbonnier)
    assert result.metrics["log_fft"] > 0 and haar > 0
    expected_total = 0.75 * expected_charbonnier + 0.35 * expected_mse + 0.08 * result.metrics["log_fft"]
    torch.testing.assert_close(result.total, expected_total)
    total.backward()
    assert image.grad is not None and torch.isfinite(image.grad).all() and image.grad.abs().sum() > 0
    assert target.grad is None
