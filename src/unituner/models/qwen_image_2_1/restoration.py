"""Qwen2.1 restoration with a latent velocity or direct feature-to-pixel readout."""

import torch
from torch import Tensor, nn

from unituner.models.components.conditioning import Caption
from unituner.models.qwen_image_2_1.conditioning import pack_latents, unpack_latents
from unituner.models.qwen_image_2_1.transformer import QwenImage21Transformer


def _predict(
    model: QwenImage21Transformer, low_latents: Tensor, caption: Caption, *, sigma: float, features_only: bool
) -> Tensor:
    if (
        low_latents.ndim != 5
        or min(low_latents.shape) < 1
        or low_latents.shape[1:3] != (model.config.in_channels, 1)
        or model.config.out_channels != model.config.in_channels
        or low_latents.dtype != torch.float32
        or not 0 < sigma < 1
        or (caption.mask is not None and caption.lengths is None)
    ):
        raise ValueError("Qwen Image2.1 restoration requires FP32 BC1HW,0<sigma<1 and host caption lengths for padding")
    timesteps = torch.full((low_latents.shape[0],), sigma * 1000, device=low_latents.device, dtype=torch.float32)
    return model(
        pack_latents(low_latents),
        caption.features,
        timesteps / 1000,
        (((1, low_latents.shape[-2], low_latents.shape[-1]),),),
        text_lengths=caption.lengths,
        features_only=features_only,
    )


def restore_latents(model: QwenImage21Transformer, low_latents: Tensor, caption: Caption, *, sigma: float) -> Tensor:
    """Return FP32 low-sigma*velocity with no extra noising, references, CFG or RCM mask.

    Latents use normalized BC1HW, with native patch1 grids. Text uses BLD and
    optional host prefix lengths from batch_captions. Native model time follows
    full(sigma*1000)/1000, matching the actual restoration trainer call_dit
    boundary. Preserve encoder/input/denoiser gradients, modes and caller RNG.
    """
    prediction = _predict(model, low_latents, caption, sigma=sigma, features_only=False)
    return (
        low_latents
        - sigma * unpack_latents(prediction, height=low_latents.shape[-2], width=low_latents.shape[-1]).float()
    )


def load_restoration_head(
    path: str, model: QwenImage21Transformer, device: torch.device, *, trainable: bool = False
) -> nn.Module:
    """Load the RGB readout independently of the DiT's full/adapter trainability policy."""
    from unituner.models.qwen_image_2_1.pixel_head import (
        QwenImage21PixelHead,
        QwenImage21PixelHeadX2,
        load_qwen21_pixel_head,
    )

    with torch.random.fork_rng(devices=[]):
        head = load_qwen21_pixel_head(path, device=device)
    base = head if isinstance(head, QwenImage21PixelHead) else head.base
    if (base.d_feat, base.d_lat, base.out_channels) != (model.config.hidden_size, model.config.in_channels, 4):
        raise ValueError("PixelHead requires matching Qwen2.1 hidden/latent dimensions and RGBA output")
    head.train(trainable).requires_grad_(trainable)
    if trainable and isinstance(head, QwenImage21PixelHeadX2):
        # Same-resolution restoration executes only the 1x trunk of an X2 checkpoint.
        head.requires_grad_(False)
        base.requires_grad_(True)
    return head


def restore_pixels(
    model: QwenImage21Transformer, head: nn.Module, low: Tensor, caption: Caption, *, sigma: float
) -> Tensor:
    """Decode normalized target features and the original LQ latent. Sigma only conditions the networks."""
    from unituner.models.qwen_image_2_1.pixel_head import (
        QwenImage21PixelHeadV2,
        QwenImage21PixelHeadV3,
        QwenImage21PixelHeadX2,
    )

    tokens = _predict(model, low, caption, sigma=sigma, features_only=True)
    spatial = low.squeeze(2)
    if isinstance(head, QwenImage21PixelHeadV2 | QwenImage21PixelHeadV3):
        rgba = head(tokens, spatial, sigma=sigma)
    elif isinstance(head, QwenImage21PixelHeadX2):
        rgba = head(tokens, spatial, scale=1)
    else:
        rgba = head(tokens, spatial)
    return rgba[:, :3].float()
