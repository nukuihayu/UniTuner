"""Restore normalized Qwen2.1 image latents by direct LQ velocity injection."""

import torch
from torch import Tensor, nn

from unituner.models.components.conditioning import Caption
from unituner.models.qwen_image_2_1.conditioning import pack_latents, unpack_latents
from unituner.models.qwen_image_2_1.transformer import QwenImage21Transformer


def restore_latents(model: QwenImage21Transformer, low_latents: Tensor, caption: Caption, *, sigma: float) -> Tensor:
    """Return FP32 low-sigma*velocity with no extra noising, references, CFG or RCM mask.

    Latents use normalized BC1HW, with native patch1 grids. Text uses BLD and
    optional host prefix lengths from batch_captions. Native model time follows
    full(sigma*1000)/1000, matching the actual restoration trainer call_dit
    boundary. Preserve encoder/input/denoiser gradients, modes and caller RNG.
    """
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
    prediction = model(
        pack_latents(low_latents),
        caption.features,
        timesteps / 1000,
        (((1, low_latents.shape[-2], low_latents.shape[-1]),),),
        text_lengths=caption.lengths,
    )
    return (
        low_latents
        - sigma * unpack_latents(prediction, height=low_latents.shape[-2], width=low_latents.shape[-1]).float()
    )


def load_restoration_head(path: str, model: QwenImage21Transformer, device: torch.device) -> nn.Module:
    """Freeze the readout, not the gradient from RGB to the transformer and LQ encoder."""
    from unituner.models.qwen_image_2_1.pixel_head import QwenImage21PixelHead, load_qwen21_pixel_head

    with torch.random.fork_rng(devices=[]):
        head = load_qwen21_pixel_head(path, device=device)
    base = head if isinstance(head, QwenImage21PixelHead) else head.base
    if (base.d_feat, base.d_lat, base.out_channels) != (model.config.hidden_size, model.config.in_channels, 4):
        raise ValueError("PixelHead requires matching Qwen2.1 hidden/latent dimensions and RGBA output")
    return head.requires_grad_(False).eval()


def restore_pixels(
    model: QwenImage21Transformer, head: nn.Module, low: Tensor, caption: Caption, *, sigma: float
) -> Tensor:
    """Pair the last normalized target tokens with the same pass's normalized x0, without detaching either."""
    from unituner.models.qwen_image_2_1.pixel_head import (
        QwenImage21PixelHeadV2,
        QwenImage21PixelHeadV3,
        QwenImage21PixelHeadX2,
    )

    features: list[Tensor] = []

    def capture(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        features.append(args[0])

    with model.proj_out.register_forward_pre_hook(capture):
        x0 = restore_latents(model, low, caption, sigma=sigma).squeeze(2)
    (tokens,) = features
    if isinstance(head, QwenImage21PixelHeadV2 | QwenImage21PixelHeadV3):
        rgba = head(tokens, x0, sigma=sigma)
    elif isinstance(head, QwenImage21PixelHeadX2):
        rgba = head(tokens, x0, scale=1)
    else:
        rgba = head(tokens, x0)
    return rgba[:, :3].float()
