"""Connect native one-step restoration to model-specific pixel decoders."""

import torch
from torch import Tensor

from unituner.models.catalog import ModelFamily
from unituner.models.components.conditioning import Caption
from unituner.models.components.pixelhead_profiles import PIXELHEAD_PROFILES
from unituner.models.flux.conditioning import FluxTextFeatures
from unituner.models.flux.restoration import restore_latents as restore_flux
from unituner.models.flux.transformer import FluxTransformer
from unituner.models.flux2.restoration import restore_latents as restore_flux2
from unituner.models.flux2.transformer import Flux2Transformer
from unituner.models.flux3.restoration import restore_latents as restore_flux3
from unituner.models.flux3.transformer import Flux3Transformer
from unituner.models.image import ImageModel, model_latent_channels
from unituner.models.krea2.conditioning import Krea2TextFeatures
from unituner.models.krea2.restoration import restore_latents as restore_krea2
from unituner.models.krea2.transformer import Krea2Transformer
from unituner.models.moss_image.restoration import restore_latents as restore_moss
from unituner.models.moss_image.transformer import MossImageTransformer
from unituner.models.qwen_image.restoration import restore_latents as restore_qwen
from unituner.models.qwen_image.transformer import QwenImageTransformer
from unituner.models.qwen_image_2_1.restoration import restore_latents as restore_qwen21
from unituner.models.qwen_image_2_1.transformer import QwenImage21Transformer
from unituner.models.z_image.pixelhead import RestorationPixelHead
from unituner.models.z_image.restoration import restore_latents as restore_z_image
from unituner.models.z_image.transformer import ZImageTransformer


def latent_patch(model: ImageModel) -> int:
    if isinstance(model, Krea2Transformer):
        return model.config.patch_size
    return 2 if isinstance(model, ZImageTransformer | FluxTransformer | QwenImageTransformer) else 1


def build_pixelhead(
    model: ImageModel, family: ModelFamily, spatial_factor: int, *, legacy: bool = False
) -> RestorationPixelHead:
    patch = latent_patch(model)
    stride = spatial_factor * patch
    if stride % 8 or (legacy and (family != ModelFamily.Z_IMAGE or stride != 16 or patch != 2)):
        raise ValueError("Unsupported PixelHead token-to-pixel geometry")
    width = (
        model.config.dim if isinstance(model, ZImageTransformer | MossImageTransformer) else model.config.hidden_size
    )
    return RestorationPixelHead(
        width,
        model_latent_channels(model),
        profile=None if legacy else PIXELHEAD_PROFILES[family],
        latent_patch=patch,
        pixel_stride=stride,
    )


def restoration_features(
    model: ImageModel,
    low: Tensor,
    caption: Caption | FluxTextFeatures | Krea2TextFeatures,
    *,
    sigma: float,
) -> tuple[Tensor, Tensor]:
    """Read image-only pre-projection tokens and the native restored latent in one pass."""
    captured: list[Tensor] = []
    capture = captured.append
    if isinstance(model, FluxTransformer) and isinstance(caption, FluxTextFeatures):
        restored = restore_flux(model, low, caption, sigma=sigma, pre_head=capture)
    elif isinstance(model, Krea2Transformer) and isinstance(caption, Krea2TextFeatures):
        restored = restore_krea2(model, low, caption, sigma=sigma, pre_head=capture)
    elif isinstance(caption, Caption):
        if isinstance(model, Flux2Transformer):
            restored = restore_flux2(model, low, caption, sigma=sigma, pre_head=capture)
        elif isinstance(model, Flux3Transformer):
            restored = restore_flux3(model, low, caption, sigma=sigma, pre_head=capture)
        elif isinstance(model, MossImageTransformer):
            restored = restore_moss(model, low, caption, sigma=sigma, pre_head=capture)
        elif isinstance(model, QwenImageTransformer):
            restored = restore_qwen(model, low, caption, sigma=sigma, pre_head=capture)
        elif isinstance(model, QwenImage21Transformer):
            restored = restore_qwen21(model, low, caption, sigma=sigma, pre_head=capture)
        elif isinstance(model, ZImageTransformer):
            restored = restore_z_image(model, low, caption, sigma=sigma, pre_head=capture)
        else:
            raise ValueError("PixelHead captions do not match the DiT")
    else:
        raise ValueError("PixelHead captions do not match the DiT")
    if restored.ndim == 5:
        restored = restored.squeeze(2)
    batch, _, height, width = restored.shape
    patch = latent_patch(model)
    height, width = height // patch, width // patch
    # FLUX.2 emits one BLD tensor per sample. FLUX.3 emits a single packed LD tensor.
    rows = torch.cat(captured, dim=0) if len(captured) > 1 else captured[0]
    if rows.ndim == 2:
        rows = rows.reshape(batch, height * width, rows.shape[-1])
    if rows.shape[:2] != (batch, height * width):
        raise ValueError("PixelHead pre-head tokens do not match the native image grid")
    return rows.transpose(1, 2).reshape(batch, rows.shape[-1], height, width), restored
