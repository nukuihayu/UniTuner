"""Stage image encoding, native one-step prediction and decoding for image restoration."""

from contextlib import ExitStack
from pathlib import Path

import torch

from unituner.adapters.encoder import load_encoder_adapters
from unituner.artifacts.tensors import TensorReader, iter_tensors
from unituner.config.restoration_inference import RestorationInferenceConfig
from unituner.data.media.image import save_image
from unituner.data.media.restoration import read_restoration_image
from unituner.execution.attention import inference_attention
from unituner.execution.runtime import runtime_scope
from unituner.inference.adapters import image_adapter
from unituner.inference.restoration.sigma import restoration_sigma as _restoration_sigma
from unituner.inference.restoration.text import encode_caption
from unituner.inference.restoration.vae import (
    decode_restoration_latents,
    encode_restoration_image,
)
from unituner.logging import publish_result
from unituner.models.catalog import ModelFamily, image_family_spec, supports_restoration
from unituner.models.components.conditioning import Caption
from unituner.models.components.image_encoders import load_image_vae
from unituner.models.components.image_geometry import image_latent_geometry
from unituner.models.components.pixelhead_profiles import PIXELHEAD_ARCHITECTURE, VAE_SRCNET_ARCHITECTURE
from unituner.models.components.restoration_pixelhead import build_pixelhead, restoration_features
from unituner.models.flux.conditioning import FluxTextFeatures
from unituner.models.flux.restoration import restore_latents as restore_flux
from unituner.models.flux.transformer import FluxTransformer
from unituner.models.flux2.restoration import restore_latents as restore_flux2
from unituner.models.flux2.transformer import Flux2Transformer
from unituner.models.flux3.restoration import restore_latents as restore_flux3
from unituner.models.flux3.transformer import Flux3Transformer
from unituner.models.image import load_image_model, model_latent_channels, validate_model_selection
from unituner.models.krea2.conditioning import Krea2TextFeatures
from unituner.models.krea2.restoration import restore_latents as restore_krea2_latents
from unituner.models.krea2.transformer import Krea2Transformer
from unituner.models.moss_image.restoration import restore_latents as restore_moss
from unituner.models.moss_image.transformer import MossImageTransformer
from unituner.models.qwen_image.restoration import restore_latents as restore_qwen_latents
from unituner.models.qwen_image.transformer import QwenImageTransformer
from unituner.models.qwen_image.vae import QwenImageVAE
from unituner.models.qwen_image_2_1.restoration import restore_latents as restore_qwen21_latents
from unituner.models.qwen_image_2_1.transformer import QwenImage21Transformer
from unituner.models.z_image.loading import load_z_image_vae
from unituner.models.z_image.pixelhead import RestorationSRCnet
from unituner.models.z_image.restoration import restore_latents
from unituner.models.z_image.transformer import ZImageTransformer
from unituner.precision import FLOAT_DTYPES


@torch.no_grad()
@runtime_scope
def run(config: RestorationInferenceConfig, *, device: str) -> int:
    """Restore one RGB image with FP32 posterior-mean encoding and direct one-step prediction.

    Use local artifacts only. Text, encoder, denoiser and decoder occupy the
    selected device in stages. Preserve oriented input dimensions via reflection
    padding/cropping. Optional native encoder and published denoiser adapters have
    scoped reversible owners. Atomically publish PNG only after successful decode.
    """
    with inference_attention(config.attention_backend):
        family = config.model.family
        spec = image_family_spec(family)
        if not supports_restoration(family, config.model.variant):
            raise ValueError("Restoration is not supported for this model variant")
        vae_path, text_path = config.model.vae, config.model.text_encoder
        if vae_path is None or text_path is None:
            raise ValueError("Restoration requires model.vae and model.text_encoder")
        if Path(config.input).resolve() == Path(config.output).resolve():
            raise ValueError("Restoration output must differ from the input image")
        selected = torch.device(device)
        if selected.type not in {"cpu", "cuda"}:
            raise ValueError("Restoration entry supports CPU and CUDA devices")
        sigma = _restoration_sigma(config)
        head_path = config.pixelhead_weights if config.uses_pixelhead else None
        if head_path is not None:
            with TensorReader(Path(head_path)) as reader:
                metadata = reader.metadata()
            if metadata.get("unituner.restoration.pixelhead_family", family.value) != family.value:
                raise ValueError("PixelHead weights belong to a different model family")
            architecture = metadata.get("unituner.restoration.head", PIXELHEAD_ARCHITECTURE)
            if architecture != PIXELHEAD_ARCHITECTURE:
                raise ValueError(f"PixelHead weights use {architecture}; expected {PIXELHEAD_ARCHITECTURE}")
        vae = (
            load_z_image_vae(Path(vae_path), encoder_only=True).eval().requires_grad_(False)
            if head_path is not None and family == ModelFamily.Z_IMAGE
            else load_image_vae(Path(vae_path), family=config.model.family, device=torch.device("cpu"))
        )
        if isinstance(vae, QwenImageVAE) and vae.config.input_channels != 3:
            raise ValueError("Qwen restoration requires RGB vae")
        if family == ModelFamily.KREA2 and (
            vae.config.latent_channels != 16 or not isinstance(vae, QwenImageVAE) or vae.config.spatial_factor != 8
        ):
            raise ValueError("Krea2 restoration requires shared RGB Qwen vae with latent16/factor8")
        geometry = image_latent_geometry(vae)
        pixels, (width, height) = read_restoration_image(Path(config.input), granularity=geometry.restoration_alignment)
        if config.resolution is not None and (width, height) != (config.resolution, config.resolution):
            raise ValueError("LQ dimensions do not match the configured restoration resolution")
        caption = encode_caption(config, device=selected)
        try:
            vae.to(selected)
            with ExitStack() as stack:
                stack.enter_context(torch.autocast(selected.type, enabled=False))
                if config.encoder_weights is not None:
                    encoder = load_encoder_adapters(vae.encoder, Path(config.encoder_weights))
                    stack.callback(encoder.close)
                low_latents = encode_restoration_image(vae, pixels.unsqueeze(0).to(selected)).cpu()
        finally:
            vae.cpu()
        model = (
            load_image_model(
                config.model,
                device=selected,
                dtype=FLOAT_DTYPES[spec.inference_precision],
            )
            .eval()
            .requires_grad_(False)
        )
        validate_model_selection(config.model, model)
        if model_latent_channels(model) != geometry.channels:
            raise ValueError("Restoration model variant/channels differ from the supplied model/vae")
        srcnet = None
        if config.vae_srcnet_weights is not None:
            if not isinstance(model, ZImageTransformer):
                raise ValueError("VAE SRCnet requires Z-Image")
            srcnet_path = Path(config.vae_srcnet_weights)
            with TensorReader(srcnet_path) as reader:
                architecture = reader.metadata().get("unituner.restoration.head", VAE_SRCNET_ARCHITECTURE)
            if architecture != VAE_SRCNET_ARCHITECTURE:
                raise ValueError(f"SRCnet weights use {architecture}; expected {VAE_SRCNET_ARCHITECTURE}")
            srcnet = RestorationSRCnet(feature_width=model.config.dim)
            srcnet.load_state_dict(dict(iter_tensors(srcnet_path)), strict=True)
        features = None
        with (
            torch.autocast(selected.type, enabled=spec.inference_precision == "bf16", dtype=torch.bfloat16),
            image_adapter(model, config.adapter),
        ):
            if head_path is not None or srcnet is not None:
                if isinstance(caption, FluxTextFeatures):
                    condition = FluxTextFeatures(caption.captions.to(selected), caption.pooled.to(selected))
                elif isinstance(caption, Krea2TextFeatures):
                    condition = Krea2TextFeatures(caption.features.to(selected), caption.lengths)
                else:
                    condition = Caption(
                        caption.features.to(device=selected, dtype=low_latents.dtype),
                        None if caption.mask is None else caption.mask.to(selected),
                        caption.lengths,
                    )
                features, restored = restoration_features(model, low_latents.to(selected), condition, sigma=sigma)
            elif isinstance(model, FluxTransformer):
                if not isinstance(caption, FluxTextFeatures):
                    raise ValueError("FLUX requires pooled CLIP and T5 features")
                restored = restore_flux(
                    model,
                    low_latents.to(selected),
                    FluxTextFeatures(caption.captions.to(selected), caption.pooled.to(selected)),
                    sigma=sigma,
                ).cpu()
            elif isinstance(model, Krea2Transformer):
                if not isinstance(caption, Krea2TextFeatures):
                    raise ValueError("Krea2 restoration requires selected-layer captions")
                restored = restore_krea2_latents(
                    model,
                    low_latents.to(selected),
                    Krea2TextFeatures(caption.features.to(selected), caption.lengths),
                    sigma=sigma,
                ).cpu()
            else:
                if not isinstance(caption, Caption):
                    raise ValueError("Selected-layer captions require Krea2 restoration")
                condition = Caption(
                    caption.features.to(device=selected, dtype=low_latents.dtype),
                    None if caption.mask is None else caption.mask.to(selected),
                    caption.lengths,
                )
                restored = (
                    restore_flux2(model, low_latents.to(selected), condition, sigma=sigma)
                    if isinstance(model, Flux2Transformer)
                    else restore_flux3(model, low_latents.to(selected), condition, sigma=sigma)
                    if isinstance(model, Flux3Transformer)
                    else restore_moss(model, low_latents.to(selected), condition, sigma=sigma)
                    if isinstance(model, MossImageTransformer)
                    else restore_qwen21_latents(model, low_latents.to(selected), condition, sigma=sigma)
                    if isinstance(model, QwenImage21Transformer)
                    else restore_qwen_latents(model, low_latents.to(selected), condition, sigma=sigma)
                    if isinstance(model, QwenImageTransformer)
                    else restore_latents(model, low_latents.to(selected), condition, sigma=sigma)
                ).cpu()
        if head_path is not None:
            assert features is not None
            head = build_pixelhead(model, family, geometry.spatial_factor)
            del model
            head.load_state_dict(dict(iter_tensors(Path(head_path))), strict=True)
            head.to(selected).eval()
            result = head(features, pixels.unsqueeze(0).to(selected))[0, :, :height, :width].float().cpu()
        else:
            del model
            try:
                vae.to(selected)
                with torch.autocast(selected.type, enabled=False):
                    decoded = decode_restoration_latents(vae, restored.to(selected))
                    if srcnet is not None:
                        assert features is not None
                        vae.cpu()
                        decoded = srcnet.to(selected).eval()(
                            decoded,
                            pixels.unsqueeze(0).to(selected),
                            None if features is None else features.to(selected),
                        )
                    result = decoded[0, :, :height, :width].float().cpu()
            finally:
                vae.cpu()
        save_image(result, Path(config.output))
        publish_result(
            {"restored": True, "width": width, "height": height},
            stage="restore",
            message=f"Saved restored image, {width}x{height}: {config.output}",
        )
        return 0
