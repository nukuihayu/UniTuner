"""Restoration head checkpoint formats and supported DWD backbones."""

from unituner.models.catalog import ModelFamily

VAE_SRCNET_ARCHITECTURE = "z-image-vae-srcnet-v3"
PIXELHEAD_ARCHITECTURE = "image-pixelhead-dwd-srcnet-v2"
PIXELHEAD_FAMILIES = frozenset(
    (
        ModelFamily.Z_IMAGE,
        ModelFamily.FLUX,
        ModelFamily.FLUX2,
        ModelFamily.FLUX3,
        ModelFamily.MOSS_IMAGE,
        ModelFamily.QWEN_IMAGE,
        ModelFamily.QWEN_IMAGE_2_1,
        ModelFamily.KREA2,
        ModelFamily.MINIMAX_H3_IMAGE,
    )
)
