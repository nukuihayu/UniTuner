"""Shared PixelHead geometry and supported native image backbones."""

from dataclasses import dataclass

from unituner.models.catalog import ModelFamily


@dataclass(frozen=True, slots=True)
class PixelHeadProfile:
    """Width and depth on the native and doubled token grids."""

    width: int
    fine_width: int
    blocks: int = 2
    fine_blocks: int = 1


VAE_SRCNET_LEGACY = "z-image-vae-srcnet-v1"
VAE_SRCNET_PRE_HEAD = "z-image-vae-srcnet-v2"


# The Trainer's standard 2D trunk. Each native backbone still supplies its own
# feature width, latent packing and effective pixel stride.
PIXELHEAD_ARCHITECTURE = "image-pixelhead-v3"
PIXELHEAD_PROFILES = dict.fromkeys(
    (
        ModelFamily.Z_IMAGE,
        ModelFamily.FLUX,
        ModelFamily.FLUX2,
        ModelFamily.FLUX3,
        ModelFamily.MOSS_IMAGE,
        ModelFamily.QWEN_IMAGE,
        ModelFamily.QWEN_IMAGE_2_1,
        ModelFamily.KREA2,
    ),
    PixelHeadProfile(1024, 512),
)
