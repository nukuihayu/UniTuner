"""Model-specific starting points for single-image PixelHead restoration."""

from dataclasses import dataclass

from unituner.models.catalog import ModelFamily


@dataclass(frozen=True, slots=True)
class PixelHeadProfile:
    """Width, depth and kernel on the native and doubled token grids."""

    width: int
    fine_width: int
    blocks: int = 2
    fine_blocks: int = 1
    kernel: int = 3


PIXELHEAD_PROFILES = {
    ModelFamily.Z_IMAGE: PixelHeadProfile(512, 256, kernel=7),
    ModelFamily.FLUX: PixelHeadProfile(512, 256),
    ModelFamily.FLUX2: PixelHeadProfile(768, 384),
    ModelFamily.FLUX3: PixelHeadProfile(768, 384),
    ModelFamily.MOSS_IMAGE: PixelHeadProfile(768, 384),
    ModelFamily.QWEN_IMAGE: PixelHeadProfile(768, 384, fine_blocks=2),
    ModelFamily.QWEN_IMAGE_2_1: PixelHeadProfile(768, 384, fine_blocks=2),
    ModelFamily.KREA2: PixelHeadProfile(1024, 512),
}
