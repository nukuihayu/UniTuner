"""Restoration head checkpoint formats and supported DWD backbones."""

from unituner.models.catalog import ModelFamily

PIXELHEAD_ARCHITECTURE = "image-pixelhead-dwd-v3"


def validate_pixelhead_artifact(metadata: dict[str, str]) -> None:
    """Validate the direct pixel projection artifact before loading its tensors."""
    if metadata.get("unituner.restoration.head") != PIXELHEAD_ARCHITECTURE:
        raise ValueError(f"Unsupported PixelHead weights: expected {PIXELHEAD_ARCHITECTURE}")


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
