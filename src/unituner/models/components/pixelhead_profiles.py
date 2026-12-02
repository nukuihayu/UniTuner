"""Restoration head checkpoint formats and supported DWD backbones."""

from unituner.models.catalog import ModelFamily

VAE_SRCNET_ARCHITECTURE = "z-image-vae-srcnet-v3"
PIXELHEAD_ARCHITECTURE = "image-pixelhead-dwd-srcnet-v2"
SRCNET_LAYOUT = "fullwidth"
SRCNET_PROFILE_KEY = "unituner.restoration.srcnet_profile"


def validate_srcnet_artifact(metadata: dict[str, str], architecture: str) -> None:
    """Require the full-width layout recorded by the restoration trainer."""
    if metadata.get("unituner.restoration.head") != architecture or metadata.get(SRCNET_PROFILE_KEY) != SRCNET_LAYOUT:
        raise ValueError(f"Unsupported restoration weights: expected {architecture} ({SRCNET_LAYOUT})")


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
