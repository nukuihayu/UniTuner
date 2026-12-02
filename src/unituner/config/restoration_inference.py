"""Declare one-step image restoration inputs without importing compute backends."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from unituner.config.generation import GenerationAdapterConfig
from unituner.config.model import ModelConfig
from unituner.config.runtime import RuntimeConfig
from unituner.models.catalog import ModelFamily
from unituner.models.components.pixelhead_profiles import PIXELHEAD_PROFILES


class RestorationInferenceConfig(BaseModel):
    """Select local artifacts and a low-quality image, preserving its oriented size.

    Sigma must match training. Reflection padding supplies the native spatial
    granularity; output is cropped back without resampling the source image.
    Encoder weights are optional only for models trained without encoder adapters.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    model: ModelConfig
    input: str = Field(min_length=1)
    output: str = Field(min_length=1)
    prompt: str = ""
    attention_backend: Literal["torch", "kitchen-int8"] = "torch"
    sigma: float | None = Field(default=None, gt=0, lt=1)
    adapter: GenerationAdapterConfig | None = None
    decoder: Literal["vae", "pixelhead"] | None = None
    pixelhead_weights: str | None = Field(default=None, min_length=1)
    srcnet_weights: str | None = Field(default=None, min_length=1)
    resolution: int | None = Field(default=None, ge=16, multiple_of=16)
    encoder_weights: str | None = Field(default=None, min_length=1)
    reference_images: tuple[str, ...] = ()

    @property
    def uses_pixelhead(self) -> bool:
        """Resolve the decoder while supporting legacy configs that supply PixelHead weights."""
        return self.pixelhead_weights is not None if self.decoder is None else self.decoder == "pixelhead"

    @property
    def vae_srcnet_weights(self) -> str | None:
        return None if self.uses_pixelhead else self.srcnet_weights

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        if self.uses_pixelhead and self.model.family not in PIXELHEAD_PROFILES:
            raise ValueError("Restoration PixelHead is unsupported for this family")
        if self.uses_pixelhead and self.pixelhead_weights is None:
            raise ValueError("decoder='pixelhead' requires trained pixelhead_weights")
        if self.vae_srcnet_weights is not None and self.model.family != ModelFamily.Z_IMAGE:
            raise ValueError("VAE SRCnet restoration requires Z-Image")
        if self.reference_images and self.model.family != ModelFamily.MINIMAX_H3_IMAGE:
            raise ValueError("Restoration reference_images currently require MiniMax-H3-Image")
        if len(self.reference_images) > 16 or any(not path for path in self.reference_images):
            raise ValueError("H3-Image restoration supports up to 16 nonempty references")
        return self
