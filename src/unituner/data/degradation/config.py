"""Strict immutable Trainer two-stage degradation parameters."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def _range(value: tuple[float, float]) -> tuple[float, float]:
    if value[0] < 0 or value[0] > value[1]:
        raise ValueError("Expected a nonnegative ordered range")
    return value


def _scale_range(value: tuple[float, float]) -> tuple[float, float]:
    if not 1 <= value[0] <= value[1] <= 16:
        raise ValueError("Scale range must be ordered within [1,16]")
    return value


def _probabilities(value: tuple[float, ...]) -> tuple[float, ...]:
    if min(value) < 0 or abs(sum(value) - 1) > 1e-12:
        raise ValueError("Probabilities must be nonnegative and sum to one")
    return value


type Range = Annotated[tuple[float, float], AfterValidator(_range)]
type Scale = Annotated[float, Field(ge=1, le=16)] | Annotated[tuple[float, float], AfterValidator(_scale_range)]
type Probabilities = Annotated[tuple[float, float, float], AfterValidator(_probabilities)]
type CodecProbabilities = Annotated[tuple[float, float], AfterValidator(_probabilities)]
type Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class DistributionConfig(BaseModel, frozen=True):
    """Reject NaN, infinity and parameters outside the degradation schema."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)


class BlurConfig(DistributionConfig, frozen=True):
    """OMGSR mixed Gaussian/generalized-Gaussian/plateau kernels."""

    sigma: Range = (0.2, 2.2)
    probabilities: Annotated[tuple[float, float, float, float, float, float], AfterValidator(_probabilities)] = (
        0.50,
        0.25,
        0.10,
        0.05,
        0.07,
        0.03,
    )
    generalized_beta: Range = (0.5, 4.0)
    plateau_beta: Range = (1.0, 2.0)

    @model_validator(mode="after")
    def validate_positive(self) -> Self:
        if min(self.sigma) <= 0 or not 0 < self.generalized_beta[0] <= 1 <= self.generalized_beta[1]:
            raise ValueError("Blur sigma must be positive and generalized beta must bracket one")
        if not 0 < self.plateau_beta[0] <= 1 <= self.plateau_beta[1]:
            raise ValueError("Plateau beta must be positive and bracket one")
        return self


class NoiseConfig(DistributionConfig, frozen=True):
    """Exactly one Gaussian, Poisson or camera-ISO draw per stage."""

    gaussian_probability: Probability = 0.30
    iso_probability: Probability = 0.50
    gaussian_sigma: Range = (1.0, 15.0)
    poisson_scale: Range = (0.05, 2.0)
    iso_shot_noise: Range = (0.00002, 0.0025)
    iso_read_noise: Range = (0.000005, 0.0009)
    iso_color_gain: Range = (0.92, 1.15)
    iso_strong_probability: Probability = 0.10
    iso_strong_scale: Annotated[float, Field(ge=1, le=8)] = 1.5
    gray_probability: Probability = 0.40

    @model_validator(mode="after")
    def validate_noise_probabilities(self) -> Self:
        if self.gaussian_probability + self.iso_probability > 1:
            raise ValueError("Gaussian and ISO probabilities must sum to at most one")
        return self


class CompressionConfig(DistributionConfig, frozen=True):
    """Probabilities and encoder parameters for JPEG and WebP."""

    codec_probabilities: CodecProbabilities = (0.75, 0.25)
    jpeg_quality: Range = (60.0, 95.0)
    webp_quality: Range = (50.0, 95.0)

    @model_validator(mode="after")
    def validate_quality(self) -> Self:
        if any(not 0 < bounds[0] <= bounds[1] <= 100 for bounds in (self.jpeg_quality, self.webp_quality)):
            raise ValueError("Compression quality bounds must lie within (0,100]")
        return self


class StageConfig(DistributionConfig, frozen=True):
    """First Trainer degradation stage."""

    blur: BlurConfig = Field(default_factory=BlurConfig)
    sinc_probability: Probability = 0.15
    resize_probabilities: Probabilities = (0.20, 0.70, 0.10)
    resize_range: Range = (0.5, 1.5)
    random_order_probability: Probability = 0.8
    noise: NoiseConfig = Field(default_factory=NoiseConfig)
    compression: CompressionConfig = Field(default_factory=CompressionConfig)

    @model_validator(mode="after")
    def validate_resize(self) -> Self:
        if not 0 < self.resize_range[0] <= 1 <= self.resize_range[1]:
            raise ValueError("Resize range must be positive and bracket one")
        return self


class SecondNoiseConfig(NoiseConfig, frozen=True):
    gaussian_probability: Probability = 0.25
    iso_probability: Probability = 0.60
    gaussian_sigma: Range = (1.0, 12.0)
    poisson_scale: Range = (0.05, 1.0)
    iso_shot_noise: Range = (0.00002, 0.0016)
    iso_read_noise: Range = (0.000005, 0.00065)
    iso_color_gain: Range = (0.9, 1.2)


class SecondCompressionConfig(CompressionConfig, frozen=True):
    codec_probabilities: CodecProbabilities = (0.70, 0.30)
    jpeg_quality: Range = (60.0, 100.0)
    webp_quality: Range = (45.0, 95.0)


class SecondBlurConfig(BlurConfig, frozen=True):
    sigma: Range = (0.2, 1.0)


class SecondStageConfig(StageConfig, frozen=True):
    """Second Trainer degradation stage."""

    blur: SecondBlurConfig = Field(default_factory=SecondBlurConfig)
    blur_probability: Probability = 0.35
    resize_probabilities: Probabilities = (0.25, 0.45, 0.30)
    resize_range: Range = (0.8, 1.2)
    random_order_probability: Probability = 0.9
    noise: SecondNoiseConfig = Field(default_factory=SecondNoiseConfig)
    compression: SecondCompressionConfig = Field(default_factory=SecondCompressionConfig)


class BSRGANPlusConfig(DistributionConfig, frozen=True):
    """KAIR-style operation mixing and optional per-stage noise."""

    global_shuffle_probability: Probability = 0.5
    poisson_probability: Probability = 0.1
    speckle_probability: Probability = 0.1
    isp_probability: Probability = 0.1


class ExtremeDegradationConfig(DistributionConfig, frozen=True):
    """Two centered downsampling passes with BSRGAN-inspired order and noise."""

    probability: Probability = 0.15
    scale: Annotated[int, Field(ge=2, le=16)] = 16
    secondary_scale: Annotated[int, Field(ge=2, le=16)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    intermediate_scale: Annotated[int, Field(ge=1, le=16)] = 4
    shuffle_probability: Probability = 0.75
    plus: BSRGANPlusConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    blur_sigma: Range = (0.2, 2.5)
    gaussian_sigma: Range = (1.0, 12.0)
    rgb_correlation: Annotated[tuple[float, float], AfterValidator(_range)] = (0.2, 0.8)
    jpeg_quality: Range = (40.0, 95.0)
    resize_mode: Literal["area", "bicubic"] = "area"

    @model_validator(mode="after")
    def validate_parameters(self) -> Self:
        if self.intermediate_scale >= self.scale:
            raise ValueError("Intermediate scale must be smaller than the delivery scale")
        if self.secondary_scale is not None and self.intermediate_scale >= self.secondary_scale:
            raise ValueError("Intermediate scale must be smaller than the secondary delivery scale")
        if not 0 < self.blur_sigma[0] <= self.blur_sigma[1] <= 10:
            raise ValueError("Blur sigma must lie within (0,10]")
        if self.rgb_correlation[1] > 1:
            raise ValueError("RGB correlation must lie in [0,1]")
        if not 1 <= self.jpeg_quality[0] <= self.jpeg_quality[1] <= 100:
            raise ValueError("JPEG quality must lie within [1,100]")
        return self


class DegradationConfig(DistributionConfig, frozen=True):
    """Trainer degradation with a fixed or continuously sampled scale."""

    enabled: bool = False
    scale: Scale = 4.0
    recipe: Literal["omgsr_sr_8x"] | None = Field(default=None, exclude_if=lambda value: value is None)
    upstream_rotation: bool = Field(default=False, exclude_if=lambda value: not value)
    extreme: ExtremeDegradationConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    first: StageConfig = Field(default_factory=StageConfig)
    second: SecondStageConfig = Field(default_factory=SecondStageConfig)
    final_sinc_probability: Probability = 0.8
    omgsr_final_sinc: bool = Field(
        default=False,
        exclude_if=lambda value: not value,
        description="Match OMGSR's final sinc response on the aligned image at the configured degradation scale",
    )
    post_alignment_isp_probability: Probability = Field(
        default=0.1, description="Apply linear camera noise after alignment in the Trainer two-stage recipe"
    )
    gray_probability: Probability = 0.0
    color_jitter_probability: Probability = 0.0
    brightness: Range = (0.5, 1.5)
    contrast: Range = (0.5, 1.5)
    saturation: Range = (0.0, 1.5)
    hue: tuple[float, float] = (-0.1, 0.1)

    @model_validator(mode="after")
    def validate_hue(self) -> Self:
        if self.recipe and (self.upstream_rotation or self.extreme is not None):
            raise ValueError("omgsr_sr_8x cannot be combined with rotation or extreme degradation")
        if not -0.5 <= self.hue[0] <= self.hue[1] <= 0.5:
            raise ValueError("Hue range must be ordered within [-0.5,0.5]")
        return self
