"""Assemble immutable training configuration and validate cross-component contracts."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from unituner.config.cache import CacheOptions
from unituner.config.datasets import DataConfig
from unituner.config.diagnostics import ConfigRuleError
from unituner.config.execution import ExecutionConfig
from unituner.config.model import ModelConfig as ModelConfig
from unituner.config.output import OutputConfig as OutputConfig
from unituner.config.previews import PreviewConfig
from unituner.config.restoration import MethodConfig, RestorationLossWeights
from unituner.config.runtime import RuntimeConfig
from unituner.config.train import TrainConfig as TrainConfig
from unituner.config.training_validation import (
    validate_training_dataset,
    validate_training_policy,
    validate_training_preview,
)
from unituner.config.wan_experts import WanExpertTrainingConfig
from unituner.models.catalog import ModelFamily
from unituner.models.components.pixelhead_profiles import PIXELHEAD_PROFILES


class TrainingConfig(BaseModel):
    """Own immutable user choices validated once at the input boundary."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    model: ModelConfig
    dataset: DataConfig
    cache: CacheOptions = Field(default_factory=CacheOptions)
    train: TrainConfig = Field(default_factory=TrainConfig)
    method: MethodConfig = Field(default_factory=MethodConfig)
    losses: RestorationLossWeights | None = None
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    preview: PreviewConfig | None = None
    wan_experts: WanExpertTrainingConfig | None = None

    @property
    def uses_vae_srcnet(self) -> bool:
        options = self.method.restoration
        return (
            options is not None
            and not options.uses_pixelhead
            and self.model.family == ModelFamily.Z_IMAGE
            and (options.srcnet is True or (options.srcnet is None and options.decoder == "vae"))
        )

    @model_validator(mode="after")
    def validate_combinations(self) -> Self:
        """Validate run policy once, then attach group names to dataset errors."""
        if self.method.kind == "restoration" and len({group.resolution for group in self.dataset.groups.values()}) != 1:
            raise ConfigRuleError(
                "dataset.groups",
                "Restoration data groups must share one calibrated resolution",
                "Set every restoration group to the same resolution used for calibration.",
            )
        if self.method.restoration is not None and self.method.restoration.uses_pixelhead:
            if self.model.family not in PIXELHEAD_PROFILES:
                raise ValueError("Restoration PixelHead is unsupported for this family")
            if self.method.restoration.pixelhead_profile == "legacy" and self.model.family != ModelFamily.Z_IMAGE:
                raise ValueError("Legacy PixelHead requires Z-Image")
            if self.train.adapter is None and (self.train.include_layers or self.train.exclude_layers):
                raise ValueError("PixelHead DiT layer selection requires a training adapter")
        if self.method.restoration is not None and self.method.restoration.srcnet is True and not self.uses_vae_srcnet:
            raise ValueError("srcnet=true selects the Z-Image VAE branch refiner")
        if self.uses_vae_srcnet and any(
            w % 8 or h % 8 for w, h in (group.resolution for group in self.dataset.groups.values())
        ):
            raise ValueError("VAE SRCnet restoration requires resolutions divisible by 8")
        validate_training_policy(self)
        validate_training_preview(self)
        for name, dataset in self.dataset.groups.items():
            try:
                validate_training_dataset(self, dataset)
            except ValueError as error:
                field = f"dataset.groups.{name}"
                hint = "Check this data group against the selected model family, variant and method."
                if isinstance(error, ConfigRuleError):
                    field += f".{error.field}" if error.field else ""
                    hint = error.hint
                raise ConfigRuleError(field, str(error), hint) from None
        return self
