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
from unituner.models.components.pixelhead_profiles import PIXELHEAD_FAMILIES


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
    def uses_musubi_flux_sampling(self) -> bool:
        """Select the native training policy for FLUX.1 and FLUX.2 flow matching."""
        return self.method.kind == "flow-matching" and self.model.family in (ModelFamily.FLUX, ModelFamily.FLUX2)

    @model_validator(mode="after")
    def validate_combinations(self) -> Self:
        """Validate run policy once, then attach group names to dataset errors."""
        if self.model.family == ModelFamily.SRCNET:
            raise ValueError("model.family='srcnet' is supported only by restore")
        if self.method.kind == "restoration" and len({group.resolution for group in self.dataset.groups.values()}) != 1:
            raise ConfigRuleError(
                "dataset.groups",
                "Restoration data groups must share one calibrated resolution",
                "Set every restoration group to the same resolution used for calibration.",
            )
        if self.method.restoration is not None and self.method.restoration.uses_pixelhead:
            if self.model.family not in PIXELHEAD_FAMILIES:
                raise ValueError("Restoration PixelHead is unsupported for this family")
            if self.train.adapter is None and (self.train.include_layers or self.train.exclude_layers):
                raise ValueError("PixelHead DiT layer selection requires a training adapter")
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
