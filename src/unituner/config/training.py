"""Assemble immutable training configuration and validate cross-component contracts."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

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

    @field_validator("losses")
    @classmethod
    def pixel_objectives(
        cls, weights: RestorationLossWeights | None, info: ValidationInfo
    ) -> RestorationLossWeights | None:
        method = info.data.get("method")
        if weights is None or not method or not method.restoration or method.restoration.decoder != "pixelhead":
            return weights
        for key in ("gan", "lrr"):
            if key in weights.model_fields_set and getattr(weights, key):
                raise ValueError(f"PixelHead does not support losses.{key}")
        return weights.model_copy(update={"gan": 0.0, "lrr": 0.0})

    @property
    def uses_musubi_flux_sampling(self) -> bool:
        """Select the native training policy for FLUX.1 and FLUX.2 flow matching."""
        return self.method.kind == "flow-matching" and self.model.family in (ModelFamily.FLUX, ModelFamily.FLUX2)

    @model_validator(mode="after")
    def validate_combinations(self) -> Self:
        """Validate run policy once, then attach group names to dataset errors."""
        if self.method.kind == "restoration" and len({group.resolution for group in self.dataset.groups.values()}) != 1:
            raise ConfigRuleError(
                "dataset.groups",
                "Restoration data groups must share one calibrated resolution",
                "Set every restoration group to the same resolution used for calibration.",
            )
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
