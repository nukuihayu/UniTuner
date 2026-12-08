"""Strict immutable Trainer two-stage degradation parameters."""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _scale_range(value: tuple[float, float]) -> tuple[float, float]:
    if not 1 <= value[0] <= value[1] <= 16:
        raise ValueError("Scale range must be ordered within [1,16]")
    return value


type Scale = Annotated[float, Field(ge=1, le=16)] | Annotated[tuple[float, float], AfterValidator(_scale_range)]


class DegradationConfig(BaseModel, frozen=True):
    """OMGSR 1024 degradation with fixed or uniformly sampled delivery scale."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    enabled: bool = False
    scale: Scale = 8.0
