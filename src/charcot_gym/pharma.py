"""Answer contracts for synthetic study forecasts."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

FAMILY = "pharma_uncertainty"
READ_TOOL = "read_study_table"
EFFECT_LIMIT = 100
Count = Annotated[int, Field(strict=True, ge=0, le=1_000_000_000)]
Effect = Annotated[float, Field(strict=True, ge=-EFFECT_LIMIT, le=EFFECT_LIMIT)]


class EffectForecast(BaseModel):
    """An estimated effect and its confidence interval in symptom score points."""

    model_config = ConfigDict(extra="forbid")

    estimate: Effect
    lower: Effect
    upper: Effect

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.lower <= self.estimate <= self.upper:
            raise ValueError("The estimate must be inside the interval.")
        return self


class CountInterval(BaseModel):
    """A prediction interval over whole counts or months."""

    model_config = ConfigDict(extra="forbid")

    lower: Count
    upper: Count

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.lower > self.upper:
            raise ValueError("lower must not exceed upper")
        return self


class FeasibilityForecast(BaseModel):
    """Prediction intervals for the eligible total and time to target."""

    model_config = ConfigDict(extra="forbid")

    eligible: CountInterval
    month_to_target: CountInterval
