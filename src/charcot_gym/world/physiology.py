"""Sample bounded synthetic measurements from activity configuration."""

from datetime import datetime
from random import Random
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from charcot_gym.world.terminology import Coding

UCUM = "http://unitsofmeasure.org"
_FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class Quantity(BaseModel):
    """A configured measurement endpoint in UCUM."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: _FiniteNumber
    system: Literal["http://unitsofmeasure.org"]
    code: str = Field(min_length=1)
    unit: str = Field(min_length=1)


class QuantityRange(BaseModel):
    """A closed range for a synthetic uniform sample."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    low: Quantity
    high: Quantity

    @model_validator(mode="after")
    def _compatible_bounds(self) -> Self:
        if self.low.code != self.high.code or self.low.unit != self.high.unit:
            raise ValueError("Sample bounds must share a UCUM unit")
        if self.low.value > self.high.value:
            raise ValueError("Sample bounds are reversed")
        return self


class QuantitySample(BaseModel):
    """Configuration for the registered quantity-sampling activity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    coding: Coding
    bounds: QuantityRange

    def observe(self, *, at: datetime, rng: Random) -> dict[str, Any]:
        """Sample a physiological Observation before resolving world references."""
        low, high = self.bounds.low, self.bounds.high
        weight = rng.random()
        value = min(
            high.value, max(low.value, round(low.value * (1 - weight) + high.value * weight, 6))
        )
        return {
            "resourceType": "Observation",
            "status": "final",
            "code": {"coding": [self.coding.model_dump(exclude_none=True)]},
            "effectiveDateTime": at.isoformat(),
            "valueQuantity": low.model_dump() | {"value": value},
        }
