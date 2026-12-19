"""Optional CPU inference with the public EpICL checkpoint."""

from collections.abc import Mapping, Sequence
from importlib import import_module
from importlib.util import find_spec
from math import ceil, isfinite
from threading import Lock
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from charcot_gym.surfaces.tool_spec import ToolSpec, context_only
from charcot_gym.uncertainty import ALPHA

POSTERIOR_TOOL = "epicl_joint_posterior"
_LOCK = Lock()
_SEED = 0
_MAX_QUERY = 16
_MAX_FEATURES = 8
_MAX_CONTEXT = 256
_MAX_SAMPLES = 32


def require_epicl() -> None:
    """Reject an EpICL run if the optional package is not installed."""
    if find_spec("epicl") is None:
        raise ValueError("EpICL requires the epicl extra; install charcot-gym[epicl].")


def joint_draws(
    features: Sequence[Sequence[float]],
    labels: Sequence[float],
    query: Sequence[Sequence[float]],
    *,
    count: int,
    noise: bool = True,
) -> list[list[float]]:
    """Return deterministic joint draws in draw-major order."""
    require_epicl()
    regressor = import_module("epicl").EpICLRegressor

    # EpICL temporarily changes PyTorch's process-wide thread count.
    with _LOCK:
        model = regressor(size="small", n_estimators=1, device="cpu", random_state=_SEED, n_jobs=1)
        model.fit(features, labels)
        draws: list[list[float]] = model.sample_joint(
            query,
            n_samples=count,
            noise=noise,
            random_state=_SEED,
        ).tolist()
    if not all(isfinite(value) for row in draws for value in row):
        raise ValueError("EpICL returned a non-finite draw.")
    return draws


def central_interval(values: Sequence[float], coverage: float = 1 - ALPHA) -> dict[str, float]:
    """Compute a central interval from empirical quantiles."""
    ordered = sorted(values)
    tail = (1 - coverage) / 2
    return {
        side: ordered[max(0, ceil(len(ordered) * level) - 1)]
        for side, level in (("lower", tail), ("upper", 1 - tail))
    }


_Row = Annotated[list[FiniteFloat], Field(min_length=1, max_length=_MAX_FEATURES)]
_Index = Annotated[int, Field(strict=True, ge=0, lt=_MAX_QUERY)]
_Group = Annotated[list[_Index], Field(min_length=1, max_length=_MAX_QUERY)]


class _PosteriorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: Annotated[list[_Row], Field(min_length=2, max_length=_MAX_CONTEXT)]
    labels: Annotated[list[FiniteFloat], Field(min_length=2, max_length=_MAX_CONTEXT)]
    query: Annotated[list[_Row], Field(min_length=1, max_length=_MAX_QUERY)]
    sums: Annotated[list[_Group], Field(max_length=_MAX_QUERY)] = Field(default_factory=list)
    differences: Annotated[list[tuple[_Index, _Index]], Field(max_length=_MAX_QUERY)] = Field(
        default_factory=list
    )
    coverage: Annotated[float, Field(gt=0, lt=1)] = 1 - ALPHA
    samples: Annotated[int, Field(strict=True, ge=0, le=_MAX_SAMPLES)] = 0
    noise: bool = True

    @model_validator(mode="after")
    def _match_dimensions(self) -> Self:
        width = len(self.features[0])
        if len(self.features) != len(self.labels) or any(
            len(row) != width for row in (*self.features, *self.query)
        ):
            raise ValueError("Provide one label per context row and the same columns in all rows.")
        if any(i >= len(self.query) for group in (*self.sums, *self.differences) for i in group):
            raise ValueError("Aggregate indices must refer to zero-based query rows.")
        return self


def _posterior(_environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> dict[str, Any]:
    req = _PosteriorRequest.model_validate(arguments)
    draws = joint_draws(req.features, req.labels, req.query, count=1024, noise=req.noise)

    def summarize(values: Sequence[float]) -> dict[str, Any]:
        result: dict[str, Any] = central_interval(values, req.coverage)
        if req.samples:
            result["samples"] = list(values[: req.samples])
        return result

    return {
        "rows": [summarize(values) for values in zip(*draws, strict=True)],
        "sums": [summarize([sum(row[i] for i in group) for row in draws]) for group in req.sums],
        "differences": [
            summarize([row[left] - row[right] for row in draws]) for left, right in req.differences
        ],
    }


EPICL_POSTERIOR = ToolSpec(
    POSTERIOR_TOOL,
    "Condition EpICL on your observed numeric features and labels. Return central intervals and "
    "optionally aligned draws for query rows, sums over zero-based query indices, and differences "
    "left minus right. Set noise=false for uncertainty on the mean rather than new outcomes.",
    _PosteriorRequest.model_json_schema(),
    context_only,
    environment_handler=_posterior,
)
