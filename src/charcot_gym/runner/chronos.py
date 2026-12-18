"""CPU inference from a verified, pre-staged Chronos checkpoint."""

import hashlib
import json
from collections.abc import Sequence
from importlib import import_module
from math import isfinite
from pathlib import Path
from typing import Any

PINS = json.loads(Path(__file__).with_name("chronos_weights.json").read_text(encoding="utf-8"))
WEEKS = 13


class Chronos:
    """Load local safetensors and forecast weekly marginal quantiles."""

    def __init__(self, weights: Path, size: str) -> None:
        pin = PINS[size]
        self.revision: str = pin["revision"]
        for name, expected in pin["files"].items():
            path = weights / name
            if not path.is_file():
                raise ValueError(f"Missing pinned Chronos weights: {path}")
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError(f"Wrong SHA-256 for Chronos checkpoint file: {path}")
        try:
            self._torch = import_module("torch")
            pipeline = import_module("chronos").Chronos3Pipeline
        except ImportError as error:
            raise ValueError(
                "Chronos requires the chronos extra; install charcot-gym[chronos]."
            ) from error
        self._pipeline = pipeline.from_pretrained(
            str(weights.resolve()), device_map="cpu", local_files_only=True, use_safetensors=True
        )

    def quantiles(self, grids: Sequence[Sequence[float]]) -> list[list[list[float]]]:
        """Forecast 100 equiprobable quantile representatives per future week."""
        quantiles, _ = self._pipeline.predict_quantiles(
            [self._torch.tensor(series, dtype=self._torch.float32) for series in grids],
            prediction_length=WEEKS,
            quantile_levels=[(i + 0.5) / 100 for i in range(100)],
            batch_size=len(grids),
            cross_learning=False,
            nan_context_fallback=None,
        )
        return [_finite_weekly(item[0].tolist()) for item in quantiles]


def _finite_weekly(rows: list[list[Any]]) -> list[list[float]]:
    if len(rows) != WEEKS or any(
        len(row) != 100 or not all(isfinite(value) for value in row) for row in rows
    ):
        raise ValueError("Chronos returned an invalid weekly forecast.")
    return rows
