"""CPU inference from a verified, pre-staged Timestral checkpoint."""

import hashlib
import json
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path

from charcot_gym.runner.chronos import WEEKS

PINS = json.loads(Path(__file__).with_name("timestral_weights.json").read_text(encoding="utf-8"))


class Timestral:
    """Load local safetensors and forecast weekly marginal quantiles."""

    def __init__(self, weights: Path, size: str) -> None:
        if size not in PINS:
            raise ValueError(f"Unknown Timestral size: {size}")
        pin = PINS[size]
        self.revision: str = pin["revision"]
        for name, expected in pin["files"].items():
            path = weights / name
            if not path.is_file():
                raise ValueError(f"Missing pinned Timestral weights: {path}")
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError(f"Wrong SHA-256 for Timestral checkpoint file: {path}")
        try:
            self._np = import_module("numpy")
            forecaster = import_module("timestral").TimestralForecaster
        except ImportError as error:
            raise ValueError(
                "Timestral requires the timestral extra; install charcot-gym[timestral]."
            ) from error
        self._model = forecaster.from_pretrained(
            weights.resolve(), device="cpu", revision=self.revision, local_files_only=True
        )

    def quantiles(self, grids: Sequence[Sequence[float]]) -> list[list[list[float]]]:
        """Interpolate native knots onto the common 100-point probability grid."""
        np = self._np
        padded = np.full((len(grids), max(map(len, grids))), np.nan, dtype=np.float32)
        for index, grid in enumerate(grids):
            padded[index, -len(grid) :] = grid
        forecast = self._model.forecast(padded, prediction_length=WEEKS)
        values = np.asarray(forecast.quantiles)
        levels = np.asarray(forecast.quantile_levels)
        if (
            values.shape != (len(grids), 1, WEEKS, 21)
            or levels.shape != (21,)
            or not np.all(np.diff(levels) > 0)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Timestral returned an invalid weekly forecast.")
        grid = (np.arange(100) + 0.5) / 100
        return [[np.interp(grid, levels, row).tolist() for row in batch[0]] for batch in values]
