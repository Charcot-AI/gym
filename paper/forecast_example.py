"""Draw one public synthetic lab episode using the simulator's distribution."""

import json
import sys
from datetime import date
from itertools import accumulate
from pathlib import Path


def _render(task):
    resources = [entry["resource"] for entry in task["initial_state"]["entry"]]
    cutoff = next(
        date.fromisoformat(resource["actualPeriod"]["end"])
        for resource in resources
        if resource["resourceType"] == "Encounter"
    )
    observations = sorted(
        (
            (date.fromisoformat(resource["effectiveDateTime"]) - cutoff).days,
            resource["valueQuantity"]["value"],
        )
        for resource in resources
        if resource["resourceType"] == "Observation"
    )
    gold = task["gold"]
    # The simulator gives equal weight to the three values on each side of the event threshold.
    probability = gold["probability"]
    cumulative = tuple(accumulate([(1 - probability) / 3] * 3 + [probability / 3] * 3))
    quantiles = [
        next(value for value, mass in zip(gold["values"], cumulative, strict=True) if mass >= level)
        for level in (0.05, 0.25, 0.5, 0.75, 0.95)
    ]
    history = " ".join(f"({day},{value})" for day, value in observations)
    forecast = "".join(f"{{{value}}}" for value in quantiles)
    follow_up = gold["follow_up_day"]
    return (
        f"\\ForecastHistory{{{history}}}\n"
        f"\\ForecastIntervals{{{follow_up}}}{forecast}\n"
        f"\\ForecastObserved{{{follow_up}}}{{{gold['realized']}}}\n"
    )


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(_render(json.loads(source.read_text())), encoding="utf-8")
