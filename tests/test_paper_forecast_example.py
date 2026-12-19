import subprocess
import sys
from pathlib import Path


def test_forecast_example_uses_public_synthetic_history_and_outcome(tmp_path):
    root = Path(__file__).resolve().parents[1]
    task = (
        root / "src/charcot_gym/tasks/clinical_uncertainty/clinical-uncertainty-public-v2-017.json"
    )
    output = tmp_path / "forecast-example.tex"
    subprocess.run(
        [sys.executable, str(root / "paper/forecast_example.py"), str(task), str(output)],
        check=True,
    )
    history, intervals, observed = output.read_text(encoding="utf-8").splitlines()
    assert history == (
        r"\ForecastHistory{(-150,6.9) (-120,6.9) (-90,6.8) (-60,6.8) (-30,6.7) (0,6.7)}"
    )
    assert intervals == r"\ForecastIntervals{86}{6.4}{6.6}{6.8}{7.2}{7.6}"
    assert observed == r"\ForecastObserved{86}{7.2}"
