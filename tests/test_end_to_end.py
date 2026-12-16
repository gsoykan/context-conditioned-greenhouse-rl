"""The command line end to end on shortened experiments: train, select, evaluate and screen."""

import json
import shutil
from importlib import resources
from pathlib import Path

import pytest
import yaml

from ccgrl.cli import main
from ccgrl.data import DATA_ENV
from ccgrl.protocol import load_weather
from ccgrl.records import load

# One seed, the cover only, one-day seasons and a few thousand steps: every stage runs, nothing is
# learnt. The packaged Bleiswijk trace stands in for every KNMI year.
SHORT = {
    "experiment": {
        "coefficients": ["heat_transfer_cover"],
        "per_step_episode_seeds": 2,
    },
    "training": {
        "seeds": [100],
        "total_timesteps": 600,
        "checkpoint_every": 300,
        "algo_kwargs": {"learning_starts": 200, "batch_size": 32, "buffer_size": 1000},
        "env": {"episode_days": 1.0},
    },
}


@pytest.fixture
def data(monkeypatch, tmp_path: Path) -> Path:
    trace = resources.files("lettuce_greenhouse_gym.data") / "outdoorWeatherWurGlas2014.csv"
    w = load_weather()
    (tmp_path / "data" / w.directory).mkdir(parents=True)
    with resources.as_file(trace) as source:
        for year in w.years:
            shutil.copy(source, tmp_path / "data" / w.directory / f"{w.source_name(year)}.csv")
    monkeypatch.setenv(DATA_ENV, str(tmp_path / "data"))
    return tmp_path


def test_train_select_and_evaluate_the_regime_experiment(data: Path, capsys):
    config = data / "short.yaml"
    config.write_text(yaml.safe_dump(SHORT))
    common = ["regime", "--config", str(config), "--runs-dir", str(data / "runs")]
    test = ["--role", "test", "--records-dir", str(data / "records")]
    assert main(["train", *common]) == 0
    out = capsys.readouterr().out
    assert out.count("selected") == 4
    selections = sorted((data / "runs").glob("*/selection.json"))
    assert len(selections) == 4

    records = data / "records"
    assert main(["evaluate", *common, *test]) == 0
    packed = load(records / "regime.test.jsonl.gz")
    # per-season policies: 12 training values x 2 years; per-step: 2 draw seeds x 2 years;
    # crossed: the 2 per-step policies at 12 values x 2 years
    assert len(packed) == 2 * 24 + 2 * 4 + 2 * 24
    assert {r.controller for r in packed} == {"blind", "conditioned"}
    assert {r.weather_source for r in packed} == {"knmi_344_2009", "knmi_344_2010"}
    assert all(r.metrics["n_steps"] == 48 for r in packed)
    crossed = [r for r in packed if r.regime != r.trained_under]
    assert len(crossed) == 48
    assert all(r.checkpoint in ("final", "300", "600") for r in packed)

    # a second evaluation, in worker processes, finds every season recorded and writes the same file
    first = (records / "regime.test.jsonl.gz").read_bytes()
    assert main(["evaluate", *common, *test, "--workers", "2"]) == 0
    assert (records / "regime.test.jsonl.gz").read_bytes() == first

    # a run directory trained with other settings is refused, not silently evaluated
    with pytest.raises(ValueError, match="other settings"):
        main(
            [
                "evaluate",
                *common,
                "--role",
                "test",
                "--records-dir",
                str(data / "other"),
                "--set",
                "training.total_timesteps=900",
            ]
        )


def test_identification_and_the_estimated_parameter_mpc(data: Path):
    config = data / "short.yaml"
    config.write_text(yaml.safe_dump({"training": SHORT["training"]}))
    runs = ["--config", str(config), "--runs-dir", str(data / "runs")]
    test = ["--role", "test", "--records-dir", str(data / "records")]
    shorter = [
        "--set",
        "experiment.estimation=[{coefficient: heat_transfer_cover, windows: [4],"
        " evaluation_sets: [in_distribution, upper_tail]}]",
    ]
    assert main(["train", "identification", *runs, *shorter]) == 0
    assert main(["evaluate", "identification", *runs, *shorter, *test]) == 0
    packed = load(data / "records" / "identification.test.jsonl.gz")
    # 12 training values and 4 upper-tail values x 2 years, for blind, conditioned and the
    # conditioned policy with a clean and a noisy estimate
    assert len(packed) == 4 * 32
    estimated = [r for r in packed if r.controller == "estimated"]
    assert len(estimated) == 64
    assert {r.settings["sensor_sd"].get("indoor_temp", 0.0) for r in estimated} == {0.0, 0.1}
    assert all(r.settings["window"] == 4 for r in estimated)
    assert all(0.0 <= r.metrics["id_error_settled"] < 0.05 for r in estimated)

    mpc = [
        "--set",
        "experiment.evaluation_sets=[upper_tail]",
        "--set",
        "experiment.horizon=3",
        "--set",
        "experiment.window=4",
    ]
    assert main(["evaluate", "policy_vs_mpc", *runs, *mpc, *test]) == 0
    packed = load(data / "records" / "policy_vs_mpc.test.jsonl.gz")
    assert len(packed) == 8
    assert {r.controller for r in packed} == {"estimated_mpc"}
    assert all(r.seed is None and r.settings["horizon"] == 3 for r in packed)
    assert all(r.settings["sensor_sd"] == {"indoor_temp": 0.1} for r in packed)
    assert all("id_error_settled" in r.metrics for r in packed)


def test_the_screens_of_one_coefficient(tmp_path: Path):
    output = tmp_path / "screens.json"
    shorter = [
        "--set",
        "experiment.coefficients=[{name: cap_co2}]",
        "--set",
        "experiment.screens.weather={source: bleiswijk_2014, start_day: 39.0, days: 0.5}",
        "--set",
        "experiment.screens.representative_states=2",
    ]
    assert main(["screen", *shorter, "--output", str(output)]) == 0
    written = json.loads(output.read_text())
    assert written["settings"]["weather"]["days"] == 0.5
    (result,) = written["results"]
    assert result["coefficient"] == "cap_co2"
    assert result["value"] == 4.1
    assert result["predicted"] == (result["mismatch_loss"] >= 0.05)
    assert result["control_shift"] >= 0.0
    assert result["decision_regret"] >= 0.0
