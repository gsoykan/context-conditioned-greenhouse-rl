import gzip
import json
from pathlib import Path

import pytest
from lettuce_greenhouse_gym import (
    EnvConfig,
    FixedWeatherSampler,
    LettuceGreenhouseEnv,
    WeatherScenario,
)
from lettuce_greenhouse_gym.baselines import GrowerHeuristic, run_episode

from ccgrl.records import SCHEMA, EvaluationRecord, load, pack


@pytest.fixture(scope="module")
def season():
    env = LettuceGreenhouseEnv(
        EnvConfig(episode_days=1.0),
        weather_sampler=FixedWeatherSampler(WeatherScenario("bleiswijk_2014", 39.0)),
    )
    return run_episode(env, GrowerHeuristic(), seed=0), env.config


def _record(
    season, run_id: str = "regime.conditioned.s100.bleiswijk_2014", *, band_sides: bool = False
) -> EvaluationRecord:
    log, config = season
    return EvaluationRecord.from_log(
        log,
        config,
        band_sides=band_sides,
        run_id=run_id,
        experiment="regime",
        controller="conditioned",
        seed=100,
        coefficient="heat_transfer_cover",
        regime="per_season",
        trained_under="per_season",
        evaluation_set="in_distribution",
        test_value=6.1,
    )


def test_a_record_carries_the_season_metrics_and_no_local_paths(season):
    record = _record(season)
    assert record.weather_source == "bleiswijk_2014"
    assert record.start_day == 39.0
    m = record.metrics
    assert m["profit"] == pytest.approx(m["revenue"] - m["energy_cost"] - m["co2_cost"])
    assert m["n_steps"] == 48
    assert set(m["bands"]) == {"co2_ppm", "indoor_temp", "rh"}
    assert "cwd" not in record.build
    assert "argv" not in record.build
    assert str(Path.home()) not in json.dumps(record.to_dict())


def test_a_record_round_trips_through_a_file_and_is_never_overwritten(season, tmp_path: Path):
    record = _record(season)
    record.write(tmp_path)
    assert load(tmp_path) == [record]
    with pytest.raises(FileExistsError, match="share"):
        record.write(tmp_path)


def test_packed_records_are_sorted_reproducible_and_load_back(season, tmp_path: Path):
    records = [_record(season, f"r{i}") for i in (2, 0, 1)]
    first = pack(records, tmp_path / "a.jsonl.gz")
    second = pack(reversed(records), tmp_path / "b.jsonl.gz")
    assert first.read_bytes() == second.read_bytes()
    loaded = load(first)
    assert [r.run_id for r in loaded] == ["r0", "r1", "r2"]
    with gzip.open(first, "rt") as f:
        assert all(json.loads(line)["schema"] == SCHEMA for line in f)


def test_duplicate_ids_unknown_fields_and_bad_values_are_refused(season, tmp_path: Path):
    record = _record(season)
    with pytest.raises(ValueError, match="duplicate run ids"):
        pack([record, record], tmp_path / "dupes.jsonl.gz")
    data = record.to_dict()
    with pytest.raises(ValueError, match="unknown record fields"):
        EvaluationRecord.from_dict({**data, "split": "seen"})
    with pytest.raises(ValueError, match="schema"):
        EvaluationRecord.from_dict({**data, "schema": SCHEMA + 1})
    with pytest.raises(ValueError, match="regime"):
        EvaluationRecord.from_dict({**data, "regime": "per_day"})


def test_the_hours_below_and_above_a_band_add_up_to_the_hours_outside(season):
    assert all("hours_below" not in band for band in _record(season).metrics["bands"].values())
    for band in _record(season, band_sides=True).metrics["bands"].values():
        assert band["hours_below"] + band["hours_above"] == band["hours_outside"]
        assert band["mean_depth_below"] >= 0.0
        assert band["mean_depth_above"] >= 0.0


def test_controller_settings_round_trip(season, tmp_path: Path):
    from dataclasses import replace

    settings = {"window": 24, "sensor_sd": {"indoor_temp": 0.1}}
    record = replace(_record(season), controller="estimated", settings=settings)
    record.write(tmp_path)
    assert load(tmp_path) == [record]
    assert load(tmp_path)[0].settings == settings
