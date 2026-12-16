from collections import Counter
from pathlib import Path

import pytest
import yaml

from ccgrl import experiments
from ccgrl.cli import main
from ccgrl.evaluation import ControllerEvaluation, Estimation, PolicyEvaluation
from ccgrl.training import PolicyRun

# Seasons per experiment on the validation and the test years: the paper's design.
SEASONS = {  # on the validation and the test years; only the screen is evaluated on both
    "regime": (0, 2400),
    "inferred_context": (0, 2046),
    "screen": (3360, 3360),
    "identification": (0, 5160),
    "policy_vs_mpc": (0, 40),
    "two_coefficients": (0, 5760),
}


def test_the_regime_experiment_trains_eighty_policies():
    e = experiments.get("regime")
    runs = e.runs()
    assert len(runs) == 80
    assert len({r.name for r in runs}) == 80
    assert Counter(r.coefficients[0] for r in runs) == {
        "heat_transfer_cover": 40,
        "rad_heat_load": 40,
    }
    assert {r.policy for r in runs} == {"blind", "conditioned"}


def test_the_regime_evaluations_the_crossed_ones_and_the_band_sides():
    e = experiments.get("regime")
    assert e.roles == ("test",)
    test = e.evaluations("test")
    crossed = [ev for ev in test if ev.regime != ev.run.regime]
    assert len(test) == 100
    assert len(crossed) == 20
    assert all(ev.run.regime == "per_step" and ev.regime == "per_season" for ev in crossed)
    assert all(ev.run.coefficients == ("heat_transfer_cover",) for ev in crossed)
    sides = [ev for ev in test if ev.band_sides]
    assert len(sides) == 20
    assert all(ev.run.coefficients == ("heat_transfer_cover",) for ev in sides)
    assert all(ev.regime == ev.run.regime == "per_season" for ev in sides)


def test_an_experiment_is_evaluated_only_on_its_weather_years(capsys):
    assert main(["evaluate", "regime", "--role", "validation"]) == 2
    assert "test years only" in capsys.readouterr().err


def test_season_counts_and_run_ids_of_one_policy():
    run = PolicyRun.single("heat_transfer_cover", "per_step", "conditioned", 100)
    own = PolicyEvaluation(run, "per_step", episode_seeds=12)
    crossed = PolicyEvaluation(run, "per_season")
    assert len(list(own.seasons("validation"))) == 24  # 12 draw seeds x 2 years
    assert len(list(own.seasons("test"))) == 24
    assert len(list(crossed.seasons("test"))) == 24  # 12 training values x 2 years
    ids = [own.run_id(s) for s in own.seasons("test")] + [
        crossed.run_id(s) for s in crossed.seasons("test")
    ]
    assert len(set(ids)) == len(ids)
    assert ids[0] == "heat_transfer_cover_per_step_conditioned_s100.knmi_344_2009.draws0"
    assert ids[-1].startswith(
        "heat_transfer_cover_per_step_conditioned_s100.under_per_season.knmi_344_2010.v"
    )
    with pytest.raises(ValueError, match="training values only"):
        PolicyEvaluation(run, "per_step", ("upper_tail",))


def test_configuration_precedence_and_strict_keys(tmp_path: Path):
    file = tmp_path / "short.yaml"
    file.write_text(
        yaml.safe_dump({"training": {"total_timesteps": 4000, "checkpoint_every": 2000}})
    )
    resolved = experiments.resolve_config(
        "regime", file, ["training.total_timesteps=2000", "experiment.policies=[blind]"]
    )
    assert resolved["training"]["total_timesteps"] == 2000
    assert resolved["training"]["checkpoint_every"] == 2000
    assert resolved["training"]["algorithm"] == "sac"
    assert experiments.build("regime", resolved).runs()[0].policy == "blind"
    with pytest.raises(KeyError, match="unknown configuration key"):
        experiments.resolve_config("regime", overrides=["training.total_timestep=2000"])
    with pytest.raises(KeyError, match="unknown experiment"):
        experiments.resolve_config("nope")


def test_a_misspelt_key_in_a_configuration_file_fails(tmp_path: Path):
    typo = tmp_path / "typo.yaml"
    typo.write_text(yaml.safe_dump({"training": {"total_timestep": 2000}}))
    with pytest.raises(KeyError, match=r"unknown configuration key 'training\.total_timestep'"):
        experiments.resolve_config("regime", typo)


def test_the_settings_passed_to_the_libraries_take_their_own_keys(tmp_path: Path):
    file = tmp_path / "short.yaml"
    file.write_text(
        yaml.safe_dump(
            {"training": {"env": {"episode_days": 1.0}, "algo_kwargs": {"use_sde": False}}}
        )
    )
    resolved = experiments.resolve_config(
        "regime", file, ["training.algo_kwargs.policy_kwargs.log_std_init=-1"]
    )
    assert resolved["training"]["env"]["episode_days"] == 1.0
    assert resolved["training"]["algo_kwargs"]["use_sde"] is False
    assert resolved["training"]["algo_kwargs"]["policy_kwargs"]["log_std_init"] == -1
    with pytest.raises(KeyError, match="unknown simulator setting"):
        experiments.resolve_config("regime", overrides=["training.env.episode_dayz=1"])


def test_print_config_shows_the_resolved_configuration(capsys):
    assert main(["train", "regime", "--seeds", "100", "--print-config"]) == 0
    printed = yaml.safe_load(capsys.readouterr().out)
    assert printed["training"]["seeds"] == [100]
    assert printed["experiment"]["coefficients"] == ["heat_transfer_cover", "rad_heat_load"]


def test_the_six_experiments_are_registered_in_the_papers_order(capsys):
    assert experiments.names() == list(SEASONS)
    assert main(["list", "experiments"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 6


@pytest.mark.parametrize("name", list(SEASONS))
def test_every_season_of_an_experiment_has_its_own_record(name: str):
    e = experiments.get(name)
    for role, expected in zip(("validation", "test"), SEASONS[name], strict=True):
        evaluations = e.evaluations(role) if role in e.roles else []
        ids = [ev.run_id(s) for ev in evaluations for s in ev.seasons(role)]
        assert len(ids) == expected
        assert len(set(ids)) == len(ids)


def test_the_experiments_train_230_distinct_policies():
    runs = {r.name: r for name in experiments.names() for r in experiments.get(name).runs()}
    assert len(runs) == 230
    two = [r for r in runs.values() if len(r.coefficients) == 2]
    assert {r.policy for r in two} == {
        "blind",
        "conditioned",
        "conditioned_on_heat_transfer_cover",
        "conditioned_on_rad_heat_load",
    }


def test_estimations_and_reference_evaluations_are_validated():
    cover = "heat_transfer_cover"
    conditioned = PolicyRun.single(cover, "per_season", "conditioned", 100)
    blind = PolicyRun.single(cover, "per_season", "blind", 100)
    noisy = Estimation(24, {"indoor_temp": 0.1})
    assert noisy.label == "w24_indoor_temp0.1"
    assert Estimation(24).label == "w24"
    estimated = PolicyEvaluation(conditioned, "per_season", estimation=noisy)
    assert estimated.controller == "estimated"
    assert (
        estimated.label
        == "heat_transfer_cover_per_season_conditioned_s100.estimated_w24_indoor_temp0.1"
    )
    with pytest.raises(ValueError, match="conditioned policy"):
        PolicyEvaluation(blind, "per_season", estimation=noisy)
    with pytest.raises(ValueError, match="at least two"):
        Estimation(1)
    with pytest.raises(ValueError, match="unknown states"):
        Estimation(24, {"air_temp": 0.1})
    with pytest.raises(ValueError, match="estimated_mpc and nothing else"):
        ControllerEvaluation("estimated_mpc", cover)
    with pytest.raises(ValueError, match="estimated_mpc and nothing else"):
        ControllerEvaluation("nominal_mpc", cover, estimation=noisy)
    mpc = ControllerEvaluation("scenario_mpc", cover)
    assert mpc.settings() == {"horizon": 12, "n_scenarios": 5}


def test_the_two_coefficient_grid():
    e = experiments.get("two_coefficients")
    assert len(e.grid()) == 36
    assert e.windows == [48, 24]
