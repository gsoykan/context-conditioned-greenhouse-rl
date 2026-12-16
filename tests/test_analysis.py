"""The analysis and the reporting, on synthetic records shaped exactly like the experiments' own.

The records are made from every experiment's evaluations and seasons with three training seeds
and random metrics, so every block of the numbers, every table and every figure is exercised
without a trained policy or a simulated season.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from ccgrl import experiments
from ccgrl.analysis import learning_curves, numbers
from ccgrl.analysis.numbers import controller_key
from ccgrl.analysis.statistics import interaction, paired_difference, seed_means, t_interval
from ccgrl.cli import main
from ccgrl.evaluation import ControllerEvaluation, Evaluation, PolicyEvaluation, Season
from ccgrl.protocol import EvaluationRole
from ccgrl.records import EvaluationRecord, load, pack
from ccgrl.reporting import write_figures, write_tables

SEEDS = [100, 101, 102]
BANDS = ("co2_ppm", "indoor_temp", "rh")


def _metrics(rng: np.random.Generator, evaluation: Evaluation) -> dict[str, Any]:
    revenue, energy, co2, penalty = rng.uniform(4.0, 6.0), rng.uniform(4.0, 6.0), 0.3, 0.5
    out: dict[str, Any] = {
        "return": float(revenue - energy - co2 - penalty),
        "profit": float(revenue - energy - co2),
        "revenue": float(revenue),
        "energy_cost": float(energy),
        "co2_cost": co2,
        "penalty": penalty,
        "violations": int(rng.integers(0, 100)),
        "n_steps": 1920,
        "final_dry_weight": 0.2,
        "bands": {
            b: {
                "steps_outside": 10,
                "hours_outside": 5.0,
                "integrated_exceedance": float(rng.uniform(0, 100)),
                "max_excursion": 2.0,
            }
            for b in BANDS
        },
    }
    if isinstance(evaluation, PolicyEvaluation) and evaluation.band_sides:
        sides = {"hours_below": 3.0, "hours_above": 2.0}
        depths = {"mean_depth_below": 0.5, "mean_depth_above": 0.25}
        out["bands"] = {b: v | sides | depths for b, v in out["bands"].items()}
    if evaluation.estimation is not None:
        out["id_error_settled"] = float(rng.uniform(0, 0.1))
        names = (
            evaluation.run.coefficients
            if isinstance(evaluation, PolicyEvaluation)
            else (evaluation.coefficient,)
        )
        if len(names) > 1:
            out |= {f"id_error_settled_{n}": float(rng.uniform(0, 0.1)) for n in names}
    return out


def _record(
    name: str, evaluation: Evaluation, season: Season, rng: np.random.Generator
) -> EvaluationRecord:
    single = season.values is not None and len(season.values) == 1
    common: dict[str, Any] = {
        "run_id": evaluation.run_id(season),
        "experiment": name,
        "controller": evaluation.controller,
        "weather_source": season.source,
        "start_day": 39.0,
        "episode_seed": season.episode_seed,
        "evaluation_set": season.evaluation_set,
        "test_value": season.values[0] if single and season.values else None,
        "metrics": _metrics(rng, evaluation),
    }
    if isinstance(evaluation, ControllerEvaluation):
        return EvaluationRecord(
            **common,
            coefficient=evaluation.coefficient,
            convention=evaluation.convention,
            regime="per_season",
            settings=evaluation.settings(),
        )
    run = evaluation.run
    return EvaluationRecord(
        **common,
        seed=run.seed,
        checkpoint="final",
        coefficient=run.coefficients[0] if len(run.coefficients) == 1 else None,
        convention=run.convention,
        regime=evaluation.regime,
        trained_under=run.regime,
        context=None
        if len(run.coefficients) == 1 or season.values is None
        else dict(zip(run.coefficients, season.values, strict=True)),
        settings=None if evaluation.estimation is None else evaluation.estimation.settings(),
    )


def _write_records(root: Path, role: EvaluationRole) -> None:
    rng = np.random.default_rng(0 if role == "test" else 1)
    seeds = f"training.seeds={json.dumps(SEEDS)}"
    for name in experiments.names():
        e = experiments.build(name, experiments.resolve_config(name, overrides=[seeds]))
        if role not in e.roles:
            continue
        records = [
            _record(name, evaluation, season, rng)
            for evaluation in e.evaluations(role)
            for season in evaluation.seasons(role)
        ]
        pack(records, root / f"{name}.{role}.jsonl.gz")


def _screens() -> list[dict[str, Any]]:
    rng = np.random.default_rng(2)
    cases = experiments.get("screen").config["coefficients"]
    return [
        {
            "coefficient": c["name"],
            "convention": c.get("convention"),
            "profit_sensitivity": float(rng.normal()),
            "control_shift": float(rng.uniform()),
            "mismatch_loss": 0.2 if i < 2 else 0.001 * i,
            "decision_regret": float(rng.uniform()),
        }
        for i, c in enumerate(cases)
    ]


@pytest.fixture(scope="module")
def records_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("records")
    for role in ("validation", "test"):
        _write_records(root, role)
    return root


@pytest.fixture(scope="module")
def results(records_root: Path) -> dict[str, dict[str, Any]]:
    return {
        role: numbers(records_root, role, screens=_screens()) for role in ("validation", "test")
    }


def test_t_interval_is_the_students_t_interval():
    values = np.array([1.0, 2.0, 4.0, 7.0])
    g = t_interval(values)
    half = stats.t.ppf(0.975, 3) * values.std(ddof=1) / 2
    assert g["n"] == 4
    assert g["mean"] == pytest.approx(3.5)
    assert (g["lo"], g["hi"]) == pytest.approx((3.5 - half, 3.5 + half))
    assert np.isnan(t_interval([1.0])["lo"])


def _seasons(controller: str, seed: int, returns: list[float]) -> list[EvaluationRecord]:
    return [
        EvaluationRecord(
            run_id=f"{controller}.{seed}.{k}",
            experiment="x",
            controller=controller,
            weather_source="s",
            start_day=0.0,
            seed=seed,
            metrics={
                "return": r,
                "profit": r,
                "violations": 0,
                "penalty": 0.0,
                "bands": {"b": {"integrated_exceedance": 0.0}},
            },
        )
        for k, r in enumerate(returns)
    ]


def test_differences_are_paired_by_training_seed():
    records = [
        *_seasons("a", 1, [1.0, 3.0]),
        *_seasons("a", 2, [5.0, 5.0]),
        *_seasons("a", 3, [9.0, 9.0]),  # no partner: left out
        *_seasons("b", 1, [0.0, 0.0]),
        *_seasons("b", 2, [4.0, 4.0]),
    ]
    means = seed_means(records, lambda r: r.controller)
    assert means[("a", 1)]["return"] == 2.0
    assert means[("a", 1)]["n_seasons"] == 2
    d = paired_difference(means, "a", "b")
    assert d is not None
    assert d["return"]["per_seed"] == {"1": 2.0, "2": 1.0}
    assert d["return"]["mean"] == 1.5
    assert d["return"]["n"] == 2
    assert paired_difference(means, "a", "nope") is None
    it = interaction(means, "a", "b", "a", "b")
    assert it is not None
    assert it["return"]["mean"] == 0.0


def test_an_estimated_controller_is_named_with_its_settings():
    record = EvaluationRecord(
        run_id="r",
        experiment="x",
        controller="estimated_mpc",
        weather_source="s",
        start_day=0.0,
        settings={"window": 24, "sensor_sd": {"indoor_temp": 0.1}, "horizon": 12},
    )
    assert controller_key(record) == "estimated_mpc_w24_indoor_temp0.1"
    assert controller_key(EvaluationRecord("r", "x", "blind", "s", 0.0)) == "blind"


def test_every_block_is_computed(records_root: Path, results: dict[str, dict[str, Any]]):
    test, validation = results["test"], results["validation"]
    assert set(test) == {
        "role",
        "sources",
        "regime",
        "band_direction",
        "inferred_context",
        "screen",
        "identification",
        "policy_vs_mpc",
        "bands",
        "two_coefficients",
    }
    assert set(validation) == {"role", "sources", "equivalence_margin", "screen"}
    blind = [
        r
        for r in load(records_root / "screen.validation.jsonl.gz")
        if r.controller == "blind" and r.coefficient == "heat_transfer_cover"
    ]
    profit = np.mean([np.mean([r.metrics["profit"] for r in blind if r.seed == s]) for s in SEEDS])
    assert validation["equivalence_margin"]["profit"] == pytest.approx(0.05 * profit)
    cover = test["regime"]["heat_transfer_cover"]
    assert cover["policies"]["per_season/blind"]["n_seeds"] == len(SEEDS)
    assert set(cover["gaps"]) == {"per_season", "per_step"}
    assert "energy_cost" in cover["gaps"]["per_season"]
    assert set(cover["crossed"]["gaps"]) == {"per_season", "per_step"}
    assert set(test["regime"]) == {"heat_transfer_cover", "rad_heat_load"}
    assert set(test["band_direction"]) == {"heat_transfer_cover"}
    assert set(test["policy_vs_mpc"]) == {"in_distribution", "lower_tail", "upper_tail"}
    assert set(test["identification"]["rad_heat_load"]) == {"in_distribution"}
    assert set(test["bands"]) == {
        "blind",
        "history",
        "conditioned",
        "estimated_w24_indoor_temp0.1",
        "nominal_mpc",
        "scenario_mpc",
        "matched_mpc",
        "estimated_mpc_w24_indoor_temp0.1",
    }


def test_identification_and_two_coefficient_keys(results: dict[str, dict[str, Any]]):
    ident = results["test"]["identification"]["heat_transfer_cover"]["in_distribution"]
    assert set(ident) == {
        "estimated_w12",
        "estimated_w12_indoor_temp0.1",
        "estimated_w24",
        "estimated_w24_indoor_temp0.1",
    }
    assert "id_error_settled" in ident["estimated_w24"]
    assert {"vs_blind", "vs_conditioned"} <= set(ident["estimated_w24"])
    two = results["test"]["two_coefficients"]
    assert "conditioned_on_heat_transfer_cover - blind" in two["contrasts"]
    assert "estimated_w24_indoor_temp0.1 - blind" in two["contrasts"]
    assert "id_error_settled_rad_heat_load" in two["policies"]["estimated_w48_indoor_temp0.1"]
    assert "id_error_settled" not in two["policies"]["blind"]


def test_retention_is_the_share_of_the_true_value_gain(results: dict[str, dict[str, Any]]):
    block = results["test"]["policy_vs_mpc"]["in_distribution"]
    mpc, policies = block["mpc"], block["policies"]
    key = "estimated_mpc_w24_indoor_temp0.1"
    expected = (mpc[key]["return"] - mpc["nominal_mpc"]["return"]) / (
        mpc["matched_mpc"]["return"] - mpc["nominal_mpc"]["return"]
    )
    assert block["retention"][key] == pytest.approx(expected)
    versus = block["mpc_minus_policy"][key]["return"]
    assert versus == pytest.approx(
        mpc[key]["return"] - policies["estimated_w24_indoor_temp0.1"]["return"]
    )


def test_the_screen_rule(results: dict[str, dict[str, Any]]):
    screen = results["test"]["screen"]
    assert len(screen["rows"]) == 7
    assert [r["predicted_gain"] for r in screen["rows"]] == [True, True, *[False] * 5]
    assert screen["matches"] == sum(r["match"] for r in screen["rows"])
    assert set(screen["spearman"]) >= {"mismatch_loss", "abs_profit_sensitivity"}


def test_tables_and_figures_are_written(results: dict[str, dict[str, Any]], tmp_path: Path):
    tables = write_tables(results["test"], results["validation"], tmp_path / "tables")
    names = {p.stem for p in tables}
    assert names == {
        "inferred_context",
        "identification",
        "policy_vs_mpc",
        "two_coefficients",
        "screens",
        "bands",
    }
    text = (tmp_path / "tables" / "screens.tex").read_text()
    assert "\\label{tab:screens}" in text
    assert text.count("\\midrule") == 2
    figures = write_figures(results["test"], None, tmp_path / "figures")
    assert {p.name for p in figures} == {
        "regime.pdf",
        "inferred_context.pdf",
        "screen.pdf",
        "protocol.pdf",
    }
    assert all(p.read_bytes().startswith(b"%PDF") for p in figures)


def test_learning_curves_read_every_runs_selection(tmp_path: Path):
    names = set()
    for experiment in ("regime", "inferred_context"):
        for run in experiments.get(experiment).runs():
            if run.coefficients == ("heat_transfer_cover",) and run.name not in names:
                names.add(run.name)
                scores = {str(s): float(s) / 1e5 for s in (19200, 38400)}
                selection = {"selected": "19200", "scores": scores | {"final": 0.384}}
                (tmp_path / run.name).mkdir()
                (tmp_path / run.name / "selection.json").write_text(json.dumps(selection))
    curves = learning_curves(tmp_path, "heat_transfer_cover")["curves"]
    assert set(curves) == {
        "per_season/blind",
        "per_season/history",
        "per_season/conditioned",
        "per_step/blind",
        "per_step/conditioned",
    }
    curve = curves["per_season/history"]
    assert curve["steps"] == [19200, 38400]
    assert len(curve["per_seed"]) == 10
    assert set(curve["selected_step"].values()) == {19200}


def test_the_commands_from_records_to_tables_and_figures(records_root: Path, tmp_path: Path):
    screens = tmp_path / "screens.json"
    screens.write_text(json.dumps({"settings": {}, "results": _screens()}))
    results = tmp_path / "results"
    for role in ("validation", "test"):
        args = ["--records-dir", str(records_root), "--screens", str(screens)]
        assert main(["numbers", "--role", role, *args, "--results-dir", str(results)]) == 0
    assert "screen" in json.loads((results / "numbers_test.json").read_text())
    assert main(["tables", "--results-dir", str(results)]) == 0
    assert main(["figures", "--results-dir", str(results)]) == 0
    assert len(list((results / "tables").glob("*.tex"))) == 6
    assert len(list((results / "figures").glob("*.pdf"))) == 4
