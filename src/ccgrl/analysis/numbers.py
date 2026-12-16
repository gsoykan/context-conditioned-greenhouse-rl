"""Every number the paper reports, computed from evaluation records.

:func:`numbers` reads the records of one weather role (``<experiment>.<role>.jsonl.gz`` or the
directory ``<experiment>.<role>/`` of loose records) and returns one block per experiment, each
computed by the function of the same name below. A controller is named by
:func:`controller_key`: its record name, followed for an estimated controller by its estimation
settings (``estimated_w24`` for a 12 h window, ``estimated_w24_indoor_temp0.1`` with sensor noise).

Trained policies are summarised per training seed and compared on the seeds they share
(:mod:`ccgrl.analysis.statistics`); reference controllers, which are not trained, by their mean
over seasons.
"""

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import experiments
from ..evaluation import Estimation
from ..protocol import (
    EVALUATION_SETS,
    EvaluationRole,
    load_analysis,
    load_contexts,
    load_weather,
)
from ..records import REGIMES, EvaluationRecord, load
from ..screens import predicts_gain
from .statistics import (
    COMPONENTS,
    METRICS,
    interaction,
    margin,
    metric,
    paired_difference,
    season_means,
    seed_means,
    spearman,
    summary,
    t_interval,
)

ECONOMICS = ("return", "profit", "energy_cost", "revenue", "co2_cost", "penalty")
"""The metrics of the crossed-regime comparison: return, profit and its parts."""

SCREENS = ("profit_sensitivity", "control_shift", "mismatch_loss", "decision_regret")
"""The four pre-training screens, in the paper's order (a) to (d)."""


def controller_key(record: EvaluationRecord) -> str:
    """The record's controller, followed for an estimated controller by its estimation settings."""
    settings = record.settings or {}
    if "window" not in settings:
        return record.controller
    estimation = Estimation(int(settings["window"]), dict(settings.get("sensor_sd", {})))
    return f"{record.controller}_{estimation.label}"


def load_role(records_dir: str | Path, role: EvaluationRole) -> dict[str, list[EvaluationRecord]]:
    """The records of every experiment on ``role`` found in ``records_dir``, by experiment."""
    root = Path(records_dir)
    out: dict[str, list[EvaluationRecord]] = {}
    for name in experiments.names():
        packed, loose = root / f"{name}.{role}.jsonl.gz", root / f"{name}.{role}"
        if packed.exists():
            out[name] = load(packed)
        elif loose.is_dir():
            out[name] = load(loose)
    return out


def _trained(records: Iterable[EvaluationRecord]) -> list[EvaluationRecord]:
    return [r for r in records if r.seed is not None]


def _references(records: Iterable[EvaluationRecord]) -> list[EvaluationRecord]:
    return [r for r in records if r.seed is None]


def _present(block: Mapping[str, Any | None]) -> dict[str, Any]:
    return {k: v for k, v in block.items() if v is not None}


# --- regime ----------------------------------------------------------------------------------------


def regime(records: Sequence[EvaluationRecord]) -> dict[str, Any]:
    """Per coefficient: the blind and the conditioned policy trained and evaluated under each
    regime, their paired difference per regime (with the parts of profit), and the regime effect,
    the difference of the two differences. Where policies trained per step were also evaluated
    with the coefficient fixed per season, ``crossed`` compares both training regimes under that
    one evaluation regime."""
    out: dict[str, Any] = {}
    parts = METRICS + tuple(c for c in COMPONENTS if c not in METRICS)
    for coefficient in dict.fromkeys(r.coefficient for r in records):
        rs = [r for r in records if r.coefficient == coefficient]
        matched = [r for r in rs if r.regime == r.trained_under]
        means = seed_means(matched, lambda r: f"{r.regime}/{r.controller}", extra=COMPONENTS)
        block: dict[str, Any] = {
            "policies": _present(
                {
                    f"{g}/{c}": summary(means, f"{g}/{c}")
                    for g in REGIMES
                    for c in ("blind", "conditioned")
                }
            ),
            "gaps": _present(
                {
                    g: paired_difference(means, f"{g}/conditioned", f"{g}/blind", parts)
                    for g in REGIMES
                }
            ),
            "regime_effect": interaction(
                means,
                "per_season/conditioned",
                "per_season/blind",
                "per_step/conditioned",
                "per_step/blind",
            ),
        }
        per_season = [r for r in rs if r.regime == "per_season"]
        if any(r.trained_under != r.regime for r in per_season):
            block["crossed"] = crossed(per_season)
        out[str(coefficient)] = block
    return out


def crossed(records: Sequence[EvaluationRecord]) -> dict[str, Any]:
    """Policies of both training regimes, all evaluated with the coefficient fixed per season:
    the conditioned-minus-blind difference of each training regime, the training-regime effect
    (the difference of the two) and, per policy, trained per season minus trained per step."""
    means = seed_means(
        records,
        lambda r: f"{r.trained_under}/{r.controller}",
        extra=("energy_cost", "revenue", "co2_cost"),
    )
    policies: dict[str, Any] = {}
    for key in sorted({key for key, _ in means}):
        row = summary(means, key)
        if row is not None:
            policies[key] = {m: row[m] for m in ECONOMICS} | {"n_seeds": row["n_seeds"]}
    return {
        "policies": policies,
        "gaps": _present(
            {
                g: paired_difference(means, f"{g}/conditioned", f"{g}/blind", ECONOMICS)
                for g in REGIMES
            }
        ),
        "training_regime_effect": interaction(
            means,
            "per_season/conditioned",
            "per_season/blind",
            "per_step/conditioned",
            "per_step/blind",
            ECONOMICS,
        ),
        "trained_per_season_minus_per_step": _present(
            {
                c: paired_difference(means, f"per_season/{c}", f"per_step/{c}", ECONOMICS)
                for c in ("blind", "conditioned")
            }
        ),
    }


def band_direction(
    records: Sequence[EvaluationRecord], coefficients: Sequence[str]
) -> dict[str, Any]:
    """Per coefficient of ``coefficients``, on which side the blind and the conditioned policy
    trained and evaluated per season leave each climate band: hours below, above and outside the
    band and the mean depth of a step below or above it; the hours also as conditioned minus blind,
    paired by seed."""
    rs = [
        r
        for r in records
        if r.regime == r.trained_under == "per_season" and r.controller in ("blind", "conditioned")
    ]
    return {str(c): _band_sides([r for r in rs if r.coefficient == c]) for c in coefficients}


def _band_sides(records: Sequence[EvaluationRecord]) -> dict[str, Any]:
    sides = ("hours_below", "hours_above", "hours_outside")
    depths = ("mean_depth_below", "mean_depth_above")
    groups: dict[tuple[str, int], list[EvaluationRecord]] = defaultdict(list)
    for r in records:
        if r.seed is not None:  # a trained policy; the references have no seed
            groups[(r.controller, r.seed)].append(r)
    seeds = sorted({s for _, s in groups})
    names = list(records[0].metrics["bands"])

    def seed_mean(controller: str, band: str, side: str) -> np.ndarray:
        return np.array(
            [
                np.mean([r.metrics["bands"][band][side] for r in groups[(controller, s)]])
                for s in seeds
            ]
        )

    def season_mean(controller: str, band: str, depth: str) -> float:
        return float(
            np.mean(
                [r.metrics["bands"][band][depth] for s in seeds for r in groups[(controller, s)]]
            )
        )

    policies = {
        c: {
            b: {s: float(seed_mean(c, b, s).mean()) for s in sides}
            | {d: season_mean(c, b, d) for d in depths}
            for b in names
        }
        for c in ("blind", "conditioned")
    }
    gaps = {
        b: {
            s: t_interval(seed_mean("conditioned", b, s) - seed_mean("blind", b, s)) for s in sides
        }
        for b in names
    }
    return {"policies": policies, "gaps": {"conditioned - blind": gaps}}


# --- conditioned versus inferred context -----------------------------------------------------------


def inferred_context(records: Sequence[EvaluationRecord], coefficient: str) -> dict[str, Any]:
    """Per evaluation set: the blind, history and conditioned policies, the reference controllers
    and the three paired differences between the policies. ``profile`` gives every controller's
    mean at each value of the coefficient, with the seed means behind a trained policy's point."""
    out: dict[str, Any] = {}
    for evaluation_set in EVALUATION_SETS:
        rs = [r for r in records if r.evaluation_set == evaluation_set]
        if not rs:
            continue
        means = seed_means(_trained(rs), controller_key)
        out[evaluation_set] = {
            "policies": _present(
                {c: summary(means, c) for c in ("blind", "history", "conditioned")}
            ),
            "references": season_means(_references(rs), controller_key),
            "gaps": _present(
                {
                    "conditioned - blind": paired_difference(means, "conditioned", "blind"),
                    "conditioned - history": paired_difference(means, "conditioned", "history"),
                    "history - blind": paired_difference(means, "history", "blind"),
                }
            ),
        }
    out["profile"] = {
        "controllers": profile(records),
        "training_range": list(load_contexts().training_range(coefficient)),
    }
    return out


def profile(records: Sequence[EvaluationRecord]) -> dict[str, dict[str, Any]]:
    """Each controller's mean metrics at each coefficient value (keyed to four decimals) over the
    seasons at that value; for a trained policy also the seed means of return, profit, exceedance
    and penalty."""
    groups: dict[tuple[str, float], list[EvaluationRecord]] = defaultdict(list)
    for r in records:
        if r.test_value is not None:
            groups[(controller_key(r), r.test_value)].append(r)
    out: dict[str, dict[str, Any]] = defaultdict(dict)
    for (controller, value), rs in groups.items():
        point: dict[str, Any] = {m: float(np.mean([metric(r, m) for r in rs])) for m in METRICS}
        if rs[0].seed is not None:
            means = seed_means(rs, lambda _: "all")
            point["per_seed"] = {
                m: {str(s): float(v[m]) for (_, s), v in sorted(means.items())}
                for m in ("return", "profit", "exceedance", "penalty")
            }
        out[controller][f"{value:.4f}"] = point
    return dict(out)


# --- screen ----------------------------------------------------------------------------------------


def screen(
    records: Sequence[EvaluationRecord],
    screens: Sequence[Mapping[str, Any]],
    cases: Sequence[tuple[str, str | None]],
    threshold: float,
) -> dict[str, Any]:
    """Per screened coefficient: its four screens, the conditioned-minus-blind difference of the
    policies, whether the rule (mismatch loss at least ``threshold``) predicted a gain and whether
    one was realised (interval of the return difference above zero). ``spearman`` ranks each
    screen, and the magnitude of the profit sensitivity, against the realised return difference."""
    by_case = {(s["coefficient"], s.get("convention")): s for s in screens}
    rows = []
    for coefficient, convention in cases:
        rs = [r for r in records if r.coefficient == coefficient and r.convention == convention]
        gap = paired_difference(seed_means(rs, controller_key), "conditioned", "blind")
        if gap is None or (coefficient, convention) not in by_case:
            continue
        values = {k: float(by_case[(coefficient, convention)][k]) for k in SCREENS}
        predicted = predicts_gain(values["mismatch_loss"], threshold)
        realised = gap["return"]["lo"] > 0
        rows.append(
            {
                "coefficient": coefficient,
                "convention": convention,
                "n": gap["return"]["n"],
                "return": {k: gap["return"][k] for k in ("mean", "lo", "hi")},
                "profit": {k: gap["profit"][k] for k in ("mean", "lo", "hi")},
                "screens": values,
                "predicted_gain": predicted,
                "realised_gain": realised,
                "match": predicted == realised,
            }
        )
    gaps = [r["return"]["mean"] for r in rows]
    rho = {k: spearman([r["screens"][k] for r in rows], gaps) for k in SCREENS}
    rho["abs_profit_sensitivity"] = spearman(
        [abs(r["screens"]["profit_sensitivity"]) for r in rows], gaps
    )
    return {
        "rows": rows,
        "spearman": rho,
        "matches": sum(r["match"] for r in rows),
        "threshold": threshold,
    }


# --- identification --------------------------------------------------------------------------------


def identification(records: Sequence[EvaluationRecord]) -> dict[str, Any]:
    """Per coefficient and evaluation set: every estimated policy (one per window and noise level)
    with its identification error and its paired differences to the blind and the conditioned
    policy."""
    out: dict[str, Any] = {}
    for coefficient in dict.fromkeys(r.coefficient for r in records):
        out[str(coefficient)] = {}
        for evaluation_set in EVALUATION_SETS:
            rs = [
                r
                for r in records
                if r.coefficient == coefficient and r.evaluation_set == evaluation_set
            ]
            if not rs:
                continue
            means = seed_means(rs, controller_key, extra=("id_error_settled",))
            block = {}
            for c in sorted({controller_key(r) for r in rs if r.controller == "estimated"}):
                row = summary(means, c)
                if row is not None:
                    block[c] = row | {
                        "vs_blind": paired_difference(means, c, "blind"),
                        "vs_conditioned": paired_difference(means, c, "conditioned"),
                    }
            out[str(coefficient)][evaluation_set] = block
    return out


# --- policy versus MPC -----------------------------------------------------------------------------


def policy_vs_mpc(
    records: Sequence[EvaluationRecord], evaluation_sets: Sequence[str]
) -> dict[str, Any]:
    """Per evaluation set of ``evaluation_sets``: the learned policies (blind, estimated, conditioned) next to the
    model-based controllers (nominal, estimated-parameter, parameter-matched MPC), and the share of
    the true-value gain each estimated controller keeps (``retention``: 0 is the controller without
    the value, 1 the one with the true value) and the estimated MPC minus the estimated policy at the
    same estimation settings (``mpc_minus_policy``)."""
    out: dict[str, Any] = {}
    for evaluation_set in evaluation_sets:
        rs = [r for r in records if r.evaluation_set == evaluation_set]
        refs = season_means(_references(rs), controller_key)
        means = seed_means(_trained(rs), controller_key)
        estimated = sorted({controller_key(r) for r in rs if r.controller == "estimated"})
        estimated_mpc = sorted({controller_key(r) for r in rs if r.controller == "estimated_mpc"})
        policies = _present({c: summary(means, c) for c in ("blind", *estimated, "conditioned")})
        mpc = {c: refs[c] for c in ("nominal_mpc", *estimated_mpc, "matched_mpc") if c in refs}
        retention: dict[str, float] = {}
        if {"nominal_mpc", "matched_mpc"} <= set(mpc):
            span = mpc["matched_mpc"]["return"] - mpc["nominal_mpc"]["return"]
            for c in estimated_mpc:
                retention[c] = (mpc[c]["return"] - mpc["nominal_mpc"]["return"]) / span
        if {"blind", "conditioned"} <= set(policies):
            span = policies["conditioned"]["return"] - policies["blind"]["return"]
            for c in estimated:
                if c in policies:
                    retention[c] = (policies[c]["return"] - policies["blind"]["return"]) / span
        versus = {}
        for c in estimated_mpc:
            policy = "estimated" + c[len("estimated_mpc") :]
            if policy in policies:
                versus[c] = {
                    m: mpc[c][m] - policies[policy][m]
                    for m in ("return", "profit", "exceedance", "penalty")
                }
        out[evaluation_set] = {
            "policies": policies,
            "mpc": mpc,
            "retention": retention,
            "mpc_minus_policy": versus,
        }
    return out


def bands(records: Sequence[EvaluationRecord]) -> dict[str, Any]:
    """Per controller, over its in-distribution seasons, per climate band: the hours outside the
    band, the mean violation per control step (steps inside counting as zero) and the mean of the
    seasonal maximum violation, each in the band's own unit."""
    groups: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for r in records:
        if r.evaluation_set == "in_distribution":
            groups[controller_key(r)].append(r)
    out: dict[str, Any] = {}
    for controller, rs in groups.items():
        row: dict[str, Any] = {"n_seasons": len(rs)}
        for band in rs[0].metrics["bands"]:
            row[band] = {
                "hours": float(np.mean([r.metrics["bands"][band]["hours_outside"] for r in rs])),
                "mean_excursion": float(
                    np.mean(
                        [
                            r.metrics["bands"][band]["integrated_exceedance"]
                            / r.metrics["n_steps"]
                            for r in rs
                        ]
                    )
                ),
                "max_excursion": float(
                    np.mean([r.metrics["bands"][band]["max_excursion"] for r in rs])
                ),
            }
        out[controller] = row
    return out


# --- two coefficients ------------------------------------------------------------------------------


def two_coefficients(records: Sequence[EvaluationRecord], names: Sequence[str]) -> dict[str, Any]:
    """The four policies of the factorial (blind, conditioned on either coefficient, conditioned on
    both) and the conditioned policy given the joint estimate; the paired contrasts fixed before
    training and the interaction (zero when the two gains add)."""
    errors = ("id_error_settled", *(f"id_error_settled_{n}" for n in names))
    means = seed_means(_trained(records), controller_key, extra=errors)
    keys = sorted({c for c, _ in means})
    one = [f"conditioned_on_{n}" for n in names]
    pairs = [
        *((c, "blind") for c in one),
        ("conditioned", "blind"),
        *(("conditioned", c) for c in one),
    ]
    for c in keys:
        if c.startswith("estimated"):
            pairs += [(c, "conditioned"), (c, "blind")]
    return {
        "policies": _present({c: summary(means, c) for c in keys}),
        "contrasts": _present({f"{a} - {b}": paired_difference(means, a, b) for a, b in pairs}),
        "interaction": interaction(means, "conditioned", one[0], one[1], "blind"),
    }


# --- everything ------------------------------------------------------------------------------------


def numbers(
    records_dir: str | Path,
    role: EvaluationRole,
    *,
    screens: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Every block whose records are in ``records_dir``; ``screens`` are the results of
    ``ccgrl screen``, needed for the screen block. On the validation years the block
    ``equivalence_margin`` gives the profit margin of Section 3.8 in EUR m-2."""
    packs = load_role(records_dir, role)
    out: dict[str, Any] = {"role": role, "sources": load_weather().sources(role)}
    if "regime" in packs:
        out["regime"] = regime(packs["regime"])
        sides = experiments.get("regime").config["band_sides"]
        out["band_direction"] = band_direction(packs["regime"], sides)
    if "screen" in packs and role == "validation":
        out["equivalence_margin"] = {"profit": equivalence_margin(packs["screen"])}
    if "inferred_context" in packs:
        coefficient = experiments.get("inferred_context").config["coefficient"]
        out["inferred_context"] = inferred_context(packs["inferred_context"], coefficient)
    if "screen" in packs and screens is not None:
        e = experiments.screen_experiment()
        threshold = float(e.config["screens"]["threshold"])
        out["screen"] = screen(packs["screen"], screens, e.cases, threshold)
    if "identification" in packs:
        out["identification"] = identification(packs["identification"])
    if {"inferred_context", "identification", "policy_vs_mpc"} <= set(packs):
        pool = _policy_vs_mpc_pool(packs)
        sets = experiments.get("policy_vs_mpc").config["evaluation_sets"]
        out["policy_vs_mpc"] = policy_vs_mpc(pool, sets)
        out["bands"] = bands(pool)
    if "two_coefficients" in packs:
        names = experiments.get("two_coefficients").config["coefficients"]
        out["two_coefficients"] = two_coefficients(packs["two_coefficients"], names)
    return out


def _policy_vs_mpc_pool(packs: Mapping[str, list[EvaluationRecord]]) -> list[EvaluationRecord]:
    """The records the policy-versus-MPC comparison and the band table draw on: the
    estimated-parameter MPC, the policies and references of the inferred-context experiment, and
    the estimated policy at the MPC's estimation settings from the identification experiment."""
    config = experiments.get("policy_vs_mpc").config
    coefficient = config["coefficient"]
    settings = Estimation(int(config["window"]), dict(config["sensor_noise"])).settings()

    def estimated_as_the_mpc(r: EvaluationRecord) -> bool:
        return (
            r.controller == "estimated" and r.coefficient == coefficient and r.settings == settings
        )

    return [
        *packs["policy_vs_mpc"],
        *(r for r in packs["inferred_context"] if r.coefficient == coefficient),
        *(r for r in packs["identification"] if estimated_as_the_mpc(r)),
    ]


def equivalence_margin(records: Sequence[EvaluationRecord]) -> float:
    """The equivalence margin in profit (Section 3.8), in EUR m-2, from the validation-year seasons
    of the blind per-season policy of the analysis coefficient in ``records``."""
    analysis = load_analysis()
    rs = [
        r
        for r in records
        if r.controller == "blind"
        and r.coefficient == analysis.profit_margin_coefficient
        and r.regime == r.trained_under == "per_season"
    ]
    blind = summary(seed_means(rs, controller_key), "blind")
    if blind is None:
        raise ValueError("no seasons of the blind policy to set the equivalence margin from")
    return margin(blind["profit"], analysis.profit_margin_fraction)


def learning_curves(runs_dir: str | Path, coefficient: str) -> dict[str, Any]:
    """The validation return of every saved copy of the blind, history and conditioned policies of
    ``coefficient`` during training, per regime and training seed, read from each run's
    ``selection.json``, with the copy each run's selection chose."""
    runs = {
        run.name: run
        for name in ("regime", "inferred_context")
        for run in experiments.get(name).runs()
        if run.coefficients == (coefficient,) and run.convention is None
    }
    curves: dict[str, Any] = {}
    for run in sorted(runs.values(), key=lambda r: (r.regime, r.policy, r.seed)):
        path = Path(runs_dir) / run.name / "selection.json"
        record = _read_json(path)
        scores = {int(k): float(v) for k, v in record["scores"].items() if k != "final"}
        steps = sorted(scores)
        if abs(record["scores"]["final"] - scores[steps[-1]]) > 1e-9:
            raise ValueError(f"{path}: the final model and the last copy score differently")
        curve = curves.setdefault(
            f"{run.regime}/{run.policy}", {"steps": steps, "per_seed": {}, "selected_step": {}}
        )
        if curve["steps"] != steps:
            raise ValueError(f"{path}: copies {steps} differ from {curve['steps']}")
        curve["per_seed"][str(run.seed)] = [scores[k] for k in steps]
        chosen = record["selected"]
        curve["selected_step"][str(run.seed)] = steps[-1] if chosen == "final" else int(chosen)
    return {"coefficient": coefficient, "curves": curves}


def _read_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text()))
