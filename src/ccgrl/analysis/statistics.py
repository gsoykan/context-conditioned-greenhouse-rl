"""Paired comparisons over training seeds (Section 3.8 of the paper).

A trained policy is summarised per training seed: the mean of each metric over the seed's seasons.
Two policies are compared on the seeds they share, one paired difference per seed, and the
difference is summarised by its mean and a t-interval. Reference controllers are not trained, so
they are summarised by their mean over seasons.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ..records import EvaluationRecord

METRICS = ("return", "profit", "violations", "exceedance", "penalty")
"""The season metrics every summary reports. ``exceedance`` is the integrated band violation
summed over the climate bands."""

COMPONENTS = ("revenue", "energy_cost", "co2_cost", "penalty")
"""The parts of profit and return, reported where a gain is taken apart."""

SeedMeans = dict[tuple[str, int], dict[str, float]]
"""Mean metrics of each (controller, training seed)."""


def metric(record: EvaluationRecord, name: str) -> float:
    """One metric of a season; ``exceedance`` is the band violation summed over the bands."""
    if name == "exceedance":
        bands = record.metrics["bands"]
        return float(sum(b["integrated_exceedance"] for b in bands.values()))
    return float(record.metrics[name])


def t_interval(values: ArrayLike, level: float = 0.95) -> dict[str, float | int]:
    """Mean of ``values`` with its two-sided t-interval at ``level``; ``n`` is the sample size.
    The interval is undefined (NaN) for fewer than two values."""
    v = np.asarray(values, dtype=float)
    n = int(v.size)
    mean = float(v.mean())
    if n < 2:
        return {"mean": mean, "lo": float("nan"), "hi": float("nan"), "n": n}
    half = float(stats.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / np.sqrt(n))
    return {"mean": mean, "lo": mean - half, "hi": mean + half, "n": n}


def seed_means(
    records: Iterable[EvaluationRecord],
    key: Callable[[EvaluationRecord], str],
    extra: Sequence[str] = (),
) -> SeedMeans:
    """Mean of every metric over each (``key(record)``, training seed)'s seasons.

    ``extra`` metrics are averaged over the seasons that record them and left out where none does;
    every entry also holds ``n_seasons``.
    """
    groups: dict[tuple[str, int], list[EvaluationRecord]] = defaultdict(list)
    for r in records:
        if r.seed is None:
            raise ValueError(f"record {r.run_id!r} has no training seed")
        groups[(key(r), r.seed)].append(r)
    out: SeedMeans = {}
    for k, rs in groups.items():
        row = {name: float(np.mean([metric(r, name) for r in rs])) for name in METRICS}
        for name in extra:
            values = [r.metrics[name] for r in rs if r.metrics.get(name) is not None]
            if values:
                row[name] = float(np.mean(values))
        row["n_seasons"] = len(rs)
        out[k] = row
    return out


def summary(means: SeedMeans, controller: str) -> dict[str, Any] | None:
    """The mean over training seeds of ``controller``'s seed means, with ``n_seeds`` and the seed
    means of return and profit behind it (``per_seed``); ``None`` if it has no seeds."""
    rows = [v for (c, _), v in means.items() if c == controller]
    if not rows:
        return None
    out: dict[str, Any] = {
        name: float(np.mean([r[name] for r in rows])) for name in rows[0] if name != "n_seasons"
    }
    out["n_seeds"] = len(rows)
    out["per_seed"] = {
        name: {str(s): float(v[name]) for (c, s), v in sorted(means.items()) if c == controller}
        for name in ("return", "profit")
    }
    return out


def paired_difference(
    means: SeedMeans, a: str, b: str, metrics: Sequence[str] = METRICS
) -> dict[str, Any] | None:
    """``a`` minus ``b`` on every training seed both have: per metric the t-interval of the
    differences and the differences themselves (``per_seed``); ``None`` below two shared seeds."""
    seeds = sorted(s for (c, s) in means if c == a and (b, s) in means)
    if len(seeds) < 2:
        return None
    out: dict[str, Any] = {}
    for name in metrics:
        d = np.array([means[(a, s)][name] - means[(b, s)][name] for s in seeds])
        out[name] = t_interval(d)
        out[name]["per_seed"] = {str(s): float(x) for s, x in zip(seeds, d, strict=True)}
    return out


def interaction(
    means: SeedMeans,
    a1: str,
    b1: str,
    a2: str,
    b2: str,
    metrics: Sequence[str] = METRICS,
) -> dict[str, Any] | None:
    """``(a1 - b1) - (a2 - b2)`` paired by training seed, per metric; ``None`` below two seeds."""
    seeds = sorted(s for (c, s) in means if c == a1 and all((k, s) in means for k in (b1, a2, b2)))
    if len(seeds) < 2:
        return None
    return {
        name: t_interval(
            [
                (means[(a1, s)][name] - means[(b1, s)][name])
                - (means[(a2, s)][name] - means[(b2, s)][name])
                for s in seeds
            ]
        )
        for name in metrics
    }


def season_means(
    records: Iterable[EvaluationRecord], key: Callable[[EvaluationRecord], str]
) -> dict[str, dict[str, float]]:
    """Mean of every metric over each ``key(record)``'s seasons, for controllers that are not
    trained; also the identification error where recorded, and ``n_seasons``."""
    groups: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    out: dict[str, dict[str, float]] = {}
    for k, rs in groups.items():
        row = {name: float(np.mean([metric(r, name) for r in rs])) for name in METRICS}
        errors = [r.metrics["id_error_settled"] for r in rs if "id_error_settled" in r.metrics]
        if errors:
            row["id_error_settled"] = float(np.mean(errors))
        row["n_seasons"] = len(rs)
        out[k] = row
    return out


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation of ``x`` and ``y``."""
    return float(stats.spearmanr(x, y).statistic)


def margin(blind_profit: float, fraction: float) -> float:
    """The absolute equivalence margin in profit: ``fraction`` of the blind policy's mean
    seasonal profit on the validation years."""
    return fraction * blind_profit
