"""Evaluation records: one per evaluated season, the unit every result is computed from.

A record holds what was evaluated (experiment, controller, training seed, coefficient, regime,
evaluation set, value, weather), what came out (the season's metrics) and with which build. Every
number, table and figure of the paper is computed from records alone, so the released records
reproduce them without the trained policies.

During a run each record is written as its own JSON file, which keeps parallel workers from sharing
a file; :func:`pack` collects a directory of them into one sorted, gzip-compressed JSON Lines file,
the released format. :func:`load` reads either. Records hold no absolute paths.
"""

import gzip
import io
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import numpy as np
from lettuce_greenhouse_gym import EnvConfig
from lettuce_greenhouse_gym.baselines import EpisodeLog
from lettuce_greenhouse_gym.provenance import run_metadata
from lettuce_greenhouse_gym.variables.exogenous import EXOGENOUS
from lettuce_greenhouse_gym.variables.observables import OBSERVABLE

from .protocol import EvaluationSet

SCHEMA = 1
"""Version of the record layout. A change to the fields increments it."""

Regime = Literal["per_season", "per_step"]
REGIMES: tuple[Regime, ...] = ("per_season", "per_step")


@dataclass(frozen=True, slots=True)
class BandMetrics:
    """Climate outcomes for one band of the reward: how often, how far and for how long the
    observed value left it. ``integrated_exceedance`` sums the excursion beyond the band over the
    steps, in the band's unit."""

    steps_outside: int
    hours_outside: float
    integrated_exceedance: float
    max_excursion: float


@dataclass(frozen=True, slots=True)
class BandSides:
    """On which side the observed value left one band: the hours below and above it, and the
    excursion averaged over the steps spent below and above it (zero when there are none)."""

    hours_below: float
    hours_above: float
    mean_depth_below: float
    mean_depth_above: float


def band_metrics(
    log: EpisodeLog, config: EnvConfig, *, sides: bool = False
) -> dict[str, dict[str, Any]]:
    """Per climate band, from the observed values the season produced and the bands its reward used:
    the :class:`BandMetrics` and, with ``sides``, the :class:`BandSides`.

    Day and night bands are honoured through each bound's limits at the step's radiation. The
    observations are taken after each transition, the values the reward penalised.
    """
    out: dict[str, dict[str, Any]] = {}
    rad = log.v[:, EXOGENOUS.idx("rad")]
    hours = config.dt / 3600.0
    for bound in config.reward.bounds:
        y = log.y[1:, OBSERVABLE.idx(bound.name)]
        limits = np.array([bound.limits(r) for r in rad], dtype=float)
        under, over = limits[:, 0] - y, y - limits[:, 1]
        excursion = np.maximum(0.0, under) + np.maximum(0.0, over)
        outside = excursion > 0
        below, above = under > 0, over > 0
        metrics = BandMetrics(
            steps_outside=int(outside.sum()),
            hours_outside=float(outside.sum() * config.dt / 3600.0),
            integrated_exceedance=float(excursion.sum()),
            max_excursion=float(excursion.max()) if excursion.size else 0.0,
        )
        out[bound.name] = asdict(metrics)
        if sides:
            out[bound.name] |= asdict(
                BandSides(
                    hours_below=float(below.sum() * hours),
                    hours_above=float(above.sum() * hours),
                    mean_depth_below=float(np.mean(under[below])) if below.any() else 0.0,
                    mean_depth_above=float(np.mean(over[above])) if above.any() else 0.0,
                )
            )
    return out


def season_metrics(
    log: EpisodeLog, config: EnvConfig, *, band_sides: bool = False
) -> dict[str, Any]:
    """The season's penalised return, its profit and the parts of both, and the climate per band,
    with the side of each band it was left on if ``band_sides``."""
    total = {
        k: float(sum(i[k] for i in log.info))
        for k in ("revenue", "energy_cost", "co2_cost", "penalty")
    }
    return {
        "return": float(log.total_return),
        "profit": total["revenue"] - total["energy_cost"] - total["co2_cost"],
        **total,
        "violations": int(sum(1 for i in log.info if i["penalty"] > 0)),
        "bands": band_metrics(log, config, sides=band_sides),
        "n_steps": int(log.u.shape[0]),
        "final_dry_weight": float(log.x[-1, 0]),
    }


def build_info() -> dict[str, Any]:
    """The versions and platform a record was produced with. The command line and the working
    directory are left out: they hold local paths and do not affect the result."""
    info = run_metadata()
    for key in ("argv", "cwd"):
        info.pop(key, None)
    try:
        info["ccgrl"] = version("context-conditioned-greenhouse-rl")
    except PackageNotFoundError:
        info["ccgrl"] = "0.0.0+unknown"
    return info


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """One evaluated season.

    ``controller`` names a trained policy (``blind``, ``history``, ``conditioned``, ``estimated``,
    or a two-coefficient policy) or a reference controller (``nominal_mpc``, ``scenario_mpc``,
    ``matched_mpc``, ``estimated_mpc``). ``seed`` is the training seed of a
    trained policy and ``None`` for a reference controller; ``checkpoint`` is the candidate its
    checkpoint selection chose (``final`` or a step count). ``episode_seed`` is the seed the season
    was reset with; under the per-step regime it fixes the sequence of coefficient draws.
    ``regime`` is how the coefficient varied during this season and ``trained_under`` the regime the
    policy was trained under; they differ only in the crossed-regime evaluation.
    ``test_value`` is the coefficient's value for a season at one fixed value, ``context`` every
    varied coefficient's value when there are several. ``settings`` holds the controller settings
    that can differ between records of one experiment: the estimation window and sensor noise of an
    estimated controller, the horizon of an MPC.
    """

    run_id: str
    experiment: str
    controller: str
    weather_source: str
    start_day: float
    seed: int | None = None
    checkpoint: str | None = None
    episode_seed: int = 0
    coefficient: str | None = None
    convention: str | None = None
    regime: Regime | None = None
    trained_under: Regime | None = None
    evaluation_set: EvaluationSet | None = None
    test_value: float | None = None
    context: Mapping[str, float] | None = None
    settings: Mapping[str, Any] | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)
    build: Mapping[str, Any] = field(default_factory=dict)
    notes: str = ""
    schema: int = SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError(f"record {self.run_id!r} has schema {self.schema}, expected {SCHEMA}")
        for name in ("regime", "trained_under"):
            value = getattr(self, name)
            if value is not None and value not in REGIMES:
                raise ValueError(f"record {self.run_id!r}: {name} must be one of {REGIMES}")

    @classmethod
    def from_log(
        cls, log: EpisodeLog, config: EnvConfig, *, band_sides: bool = False, **cell: Any
    ) -> "EvaluationRecord":
        """A record of the season in ``log``; ``cell`` gives every field but the metrics and build.
        The weather source and start day default to those the season ran on; ``band_sides`` adds
        the side of each band the season left it on."""
        first = log.info[0]
        cell.setdefault("weather_source", str(first["weather_source"]))
        cell.setdefault("start_day", float(first["start_day"]))
        metrics = season_metrics(log, config, band_sides=band_sides)
        return cls(metrics=metrics, build=build_info(), **cell)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["metrics"] = dict(self.metrics)
        out["build"] = dict(self.build)
        if self.context is not None:
            out["context"] = dict(self.context)
        if self.settings is not None:
            out["settings"] = json.loads(json.dumps(self.settings))
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationRecord":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown record fields: {sorted(unknown)}")
        return cls(**data)

    def write(self, directory: str | Path) -> Path:
        """Write the record as ``<directory>/<run_id>.json``; an existing record is never replaced,
        so two evaluations that share a ``run_id`` fail instead of overwriting each other."""
        path = Path(directory) / f"{self.run_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"record {path} exists: two evaluations share {self.run_id!r}")
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return path


def _check_unique(records: list[EvaluationRecord]) -> None:
    ids = [r.run_id for r in records]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate run ids: {dupes[:5]}")


def pack(records: Iterable[EvaluationRecord], path: str | Path) -> Path:
    """Write ``records``, sorted by ``run_id``, as one gzip-compressed JSON Lines file.

    The output is byte-for-byte reproducible: the gzip header carries no timestamp or file name.
    """
    ordered = sorted(records, key=lambda r: r.run_id)
    _check_unique(ordered)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gz:
        for record in ordered:
            gz.write((json.dumps(record.to_dict(), sort_keys=True) + "\n").encode())
    path.write_bytes(buffer.getvalue())
    return path


def load(path: str | Path) -> list[EvaluationRecord]:
    """Every record in a ``.jsonl.gz`` file or in a directory of ``.json`` records, by ``run_id``."""
    path = Path(path)
    if path.is_dir():
        records = [
            EvaluationRecord.from_dict(json.loads(p.read_text()))
            for p in sorted(path.glob("*.json"))
        ]
    elif path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt") as f:
            records = [EvaluationRecord.from_dict(json.loads(line)) for line in f if line.strip()]
    else:
        raise ValueError(f"{path} is neither a directory of records nor a .jsonl.gz file")
    records.sort(key=lambda r: r.run_id)
    _check_unique(records)
    return records
