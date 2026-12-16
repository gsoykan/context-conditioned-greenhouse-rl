"""The fixed definitions every experiment shares: contexts, grids and evaluation sets, weather years,
the training protocol and the analysis rules.

They are read from the YAML files under ``ccgrl/configs/protocol/``, the single place a range, a
split or a year is defined; experiments build on these objects and never redefine one inline. Each
loader takes an optional path so that a variant of the protocol can be studied without editing the
package.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import yaml
from numpy.typing import NDArray

EvaluationSet = Literal["in_distribution", "interpolation", "lower_tail", "upper_tail"]
EVALUATION_SETS: tuple[EvaluationSet, ...] = (
    "in_distribution",
    "interpolation",
    "lower_tail",
    "upper_tail",
)
"""The four sets of coefficient values a policy is evaluated on, in the paper's order."""

Role = Literal["training", "validation", "test"]
EvaluationRole = Literal["validation", "test"]
EVALUATION_ROLES: tuple[EvaluationRole, ...] = ("validation", "test")
"""The weather a trained controller may be reported on. Training is not an evaluation role, and
checkpoint selection always uses the validation years."""

Spacing = Literal["linear", "log"]


def config_path(*parts: str) -> Path:
    """A packaged configuration file, for example ``config_path("protocol", "contexts.yaml")``."""
    return Path(str(files("ccgrl").joinpath("configs", *parts)))


@dataclass(frozen=True, slots=True)
class ContextSpec:
    """One coefficient: its nominal value, how its grid is spaced, and any alternative nominals."""

    name: str
    unit: str
    nominal: float
    spacing: Spacing
    stress_multipliers: tuple[float, float]
    conventions: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        lo, hi = self.stress_multipliers
        if not 0 < lo < 1 < hi:
            raise ValueError(f"{self.name}: stress multipliers must bracket 1, got {lo}, {hi}")
        if self.spacing not in ("linear", "log"):
            raise ValueError(f"{self.name}: spacing must be 'linear' or 'log'")

    def centre(self, convention: str | None = None) -> float:
        """The nominal value, or the named convention's value."""
        if convention is None:
            return self.nominal
        if convention not in self.conventions:
            raise KeyError(f"{self.name} has no convention {convention!r}")
        return self.conventions[convention]

    def grid(self, n: int, convention: str | None = None) -> NDArray[np.float64]:
        """``n`` increasing values between the two multipliers of the centre value."""
        centre = self.centre(convention)
        lo, hi = (centre * m for m in self.stress_multipliers)
        if self.spacing == "log":
            return np.geomspace(lo, hi, n)
        return np.linspace(lo, hi, n)


def training_indices(n: int, fraction: float) -> tuple[int, int]:
    """``(start, stop)`` of the middle ``fraction`` of an ``n``-point grid; the tails are equal."""
    tail = round(n * (1 - fraction) / 2)
    return tail, n - tail


def evaluation_sets(
    grid: NDArray[np.float64], fraction: float
) -> dict[EvaluationSet, NDArray[np.float64]]:
    """The four evaluation sets of a grid.

    The in-distribution set is the middle ``fraction`` of the grid, the training values. The
    interpolation set holds the midpoints between consecutive training values, geometric midpoints
    on a log-spaced grid, so its values lie strictly inside the training range without being
    training values. The two tails are the grid values outside the training range.
    """
    start, stop = training_indices(grid.size, fraction)
    training = grid[start:stop]
    steps, log_steps = np.diff(grid), np.diff(np.log(grid))
    log_spaced = np.allclose(log_steps, log_steps[0]) and not np.allclose(steps, steps[0])
    interpolation = (
        np.sqrt(training[:-1] * training[1:]) if log_spaced else (training[:-1] + training[1:]) / 2
    )
    return {
        "in_distribution": training,
        "interpolation": interpolation,
        "lower_tail": grid[:start],
        "upper_tail": grid[stop:],
    }


@dataclass(frozen=True, slots=True)
class Contexts:
    """Every coefficient the experiments vary, with the shared grid rule."""

    grid_size: int
    training_fraction: float
    coefficients: Mapping[str, ContextSpec]

    def __post_init__(self) -> None:
        if not 0 < self.training_fraction < 1:
            raise ValueError("training_fraction must lie strictly between 0 and 1")
        start, stop = training_indices(self.grid_size, self.training_fraction)
        if not 0 < start < stop < self.grid_size:
            raise ValueError("the grid must leave a non-empty training range and two tails")

    def __getitem__(self, name: str) -> ContextSpec:
        if name not in self.coefficients:
            raise KeyError(f"unknown context {name!r}; known: {sorted(self.coefficients)}")
        return self.coefficients[name]

    def grid(self, name: str, convention: str | None = None) -> NDArray[np.float64]:
        return self[name].grid(self.grid_size, convention)

    def evaluation_sets(
        self, name: str, convention: str | None = None
    ) -> dict[EvaluationSet, NDArray[np.float64]]:
        return evaluation_sets(self.grid(name, convention), self.training_fraction)

    def training_values(self, name: str, convention: str | None = None) -> NDArray[np.float64]:
        return self.evaluation_sets(name, convention)["in_distribution"]

    def training_range(self, name: str, convention: str | None = None) -> tuple[float, float]:
        """``(lo, hi)`` of the training values, the range a conditioned policy's input is scaled by."""
        values = self.training_values(name, convention)
        return float(values.min()), float(values.max())


@dataclass(frozen=True, slots=True)
class Weather:
    """The station, the season window and the years of each role."""

    station: int
    directory: str
    start_day: float
    season_days: float
    training_years: tuple[int, ...]
    validation_years: tuple[int, ...]
    test_years: tuple[int, ...]

    def __post_init__(self) -> None:
        roles = (set(self.training_years), set(self.validation_years), set(self.test_years))
        if any(a & b for i, a in enumerate(roles) for b in roles[i + 1 :]):
            raise ValueError("training, validation and test years must be disjoint")

    @property
    def years(self) -> tuple[int, ...]:
        return (*self.training_years, *self.validation_years, *self.test_years)

    def source_name(self, year: int) -> str:
        return f"knmi_{self.station}_{year}"

    def files(self, data_dir: str | Path) -> dict[str, dict[str, Any]]:
        """The ``weather.files`` block of a package experiment spec, for every year used."""
        return {
            self.source_name(y): {
                "path": str(Path(data_dir) / self.directory / f"{self.source_name(y)}.csv"),
                "epoch_day": 1.0,
            }
            for y in self.years
        }

    def sources(self, role: Role) -> list[str]:
        years = {
            "training": self.training_years,
            "validation": self.validation_years,
            "test": self.test_years,
        }[role]
        return [self.source_name(y) for y in years]


@dataclass(frozen=True, slots=True)
class Analysis:
    """How paired differences are judged: the equivalence margin in profit, as a fraction of the
    mean seasonal profit on the validation years of the blind per-season policy of
    ``profit_margin_coefficient``."""

    profit_margin_fraction: float
    profit_margin_coefficient: str

    def __post_init__(self) -> None:
        if not 0 < self.profit_margin_fraction < 1:
            raise ValueError("the profit margin fraction must lie strictly between 0 and 1")


@dataclass(frozen=True, slots=True)
class Training:
    """How every policy is trained and how its checkpoint is selected."""

    seeds: tuple[int, ...]
    algorithm: str
    total_timesteps: int
    checkpoint_every: int
    n_envs: int
    normalize_obs: bool
    action_noise_sigma: float
    algo_kwargs: Mapping[str, Any]
    env: Mapping[str, Any]
    selection_episode_seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be non-empty and distinct")
        if not 0 < self.checkpoint_every <= self.total_timesteps:
            raise ValueError("checkpoint_every must lie in (0, total_timesteps]")
        if not self.selection_episode_seeds:
            raise ValueError("selection needs at least one episode seed")


def read_config(path: str | Path) -> dict[str, Any]:
    """A YAML configuration file as a mapping."""
    return _read(Path(path))


def _read(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a mapping")
    return data


def _load_contexts(path: Path) -> Contexts:
    d = _read(path)
    coefficients = {
        name: ContextSpec(
            name=name,
            unit=str(c["unit"]),
            nominal=float(c["nominal"]),
            spacing=c["spacing"],
            stress_multipliers=(
                float(c["stress_multipliers"][0]),
                float(c["stress_multipliers"][1]),
            ),
            conventions=MappingProxyType(
                {k: float(v) for k, v in (c.get("conventions") or {}).items()}
            ),
        )
        for name, c in d["coefficients"].items()
    }
    return Contexts(
        grid_size=int(d["grid_size"]),
        training_fraction=float(d["training_fraction"]),
        coefficients=MappingProxyType(coefficients),
    )


def _load_weather(path: Path) -> Weather:
    d = _read(path)
    return Weather(
        station=int(d["station"]),
        directory=str(d["directory"]),
        start_day=float(d["start_day"]),
        season_days=float(d["season_days"]),
        training_years=tuple(int(y) for y in d["training_years"]),
        validation_years=tuple(int(y) for y in d["validation_years"]),
        test_years=tuple(int(y) for y in d["test_years"]),
    )


def _load_analysis(path: Path) -> Analysis:
    d = _read(path)
    return Analysis(
        profit_margin_fraction=float(d["equivalence"]["profit_fraction"]),
        profit_margin_coefficient=str(d["equivalence"]["coefficient"]),
    )


def training_from_dict(d: Mapping[str, Any]) -> Training:
    """The training protocol from the mapping ``training.yaml`` holds."""
    return Training(
        seeds=tuple(int(s) for s in d["seeds"]),
        algorithm=str(d["algorithm"]),
        total_timesteps=int(d["total_timesteps"]),
        checkpoint_every=int(d["checkpoint_every"]),
        n_envs=int(d["n_envs"]),
        normalize_obs=bool(d["normalize_obs"]),
        action_noise_sigma=float(d["action_noise_sigma"]),
        algo_kwargs=MappingProxyType(dict(d["algo_kwargs"])),
        env=MappingProxyType(dict(d["env"])),
        selection_episode_seeds=tuple(int(s) for s in d["selection"]["per_step_episode_seeds"]),
    )


def _load_training(path: Path) -> Training:
    return training_from_dict(_read(path))


@cache
def _packaged_contexts() -> Contexts:
    return _load_contexts(config_path("protocol", "contexts.yaml"))


@cache
def _packaged_weather() -> Weather:
    return _load_weather(config_path("protocol", "weather.yaml"))


@cache
def _packaged_analysis() -> Analysis:
    return _load_analysis(config_path("protocol", "analysis.yaml"))


@cache
def _packaged_training() -> Training:
    return _load_training(config_path("protocol", "training.yaml"))


def load_contexts(path: str | Path | None = None) -> Contexts:
    """The contexts, from the packaged ``contexts.yaml`` or from ``path``."""
    return _packaged_contexts() if path is None else _load_contexts(Path(path))


def load_weather(path: str | Path | None = None) -> Weather:
    """The weather protocol, from the packaged ``weather.yaml`` or from ``path``."""
    return _packaged_weather() if path is None else _load_weather(Path(path))


def load_analysis(path: str | Path | None = None) -> Analysis:
    """The analysis rules, from the packaged ``analysis.yaml`` or from ``path``."""
    return _packaged_analysis() if path is None else _load_analysis(Path(path))


def load_training(path: str | Path | None = None) -> Training:
    """The training protocol, from the packaged ``training.yaml`` or from ``path``."""
    return _packaged_training() if path is None else _load_training(Path(path))
