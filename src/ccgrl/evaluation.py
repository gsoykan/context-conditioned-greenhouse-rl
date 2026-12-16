"""Evaluation: a controller on the reported seasons, one record per season.

A :class:`PolicyEvaluation` says how one trained policy is evaluated: under which regime, on which
evaluation sets, and whether it receives the true coefficients or an online estimate of them
(:class:`Estimation`). A :class:`ControllerEvaluation` does the same for a model-based reference
controller. Under the per-season regime a season fixes the coefficients, at one value of an
evaluation set or at one point of a grid the experiment gives; under the per-step regime the
coefficient is redrawn from the training values before every step, and the episode seed fixes the
sequence of draws, so controllers compared under the same seed meet the same draws and the same
weather. A trained policy is evaluated with the checkpoint that selection chose. The seasons run on
the weather of one evaluation role: the validation years or the test years.

Records are written one file per season under ``<records>/<experiment>.<role>/`` as they are
produced, so an interrupted evaluation resumes where it stopped; :func:`pack_records` collects them
into ``<records>/<experiment>.<role>.jsonl.gz``.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from lettuce_greenhouse_gym.baselines import EpisodeLog
from lettuce_greenhouse_gym.experiment import (
    CallableSpec,
    ExperimentSpec,
    ParameterSpec,
    build_env,
    from_dict,
)
from lettuce_greenhouse_gym.variables.states import STATE

from .controllers import (
    HORIZON,
    N_SCENARIOS,
    REFERENCES,
    EstimatedParameterMPC,
    Reference,
    reference_controller,
)
from .estimation import settled_errors
from .protocol import (
    EVALUATION_SETS,
    EvaluationRole,
    EvaluationSet,
    Training,
    load_contexts,
    load_training,
    load_weather,
)
from .records import REGIMES, EvaluationRecord, Regime, load, pack
from .training import (
    PolicyRun,
    provider_spec,
    selected_policy,
    training_spec,
    weather_spec,
)


@dataclass(frozen=True, slots=True)
class Season:
    """One evaluated season: the weather source, the evaluation set, the coefficient values (one
    per varying coefficient, or ``None`` when they are redrawn every step) and the episode seed."""

    source: str
    evaluation_set: EvaluationSet
    values: tuple[float, ...] | None
    episode_seed: int


@dataclass(frozen=True, slots=True)
class Estimation:
    """An online estimate of the coefficients in place of their true values.

    The estimate is refitted over the last ``window`` transitions after every step
    (:class:`~ccgrl.estimation.OnlineEstimator`); ``sensor_sd`` adds Gaussian noise of that standard
    deviation, in the state's unit, to the named state measurements the estimator reads.
    """

    window: int
    sensor_sd: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ValueError("the estimation window needs at least two transitions")
        unknown = set(self.sensor_sd) - set(STATE.names)
        if unknown:
            raise ValueError(f"unknown states {sorted(unknown)}; states are {STATE.names}")
        if any(sd < 0.0 for sd in self.sensor_sd.values()):
            raise ValueError("sensor noise must be non-negative")

    @property
    def label(self) -> str:
        """``w<window>`` and the noise of each noisy measurement, unique for distinct settings."""
        noise = "".join(f"_{name}{sd:g}" for name, sd in sorted(self.sensor_sd.items()) if sd)
        return f"w{self.window}{noise}"

    def settings(self) -> dict[str, Any]:
        return {"window": self.window, "sensor_sd": dict(sorted(self.sensor_sd.items()))}


def _check_seasons(
    coefficients: Sequence[str],
    regime: Regime,
    evaluation_sets: Sequence[str],
    grid: Sequence[Sequence[float]],
    episode_seeds: int,
) -> None:
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}")
    unknown = set(evaluation_sets) - set(EVALUATION_SETS)
    if unknown or not evaluation_sets:
        raise ValueError(f"evaluation sets must be among {EVALUATION_SETS}")
    if episode_seeds < 1:
        raise ValueError("episode_seeds must be positive")
    if regime == "per_step" and (tuple(evaluation_sets) != ("in_distribution",) or grid):
        raise ValueError("per-step seasons redraw the training values only")
    if len(coefficients) > 1 and not grid:
        raise ValueError("several coefficients are evaluated on a grid of their values")
    if any(len(point) != len(coefficients) for point in grid):
        raise ValueError("every grid point needs one value per coefficient")


def _seasons(
    coefficients: Sequence[str],
    convention: str | None,
    regime: Regime,
    evaluation_sets: Sequence[EvaluationSet],
    grid: Sequence[tuple[float, ...]],
    episode_seeds: int,
    role: EvaluationRole,
) -> Iterator[Season]:
    contexts = load_contexts()
    for source in load_weather().sources(role):
        if regime == "per_step":
            for k in range(episode_seeds):
                yield Season(source, "in_distribution", None, k)
        elif grid:
            for point in grid:
                yield Season(source, "in_distribution", tuple(point), 0)
        else:
            for evaluation_set in evaluation_sets:
                for value in contexts.evaluation_sets(coefficients[0], convention)[evaluation_set]:
                    yield Season(source, evaluation_set, (float(value),), 0)


def _where(season: Season) -> str:
    if season.values is None:
        return f"draws{season.episode_seed}"
    return "v" + "_".join(f"{v:.6g}" for v in season.values)


def plant_spec(
    coefficients: Sequence[str],
    convention: str | None,
    values: Sequence[float],
    source: str,
    training: Training | None = None,
) -> ExperimentSpec:
    """The evaluation environment of the training protocol with the coefficients fixed at
    ``values``, on the weather ``source``."""
    t = load_training() if training is None else training
    return ExperimentSpec(
        env=from_dict({"env": dict(t.env)}).env,
        weather=replace(weather_spec(), eval_source=source),
        parameters=ParameterSpec(
            provider=provider_spec(coefficients, convention=convention, values=values)
        ),
    )


def identification_metrics(
    log: EpisodeLog, names: Sequence[str], truth: Sequence[float], *, from_controller: bool
) -> dict[str, float]:
    """``id_error_settled``, the identification error after the window has settled, averaged over
    the coefficients, and ``id_error_settled_<name>`` per coefficient when there are several.

    The estimates are read from each step's ``info``: the controller's step information for an
    estimated MPC, the environment's for an estimated policy."""
    steps = [info["controller"] if from_controller else info for info in log.info]
    estimates = [[step["estimate"][n] for n in names] for step in steps]
    errors = settled_errors(estimates, truth)
    out = {"id_error_settled": errors[0] if len(errors) == 1 else float(np.mean(errors))}
    if len(errors) > 1:
        out |= {f"id_error_settled_{n}": e for n, e in zip(names, errors, strict=True)}
    return out


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    """How one trained policy is evaluated.

    ``regime`` is the regime of the evaluated seasons, the run's own unless the evaluation crosses
    regimes. Under the per-season regime every value of each set in ``evaluation_sets`` is a
    season, or every point of ``grid`` when the experiment gives one (several coefficients always
    do); under the per-step regime the training values are redrawn every step, once for each of
    ``episode_seeds`` seeds. With ``estimation`` the policy receives online estimates instead of the
    true values; it must be a policy conditioned on every varying coefficient. With ``band_sides``
    the records also give the side of each climate band the season left it on.
    """

    run: PolicyRun
    regime: Regime
    evaluation_sets: tuple[EvaluationSet, ...] = ("in_distribution",)
    episode_seeds: int = 12
    grid: tuple[tuple[float, ...], ...] = ()
    estimation: Estimation | None = None
    band_sides: bool = False

    def __post_init__(self) -> None:
        _check_seasons(
            self.run.coefficients,
            self.regime,
            self.evaluation_sets,
            self.grid,
            self.episode_seeds,
        )
        if self.estimation is not None:
            if self.run.policy != "conditioned":
                raise ValueError("an estimate replaces the values a conditioned policy receives")
            if self.regime != "per_season":
                raise ValueError("estimated seasons fix the coefficients for the season")

    @property
    def controller(self) -> str:
        return "estimated" if self.estimation is not None else self.run.policy

    def seasons(self, role: EvaluationRole) -> Iterator[Season]:
        """Every season of this evaluation on the weather of ``role``, in a fixed order."""
        run = self.run
        return _seasons(
            run.coefficients,
            run.convention,
            self.regime,
            self.evaluation_sets,
            self.grid,
            self.episode_seeds,
            role,
        )

    @property
    def label(self) -> str:
        """The run, the regime if crossed and the estimation settings if estimated."""
        crossed = "" if self.regime == self.run.regime else f".under_{self.regime}"
        estimated = "" if self.estimation is None else f".estimated_{self.estimation.label}"
        return f"{self.run.name}{crossed}{estimated}"

    def run_id(self, season: Season) -> str:
        """Unique within an experiment and role: the label and the season."""
        return f"{self.label}.{season.source}.{_where(season)}"

    def season_spec(self, season: Season, training: Training | None = None) -> ExperimentSpec:
        """The evaluation spec of one season: the run's training spec with the season's weather
        and coefficient values, and the estimate in place of the true value if estimating."""
        return self._spec(training_spec(self.run, training), season)

    def _spec(self, spec: ExperimentSpec, season: Season) -> ExperimentSpec:
        run = self.run
        provider = provider_spec(
            run.coefficients, convention=run.convention, regime=self.regime, values=season.values
        )
        out = replace(
            spec,
            weather=replace(spec.weather, eval_source=season.source),
            parameters=ParameterSpec(provider=provider),
        )
        if self.estimation is None:
            return out
        kwargs: dict[str, Any] = {
            "names": list(run.coefficients),
            "window": self.estimation.window,
            "sensor_sd": dict(sorted(self.estimation.sensor_sd.items())),
        }
        if run.convention:
            kwargs["convention"] = run.convention
        wrapper = CallableSpec("ccgrl.context.observation:estimated_observation", kwargs)
        return replace(out, wrappers=(wrapper,))

    def records(
        self,
        seasons: Sequence[Season],
        *,
        experiment: str,
        runs_dir: str | Path,
        training: Training | None = None,
    ) -> Iterator[EvaluationRecord]:
        """Evaluate ``seasons`` and yield one record each."""
        from lettuce_greenhouse_gym.train.sb3 import evaluate

        run = self.run
        model, vecnormalize, checkpoint = selected_policy(run, runs_dir, training)
        spec = training_spec(run, training)
        single = len(run.coefficients) == 1
        for season in seasons:
            eval_spec = self._spec(spec, season)
            log = evaluate(model, eval_spec, vecnormalize=vecnormalize, seed=season.episode_seed)
            values = season.values
            record = EvaluationRecord.from_log(
                log,
                eval_spec.env,
                band_sides=self.band_sides,
                run_id=self.run_id(season),
                experiment=experiment,
                controller=self.controller,
                seed=run.seed,
                checkpoint=checkpoint,
                episode_seed=season.episode_seed,
                coefficient=run.coefficients[0] if single else None,
                convention=run.convention,
                regime=self.regime,
                trained_under=run.regime,
                evaluation_set=season.evaluation_set,
                test_value=values[0] if single and values is not None else None,
                context=None
                if single or values is None
                else dict(zip(run.coefficients, values, strict=True)),
                settings=None if self.estimation is None else self.estimation.settings(),
            )
            if self.estimation is not None and values is not None:
                ident = identification_metrics(
                    log, run.coefficients, values, from_controller=False
                )
                record = replace(record, metrics={**record.metrics, **ident})
            yield record


@dataclass(frozen=True, slots=True)
class ControllerEvaluation:
    """How one model-based reference controller is evaluated: per season, on every value of
    ``coefficient`` in each set in ``evaluation_sets``. ``estimation`` configures
    ``estimated_mpc`` and is required for it alone."""

    controller: Reference
    coefficient: str
    convention: str | None = None
    evaluation_sets: tuple[EvaluationSet, ...] = ("in_distribution",)
    horizon: int = HORIZON
    estimation: Estimation | None = None

    def __post_init__(self) -> None:
        if self.controller not in REFERENCES:
            raise ValueError(f"unknown reference controller {self.controller!r}")
        _check_seasons((self.coefficient,), "per_season", self.evaluation_sets, (), 1)
        if (self.controller == "estimated_mpc") != (self.estimation is not None):
            raise ValueError("an estimation configures estimated_mpc and nothing else")
        if self.convention is not None:
            load_contexts()[self.coefficient].centre(self.convention)

    @property
    def label(self) -> str:
        """The coefficient, the controller and the estimation settings if estimated."""
        convention = f"_{self.convention}" if self.convention else ""
        estimated = "" if self.estimation is None else f"_{self.estimation.label}"
        return f"{self.coefficient}{convention}_{self.controller}{estimated}"

    def seasons(self, role: EvaluationRole) -> Iterator[Season]:
        return _seasons(
            (self.coefficient,), self.convention, "per_season", self.evaluation_sets, (), 1, role
        )

    def run_id(self, season: Season) -> str:
        return f"{self.label}.{season.source}.{_where(season)}"

    def settings(self) -> dict[str, Any]:
        out: dict[str, Any] = {"horizon": self.horizon}
        if self.controller == "scenario_mpc":
            out["n_scenarios"] = N_SCENARIOS
        if self.estimation is not None:
            out |= self.estimation.settings()
        return out

    def records(
        self,
        seasons: Sequence[Season],
        *,
        experiment: str,
        runs_dir: str | Path,
        training: Training | None = None,
    ) -> Iterator[EvaluationRecord]:
        """Evaluate ``seasons`` and yield one record each. ``runs_dir`` is unused: a reference
        controller is not trained."""
        from lettuce_greenhouse_gym.baselines import run_episode

        names = (self.coefficient,)
        for season in seasons:
            if season.values is None:
                raise ValueError("a reference controller runs on fixed coefficient values")
            (value,) = season.values
            spec = plant_spec(names, self.convention, season.values, season.source, training)
            env = build_env(spec, "eval")
            controller = reference_controller(
                self.controller,
                self.coefficient,
                value,
                convention=self.convention,
                horizon=self.horizon,
                window=None if self.estimation is None else self.estimation.window,
                sensor_sd=None if self.estimation is None else self.estimation.sensor_sd,
            )
            log = run_episode(env, controller, seed=season.episode_seed)
            record = EvaluationRecord.from_log(
                log,
                env.config,
                run_id=self.run_id(season),
                experiment=experiment,
                controller=self.controller,
                episode_seed=season.episode_seed,
                coefficient=self.coefficient,
                convention=self.convention,
                regime="per_season",
                evaluation_set=season.evaluation_set,
                test_value=value,
                settings=self.settings(),
            )
            if isinstance(controller, EstimatedParameterMPC):
                extra = identification_metrics(log, names, season.values, from_controller=True)
                record = replace(record, metrics={**record.metrics, **extra})
            yield record


Evaluation = PolicyEvaluation | ControllerEvaluation
"""Anything an experiment evaluates."""


def records_dir(root: str | Path, experiment: str, role: EvaluationRole) -> Path:
    """Where the per-season records of ``experiment`` on ``role`` are written."""
    return Path(root) / f"{experiment}.{role}"


def evaluate(
    evaluation: Evaluation,
    *,
    experiment: str,
    role: EvaluationRole,
    runs_dir: str | Path,
    records_root: str | Path,
    training: Training | None = None,
) -> int:
    """Evaluate every season of ``evaluation`` not yet recorded; returns the number evaluated."""
    out_dir = records_dir(records_root, experiment, role)
    pending = [
        s
        for s in evaluation.seasons(role)
        if not (out_dir / f"{evaluation.run_id(s)}.json").exists()
    ]
    if not pending:
        return 0
    for record in evaluation.records(
        pending, experiment=experiment, runs_dir=runs_dir, training=training
    ):
        record.write(out_dir)
    return len(pending)


def pack_records(root: str | Path, experiment: str, role: EvaluationRole) -> Path:
    """Collect the per-season records of ``experiment`` on ``role`` into one ``.jsonl.gz`` file."""
    path = Path(root) / f"{experiment}.{role}.jsonl.gz"
    return pack(load(records_dir(root, experiment, role)), path)
