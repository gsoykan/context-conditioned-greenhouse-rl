"""Training: what one trained policy is, the spec that trains it, and how its checkpoint is selected.

A :class:`PolicyRun` names one trained policy by the coefficients that vary, the regime they vary
under, the coefficients whose values the policy receives, and the training seed. Several experiments
share a run (the regime experiment's per-season policies are also the screen's and the
identification experiment's), so a run is trained once and found by its name under one runs
directory.

Each run directory holds what ``lettuce_greenhouse_gym`` writes (``spec.yaml``, ``run.json``,
``model.zip``, ``vecnormalize.pkl``, ``checkpoints/``) and ``selection.json``, the score of every
candidate on the validation years and the one chosen. Every later evaluation uses the chosen
candidate and never selects again.
"""

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from lettuce_greenhouse_gym.experiment import (
    CallableSpec,
    ExperimentSpec,
    ParameterSpec,
    TrainSpec,
    WeatherLoaderSpec,
    WeatherSpec,
    from_dict,
    load_yaml,
    to_dict,
)

from .protocol import Training, load_contexts, load_training, load_weather
from .records import REGIMES, Regime

Policy = Literal["blind", "history", "conditioned"]
"""What a single-coefficient policy receives about the coefficient: nothing (a constant input), its
recent observations, or the true value."""

SELECTION_FILE = "selection.json"


@dataclass(frozen=True, slots=True)
class PolicyRun:
    """One trained policy.

    ``coefficients`` vary under ``regime``; the policy receives the true values of those in
    ``receives`` and a constant input for the others. ``history`` replaces the coefficient input by
    the stacked recent observations. ``convention`` selects an alternative nominal value of a
    single coefficient (the leakage rate has two).
    """

    coefficients: tuple[str, ...]
    regime: Regime
    receives: tuple[str, ...]
    seed: int
    convention: str | None = None
    history: bool = False

    def __post_init__(self) -> None:
        contexts = load_contexts()
        if not self.coefficients or len(set(self.coefficients)) != len(self.coefficients):
            raise ValueError("coefficients must be non-empty and distinct")
        unknown = set(self.coefficients) - set(contexts.coefficients)
        if unknown:
            raise ValueError(f"unknown coefficients {sorted(unknown)}")
        if self.regime not in REGIMES:
            raise ValueError(f"regime must be one of {REGIMES}")
        if not set(self.receives) <= set(self.coefficients):
            raise ValueError("a policy can only receive coefficients that vary")
        if self.history and self.receives:
            raise ValueError("a history policy receives no coefficient")
        several = len(self.coefficients) > 1
        if several and (self.regime != "per_season" or self.history or self.convention):
            raise ValueError("several coefficients vary per season only, without history")
        if self.convention is not None:
            contexts[self.coefficients[0]].centre(self.convention)

    @classmethod
    def single(
        cls,
        coefficient: str,
        regime: Regime,
        policy: Policy,
        seed: int,
        convention: str | None = None,
    ) -> "PolicyRun":
        """A policy for one varying coefficient."""
        if policy not in ("blind", "history", "conditioned"):
            raise ValueError(f"unknown policy {policy!r}")
        receives = (coefficient,) if policy == "conditioned" else ()
        return cls((coefficient,), regime, receives, seed, convention, policy == "history")

    @property
    def policy(self) -> str:
        """``blind``, ``history`` or ``conditioned`` (every varying coefficient received), or
        ``conditioned_on_<name>`` when only some are."""
        if self.history:
            return "history"
        if not self.receives:
            return "blind"
        if set(self.receives) == set(self.coefficients):
            return "conditioned"
        return "conditioned_on_" + "_and_".join(self.receives)

    @property
    def name(self) -> str:
        """The run directory's name, unique for every distinct run."""
        context = "-".join(self.coefficients)
        convention = f"_{self.convention}" if self.convention else ""
        return f"{context}{convention}_{self.regime}_{self.policy}_s{self.seed}"


# --- the spec --------------------------------------------------------------------------------------


def weather_spec() -> WeatherSpec:
    """Training on the training years, one drawn per season; the validation years for evaluation.

    Every KNMI year is named by source and read by :func:`ccgrl.data.knmi_weather`, so the spec
    holds no path. Which seasons a policy is reported on is chosen at evaluation and never reaches
    this spec.
    """
    w = load_weather()
    loaders = {
        w.source_name(y): WeatherLoaderSpec(
            "ccgrl.data:knmi_weather", {"source": w.source_name(y)}
        )
        for y in w.years
    }
    return WeatherSpec(
        source=tuple(w.sources("training")),
        start_day=w.start_day,
        loaders=loaders,
        eval_source=tuple(w.sources("validation")),
    )


def provider_spec(
    coefficients: Sequence[str],
    *,
    convention: str | None = None,
    regime: Regime = "per_season",
    values: Sequence[float] | None = None,
) -> CallableSpec:
    """How ``coefficients`` are drawn: from their training values under ``regime``, or fixed at
    ``values``, one per coefficient."""
    kwargs: dict[str, Any]
    if len(coefficients) == 1:
        kwargs = {"name": coefficients[0], "per_step": regime == "per_step"}
        if convention:
            kwargs["convention"] = convention
        if values is not None:
            kwargs["values"] = [float(v) for v in values]
        return CallableSpec("ccgrl.context.providers:pool_provider", kwargs)
    if regime != "per_season" or convention:
        raise ValueError("several coefficients vary per season only, at their nominal centres")
    kwargs = {"names": list(coefficients)}
    if values is not None:
        kwargs["values"] = [float(v) for v in values]
    return CallableSpec("ccgrl.context.providers:product_pool_provider", kwargs)


def observation_specs(run: PolicyRun) -> tuple[CallableSpec, ...]:
    """The wrappers that give the policy its input about the context."""
    module = "ccgrl.context.observation"
    kwargs: dict[str, Any]
    if len(run.coefficients) > 1:
        kwargs = {"names": list(run.coefficients), "conditioned": list(run.receives)}
        return (CallableSpec(f"{module}:multi_context_observation", kwargs),)
    if run.history:
        return (CallableSpec(f"{module}:history_observation"),)
    if not run.receives:
        return (CallableSpec(f"{module}:blind_observation"),)
    kwargs = {"name": run.coefficients[0]}
    if run.convention:
        kwargs["convention"] = run.convention
    return (CallableSpec(f"{module}:conditioned_observation", kwargs),)


def training_spec(run: PolicyRun, training: Training | None = None) -> ExperimentSpec:
    """The complete, path-free description of one training run."""
    t = load_training() if training is None else training
    return ExperimentSpec(
        env=from_dict({"env": copy.deepcopy(dict(t.env))}).env,
        weather=weather_spec(),
        parameters=ParameterSpec(
            provider=provider_spec(run.coefficients, convention=run.convention, regime=run.regime)
        ),
        wrappers=observation_specs(run),
        train=TrainSpec(
            algo=t.algorithm,
            total_timesteps=t.total_timesteps,
            n_envs=t.n_envs,
            seed=run.seed,
            normalize_obs=t.normalize_obs,
            algo_kwargs=copy.deepcopy(dict(t.algo_kwargs)),
            action_noise_sigma=t.action_noise_sigma,
            log_dir="runs",
            run_name=run.name,
            checkpoint_every=t.checkpoint_every,
        ),
    )


def check_run_dir(run: PolicyRun, run_dir: Path, training: Training | None = None) -> None:
    """Refuse a run directory whose recorded spec is not the one ``run`` and ``training`` give,
    such as a short test run evaluated as if it were a full one."""
    recorded = run_dir / "spec.yaml"
    if not recorded.exists():
        raise FileNotFoundError(f"{run_dir} holds no trained run (no spec.yaml)")
    if to_dict(load_yaml(recorded)) != to_dict(training_spec(run, training)):
        raise ValueError(
            f"{recorded} differs from the spec of {run.name}: it was trained with other settings"
        )


# --- training ----------------------------------------------------------------------------------


def train(
    run: PolicyRun, runs_dir: str | Path, training: Training | None = None, *, threads: int = 2
) -> Path:
    """Train ``run`` into ``<runs_dir>/<run name>``; a run whose model exists is left untouched.

    ``threads`` caps PyTorch's intra-op threads. The paper's runs used two, with several runs in
    parallel; the thread count can change the last digits of a result.
    """
    import torch
    from lettuce_greenhouse_gym.train.sb3 import train as train_sb3

    run_dir = Path(runs_dir) / run.name
    if (run_dir / "model.zip").exists():
        check_run_dir(run, run_dir, training)
        return run_dir
    torch.set_num_threads(threads)
    train_sb3(training_spec(run, training), run_dir=run_dir)
    return run_dir


# --- checkpoint selection --------------------------------------------------------------------------


def load_policy(
    spec: ExperimentSpec, model_path: Path, stats_path: Path | None
) -> tuple[Any, Any]:
    """An SB3 model and its observation-normalisation statistics, ready for evaluation."""
    import stable_baselines3
    from lettuce_greenhouse_gym.experiment import apply_wrappers, build_env
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    algorithm = getattr(stable_baselines3, spec.train.algo.upper())
    model = algorithm.load(model_path, device=spec.train.device)
    if stats_path is None:
        return model, None
    dummy = DummyVecEnv([lambda: apply_wrappers(spec, build_env(spec, "eval"))])
    vecnormalize = VecNormalize.load(str(stats_path), dummy)
    vecnormalize.training = False
    return model, vecnormalize


def candidates(run_dir: Path) -> list[tuple[str, Path, Path]]:
    """The final model, then every saved checkpoint, as ``(label, model, statistics)``."""
    out = [("final", run_dir / "model.zip", run_dir / "vecnormalize.pkl")]
    for model_path in sorted((run_dir / "checkpoints").glob("model_*_steps.zip")):
        steps = model_path.stem.split("_")[1]
        stats = run_dir / "checkpoints" / f"model_vecnormalize_{steps}_steps.pkl"
        if stats.exists():
            out.append((steps, model_path, stats))
    return out


def selection_seasons(
    run: PolicyRun, training: Training | None = None
) -> list[tuple[ExperimentSpec, int]]:
    """The seasons a candidate is scored on, as ``(spec, episode seed)``: the validation years with
    the coefficients fixed at the first, middle and last training value (per-season regime) or
    redrawn under the selection seeds (per-step regime). Never the test years."""
    t = load_training() if training is None else training
    spec = training_spec(run, t)
    contexts, w = load_contexts(), load_weather()
    values = [contexts.training_values(c, run.convention).tolist() for c in run.coefficients]
    points = [[v[0] for v in values], [v[len(v) // 2] for v in values], [v[-1] for v in values]]
    out: list[tuple[ExperimentSpec, int]] = []
    for source in w.sources("validation"):
        weather = replace(spec.weather, eval_source=source)
        if run.regime == "per_season":
            for point in points:
                provider = provider_spec(run.coefficients, convention=run.convention, values=point)
                parameters = ParameterSpec(provider=provider)
                out.append((replace(spec, weather=weather, parameters=parameters), 0))
        else:
            out += [(replace(spec, weather=weather), k) for k in t.selection_episode_seeds]
    return out


def select(run: PolicyRun, runs_dir: str | Path, training: Training | None = None) -> str:
    """Score every candidate of a trained run on the validation seasons, write ``selection.json``
    and return the chosen label (``final`` or a step count). The highest mean return wins; on a tie,
    the earlier candidate in :func:`candidates` order."""
    from lettuce_greenhouse_gym.train.sb3 import evaluate

    run_dir = Path(runs_dir) / run.name
    check_run_dir(run, run_dir, training)
    spec = training_spec(run, training)
    seasons = selection_seasons(run, training)
    scores: dict[str, float] = {}
    for label, model_path, stats in candidates(run_dir):
        model, vecnormalize = load_policy(spec, model_path, stats)
        returns = [
            evaluate(model, s, vecnormalize=vecnormalize, seed=k).total_return for s, k in seasons
        ]
        scores[label] = float(np.mean(returns))
    chosen = max(scores, key=lambda k: scores[k])
    text = json.dumps({"selected": chosen, "scores": scores}, indent=2) + "\n"
    (run_dir / SELECTION_FILE).write_text(text)
    return chosen


def selected_policy(
    run: PolicyRun, runs_dir: str | Path, training: Training | None = None
) -> tuple[Any, Any, str]:
    """``(model, statistics, label)`` of the candidate ``selection.json`` records."""
    run_dir = Path(runs_dir) / run.name
    check_run_dir(run, run_dir, training)
    recorded = run_dir / SELECTION_FILE
    if not recorded.exists():
        raise FileNotFoundError(f"{run.name} has no {SELECTION_FILE}; run `ccgrl select` first")
    label = str(json.loads(recorded.read_text())["selected"])
    if label == "final":
        model_path, stats = run_dir / "model.zip", run_dir / "vecnormalize.pkl"
    else:
        model_path = run_dir / "checkpoints" / f"model_{label}_steps.zip"
        stats = run_dir / "checkpoints" / f"model_vecnormalize_{label}_steps.pkl"
    model, vecnormalize = load_policy(
        training_spec(run, training), model_path, stats if stats.exists() else None
    )
    return model, vecnormalize, label
