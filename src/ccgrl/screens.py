"""Pre-training screens: for which coefficients is conditioning worth training for?

Four screens, all on the same plant and the same ten-day weather window, each comparing the plant
with the coefficient at ``(1 - delta)`` and ``(1 + delta)`` times its nominal value:

(a) **profit sensitivity**: the relative change in ten-day profit per relative change in the
    coefficient under a fixed mid-range control, an open-loop sensitivity;
(b) **control shift**: how far the first control of the parameter-matched MPC moves between the two
    perturbed plants, as a fraction of each actuator's range, averaged over representative states;
(c) **controller-mismatch loss**: the return the parameter-matched MPC gains over the nominal MPC on
    the perturbed plants, averaged over both; the screen the screening rule thresholds;
(d) **decision regret**: at the representative states, the return under the true coefficient of
    the best constant control minus that of the control that was best under the nominal value.

The representative states are snapshots at evenly spaced times along one season of the nominal
plant under the grower heuristic. The definitions are those of the paper's appendix on the screens.
"""

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from lettuce_greenhouse_gym import (
    MODEL_COEFFS,
    EnvConfig,
    EnvState,
    FixedParameterProvider,
    FixedWeatherSampler,
    LettuceGreenhouseEnv,
    ParameterSet,
    WeatherScenario,
)
from lettuce_greenhouse_gym.baselines import (
    ConstantControl,
    GrowerHeuristic,
    MPCSettings,
    NominalMPC,
    run_episode,
)
from lettuce_greenhouse_gym.rewards import economic_stage_reward
from numpy.typing import NDArray

from .protocol import load_contexts
from .records import season_metrics


@dataclass(frozen=True, slots=True)
class ScreenSettings:
    """The plant, weather window and perturbation every screen shares; see ``screen.yaml``."""

    source: str = "bleiswijk_2014"
    start_day: float = 39.0
    days: float = 10.0
    perturbation: float = 0.2
    horizon: int = 6
    representative_states: int = 8
    rollout_steps: int = 12
    candidate_levels: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    fixed_control: tuple[float, ...] = (0.6, 3.75, 75.0)
    threshold: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 < self.perturbation < 1.0:
            raise ValueError("the perturbation must lie in (0, 1)")
        if self.days <= 0 or self.horizon < 1 or self.rollout_steps < 1:
            raise ValueError("days, horizon and rollout_steps must be positive")
        if self.representative_states < 1 or not self.candidate_levels:
            raise ValueError("at least one representative state and one candidate level")

    @classmethod
    def from_config(cls, d: Mapping[str, Any]) -> "ScreenSettings":
        weather = d["weather"]
        return cls(
            source=str(weather["source"]),
            start_day=float(weather["start_day"]),
            days=float(weather["days"]),
            perturbation=float(d["perturbation"]),
            horizon=int(d["horizon"]),
            representative_states=int(d["representative_states"]),
            rollout_steps=int(d["rollout_steps"]),
            candidate_levels=tuple(float(x) for x in d["candidate_levels"]),
            fixed_control=tuple(float(x) for x in d["fixed_control"]),
            threshold=float(d["threshold"]),
        )

    @property
    def factors(self) -> tuple[float, float]:
        return (1.0 - self.perturbation, 1.0 + self.perturbation)


@dataclass(frozen=True, slots=True)
class ScreenResult:
    """The four screens of one coefficient at its nominal value ``value``."""

    coefficient: str
    convention: str | None
    value: float
    profit_sensitivity: float
    control_shift: float
    mismatch_loss: float
    decision_regret: float


def predicts_gain(mismatch_loss: float, threshold: float) -> bool:
    """The screening rule: conditioning is predicted to raise return when the controller-mismatch
    loss is at least ``threshold``."""
    return mismatch_loss >= threshold


def _plant(parameters: ParameterSet, s: ScreenSettings) -> LettuceGreenhouseEnv:
    return LettuceGreenhouseEnv(
        EnvConfig(episode_days=s.days),
        parameter_provider=FixedParameterProvider(parameters),
        weather_sampler=FixedWeatherSampler(WeatherScenario(s.source, s.start_day)),
    )


def _perturbed(base: ParameterSet, name: str, factor: float) -> ParameterSet:
    return base.override(**{name: base.get(name) * factor})


def representative_states(s: ScreenSettings, seed: int = 0) -> list[EnvState]:
    """States at evenly spaced times along a grower-heuristic season on the nominal plant."""
    env = _plant(ParameterSet.from_defaults(MODEL_COEFFS), s)
    controller = GrowerHeuristic()
    obs, _ = env.reset(seed=seed)
    controller.reset(env)
    n_steps = env.config.n_steps
    picks = set(np.linspace(0, n_steps - 1, s.representative_states, dtype=int).tolist())
    states = []
    for k in range(n_steps):
        if k in picks:
            states.append(env.snapshot())
        obs, _, terminated, truncated, _ = env.step(
            env.encode_control(controller.control(obs, env))
        )
        if terminated or truncated:
            break
    return states


def profit_sensitivity(name: str, base: ParameterSet, s: ScreenSettings) -> float:
    """(a) Relative profit change per relative coefficient change, by central difference."""
    low, high = s.factors
    profits = {}
    for factor in (low, 1.0, high):
        env = _plant(_perturbed(base, name, factor), s)
        log = run_episode(env, ConstantControl(list(s.fixed_control)), seed=0)
        profits[factor] = season_metrics(log, env.config)["profit"]
    denominator = abs(profits[1.0]) if abs(profits[1.0]) > 1e-12 else 1e-12
    return (profits[high] - profits[low]) / (2 * s.perturbation) / denominator


def control_shift(
    name: str, base: ParameterSet, s: ScreenSettings, states: Sequence[EnvState]
) -> float:
    """(b) The parameter-matched MPC's first-control shift between the two perturbed plants."""
    env = _plant(base, s)
    env.reset(seed=0)
    lo, hi = env.config.effective_control_bounds()
    first: list[NDArray[np.float64]] = []
    for factor in s.factors:
        mpc = NominalMPC(MPCSettings(horizon=s.horizon, parameters=_perturbed(base, name, factor)))
        controls = []
        for state in states:
            obs = env.restore(state)
            mpc.reset(env)
            controls.append(mpc.control(obs, env))
        first.append(np.array(controls))
    u_minus, u_plus = first
    return float((np.abs(u_plus - u_minus) / (hi - lo)).mean())


def mismatch_loss(name: str, base: ParameterSet, s: ScreenSettings) -> float:
    """(c) Return of the parameter-matched minus the nominal MPC, averaged over both plants."""
    gains = []
    for factor in s.factors:
        truth = _perturbed(base, name, factor)
        env = _plant(truth, s)
        matched = run_episode(
            env, NominalMPC(MPCSettings(horizon=s.horizon, parameters=truth)), seed=0
        )
        nominal = run_episode(
            env, NominalMPC(MPCSettings(horizon=s.horizon, parameters=base)), seed=0
        )
        gains.append(
            season_metrics(matched, env.config)["return"]
            - season_metrics(nominal, env.config)["return"]
        )
    return float(np.mean(gains))


def _rollout_return(
    env: LettuceGreenhouseEnv,
    x0: NDArray[np.float64],
    u: NDArray[np.float64],
    c: NDArray[np.float64],
    weather: NDArray[np.float64],
) -> float:
    """The return of holding ``u`` from ``x0`` under coefficients ``c`` through ``weather``."""
    F, g, cfg = env.integrator, env.measurement, env.config
    x, total = np.asarray(x0, dtype=float), 0.0
    for k in range(weather.shape[1]):
        v = weather[:, k]
        x_next = np.asarray(F(x, u, v, c)).ravel()
        y_next = np.asarray(g(x_next)).ravel()
        total += float(economic_stage_reward(x, x_next, u, y_next, cfg.dt, cfg.reward, v))
        x = x_next
    return total


def decision_regret(
    name: str, base: ParameterSet, s: ScreenSettings, states: Sequence[EnvState]
) -> float:
    """(d) Regret of the control best under the nominal value, under the true value, over the
    representative states and both perturbed plants."""
    env = _plant(base, s)
    env.reset(seed=0)
    lo, hi = env.config.effective_control_bounds()
    candidates = [
        lo + np.array(levels) * (hi - lo)
        for levels in itertools.product(s.candidate_levels, repeat=3)
    ]
    regrets = []
    for state in states:
        env.restore(state)
        weather = env.weather_forecast(s.rollout_steps)
        nominal_returns = [
            _rollout_return(env, state.x, u, base.to_array(), weather) for u in candidates
        ]
        best_nominal = int(np.argmax(nominal_returns))
        for factor in s.factors:
            c = _perturbed(base, name, factor).to_array()
            true_returns = np.array(
                [_rollout_return(env, state.x, u, c, weather) for u in candidates]
            )
            regrets.append(true_returns.max() - true_returns[best_nominal])
    return float(np.mean(regrets))


def screen(
    name: str,
    s: ScreenSettings,
    states: Sequence[EnvState],
    convention: str | None = None,
) -> ScreenResult:
    """The four screens of the coefficient ``name`` at its nominal value (or ``convention``'s)."""
    base = ParameterSet.from_defaults(MODEL_COEFFS)
    if convention is not None:
        base = base.override(**{name: load_contexts()[name].centre(convention)})
    return ScreenResult(
        coefficient=name,
        convention=convention,
        value=base.get(name),
        profit_sensitivity=profit_sensitivity(name, base, s),
        control_shift=control_shift(name, base, s, states),
        mismatch_loss=mismatch_loss(name, base, s),
        decision_regret=decision_regret(name, base, s, states),
    )
