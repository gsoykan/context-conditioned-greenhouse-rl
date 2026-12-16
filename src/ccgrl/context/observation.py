"""What a policy receives about the context: the observation wrappers of the trained policies.

Every policy sees the package's benchmark observation (the measured climate, the weather forecast,
the previous controls and the time). The wrappers below add what distinguishes the policies of the
paper:

- the blind policy receives one constant input in place of the coefficient, so that its network has
  the same input width as the conditioned policy's (:func:`blind_observation`);
- the conditioned policy receives the true coefficient, scaled by the training range
  (:func:`conditioned_observation`, or :func:`multi_context_observation` for two coefficients);
- the history policy receives its last observations stacked into one vector instead
  (:func:`history_observation`);
- the estimated policy is a conditioned policy that receives an online estimate of the coefficient
  in place of the true value (:func:`estimated_observation`).

Each function is a ``wrappers`` target of an experiment spec: it is called with the environment and
the keyword arguments the spec gives.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces
from gymnasium.wrappers import FlattenObservation, FrameStackObservation
from lettuce_greenhouse_gym import (
    MODEL_COEFFS,
    LettuceGreenhouseEnv,
    ParameterObservation,
    ParameterSet,
)
from numpy.typing import NDArray

from ..estimation import CoefficientEstimator, JointCoefficientEstimator, OnlineEstimator
from ..protocol import load_contexts

PADDING = "gas_const_kmol"
"""A model constant the experiments never vary. Appended unscaled, it is a constant input: the slot
a blind policy has where a conditioned policy has the coefficient."""

HISTORY_STEPS = 12
"""Observations the history policy receives: 6 h at the 30-min control step, several time
constants of the greenhouse air temperature."""


def conditioned_observation(
    env: gymnasium.Env, name: str, *, convention: str | None = None
) -> ParameterObservation:
    """Append the true value of ``name`` that drives the coming transition, scaled so that the
    training values span [0, 1]; interpolation values fall inside and tail values outside."""
    lo, hi = load_contexts().training_range(name, convention)
    return ParameterObservation(env, [name], {name: (lo, hi)})


def blind_observation(env: gymnasium.Env) -> ParameterObservation:
    """Append one input that never changes, so that a conditioned-minus-blind difference cannot come
    from the width of the input layer."""
    return ParameterObservation(env, [PADDING])


def multi_context_observation(
    env: gymnasium.Env, names: Sequence[str], conditioned: Sequence[str] = ()
) -> ParameterObservation:
    """One slot per coefficient in ``names``, in that order: the scaled true value for those in
    ``conditioned``, the constant input for the others. Every policy of the two-coefficient
    experiment therefore has the same input width and differs only in which slots carry
    information."""
    contexts = load_contexts()
    slots = [n if n in conditioned else PADDING for n in names]
    ranges = {n: contexts.training_range(n) for n in names if n in conditioned}
    return ParameterObservation(env, slots, ranges)


def history_observation(env: gymnasium.Env, steps: int = HISTORY_STEPS) -> gymnasium.Env:
    """The last ``steps`` observations, stacked and flattened into one vector. A history policy
    cannot have the conditioned policy's input width; the paper reports it as such."""
    return FlattenObservation(FrameStackObservation(env, stack_size=steps))


class EstimatedContextObservation(gymnasium.Wrapper):
    """The conditioned observation with the coefficients' online estimates in place of their values.

    The wrapped environment is the bare benchmark environment; this wrapper appends one slot per
    coefficient in ``names``, scaled by the training range as :func:`conditioned_observation` and
    :func:`multi_context_observation` scale the true value, so a conditioned policy runs on it
    unchanged. The plant keeps the true value; only what the policy receives changes.

    The estimate comes from an :class:`~ccgrl.estimation.OnlineEstimator` that reads the plant's
    state (with ``sensor_sd`` noise), the applied controls and the weather of every step. One
    coefficient is fitted by :class:`~ccgrl.estimation.CoefficientEstimator`, several together by
    :class:`~ccgrl.estimation.JointCoefficientEstimator`, every other coefficient at its nominal
    value. Each step's ``info`` carries the estimate under ``"estimate"``.
    """

    def __init__(
        self,
        env: gymnasium.Env,
        names: Sequence[str],
        *,
        convention: str | None = None,
        window: int,
        sensor_sd: Mapping[str, float] | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(env)
        inner = env.unwrapped
        if not isinstance(inner, LettuceGreenhouseEnv):
            raise TypeError("EstimatedContextObservation wraps a LettuceGreenhouseEnv")
        if len(names) > 1 and convention is not None:
            raise ValueError("a convention applies to a single coefficient")
        contexts = load_contexts()
        self.names = tuple(names)
        known = ParameterSet.from_defaults(MODEL_COEFFS).override(
            **{n: contexts[n].centre(convention) for n in self.names}
        )
        estimator: CoefficientEstimator | JointCoefficientEstimator
        if len(self.names) == 1:
            estimator = CoefficientEstimator(self.names[0], known, dt=inner.config.dt)
        else:
            estimator = JointCoefficientEstimator(self.names, known, dt=inner.config.dt)
        self.online = OnlineEstimator(estimator, window=window, sensor_sd=sensor_sd, seed=seed)
        ranges = np.array([contexts.training_range(n, convention) for n in self.names])
        self._lo, self._span = ranges[:, 0], ranges[:, 1] - ranges[:, 0]
        self._inner = inner
        base = env.observation_space
        if not isinstance(base, spaces.Box):
            raise TypeError("the wrapped observation space must be a Box")
        k = len(self.names)
        low = np.concatenate([base.low, np.full(k, -np.inf)]).astype(np.float32)
        high = np.concatenate([base.high, np.full(k, np.inf)]).astype(np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

    def _append(self, obs: NDArray[np.float32]) -> NDArray[np.float32]:
        scaled = (self.online.estimate - self._lo) / self._span
        return np.concatenate([obs, scaled]).astype(np.float32)

    def reset(self, **kwargs: Any) -> tuple[NDArray[np.float32], dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self.online.reset(self._inner.state)
        return self._append(obs), info

    def step(
        self, action: NDArray[np.floating]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        weather = self._inner.weather_forecast(1)[:, 0]
        obs, reward, terminated, truncated, info = self.env.step(action)
        estimate = self.online.observe(self._inner.state, self._inner.control, weather)
        info = {**info, "estimate": dict(zip(self.names, estimate.tolist(), strict=True))}
        return self._append(obs), float(reward), terminated, truncated, info


def estimated_observation(
    env: gymnasium.Env,
    names: Sequence[str],
    *,
    convention: str | None = None,
    window: int,
    sensor_sd: Mapping[str, float] | None = None,
    seed: int = 0,
) -> EstimatedContextObservation:
    """The ``wrappers`` target for :class:`EstimatedContextObservation`."""
    return EstimatedContextObservation(
        env, names, convention=convention, window=window, sensor_sd=sensor_sd, seed=seed
    )
