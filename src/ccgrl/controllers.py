"""Model-based controllers: the references the learned policies are compared with.

All are model predictive controllers on the plant model of the benchmark. They differ in which
value of the coefficient they plan with:

- ``nominal_mpc`` plans with the nominal value, whatever the plant's value is;
- ``matched_mpc`` plans with the plant's true value, the ceiling a perfectly informed model-based
  controller reaches (parameter-matched MPC);
- ``scenario_mpc`` plans one control sequence for several values drawn from the training values
  before every solve, hedging over the range without knowing where in it the plant is;
- ``estimated_mpc`` plans with an online estimate of the coefficient
  (:class:`EstimatedParameterMPC`).

:func:`reference_controller` builds any of them for one plant.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Literal

import numpy as np
from lettuce_greenhouse_gym import MODEL_COEFFS, LettuceGreenhouseEnv, ParameterSet
from lettuce_greenhouse_gym.baselines import (
    Controller,
    MPCSettings,
    NominalMPC,
    ScenarioMPC,
    ScenarioMPCSettings,
)
from numpy.typing import NDArray

from .context.providers import PoolParameterProvider
from .estimation import CoefficientEstimator, OnlineEstimator
from .protocol import load_contexts

Reference = Literal["nominal_mpc", "matched_mpc", "scenario_mpc", "estimated_mpc"]
REFERENCES: tuple[Reference, ...] = ("nominal_mpc", "matched_mpc", "scenario_mpc", "estimated_mpc")

HORIZON = 12
"""Planning horizon of every reference MPC, in control steps: 6 h at the 30-min step."""

N_SCENARIOS = 5
"""Coefficient values the scenario MPC draws from the training values before every solve."""


def nominal_parameters(coefficient: str, convention: str | None = None) -> ParameterSet:
    """The model's coefficients with ``coefficient`` at its nominal value."""
    return ParameterSet.from_defaults(MODEL_COEFFS).override(
        **{coefficient: load_contexts()[coefficient].centre(convention)}
    )


class EstimatedParameterMPC(Controller):
    """A nominal MPC that plans with an online estimate of one coefficient.

    The estimate comes from an :class:`~ccgrl.estimation.OnlineEstimator` over the last ``window``
    transitions, reading the state (with ``sensor_sd`` noise), the applied controls and the weather,
    the same signals the estimated policy's estimator reads. Rebuilding the optimisation problem is
    the costly operation, so the controller re-plans with a new estimate at most every
    ``rebuild_every`` steps and only when the estimate has moved by more than ``rebuild_tol`` of the
    value it last planned with. ``rebuilds`` counts the re-plans of the current season.
    """

    privileged = True

    def __init__(
        self,
        settings: MPCSettings,
        name: str,
        *,
        convention: str | None = None,
        window: int = 24,
        rebuild_every: int = 24,
        rebuild_tol: float = 0.02,
        sensor_sd: Mapping[str, float] | None = None,
        seed: int = 0,
    ) -> None:
        self.settings = settings
        self.name = name
        self.base = nominal_parameters(name, convention)
        self.nominal = self.base.get(name)
        self.rebuild_every = rebuild_every
        self.rebuild_tol = rebuild_tol
        self.online = OnlineEstimator(
            CoefficientEstimator(name, self.base), window=window, sensor_sd=sensor_sd, seed=seed
        )
        self.rebuilds = 0

    def _mpc(self, value: float) -> NominalMPC:
        return NominalMPC(
            replace(self.settings, parameters=self.base.override(**{self.name: value}))
        )

    def reset(self, env: LettuceGreenhouseEnv) -> None:
        super().reset(env)
        self.online.reset(env.state)
        self._estimate = self.nominal
        self._built = self.nominal
        self._weather: NDArray[np.float64] | None = None
        self._k = 0
        self.rebuilds = 0
        self._planner = self._mpc(self.nominal)
        self._planner.reset(env)

    def control(self, obs: NDArray[np.float32], env: LettuceGreenhouseEnv) -> NDArray[np.float64]:
        if self._weather is not None:
            self._estimate = float(self.online.observe(env.state, env.control, self._weather)[0])
        moved = abs(self._estimate - self._built) / abs(self._built)
        if self._k % self.rebuild_every == 0 and moved > self.rebuild_tol:
            self._planner = self._mpc(self._estimate)
            self._planner.reset(env)
            self._built = self._estimate
            self.rebuilds += 1
        self._weather = env.weather_forecast(1)[:, 0]
        self._k += 1
        return self._planner.control(obs, env)

    def step_info(self) -> dict[str, Any]:
        info = self._planner.step_info()
        info["estimate"] = {self.name: self._estimate}
        return info


def reference_controller(
    name: Reference,
    coefficient: str,
    value: float,
    *,
    convention: str | None = None,
    horizon: int = HORIZON,
    n_scenarios: int = N_SCENARIOS,
    window: int | None = None,
    sensor_sd: Mapping[str, float] | None = None,
) -> Controller:
    """The reference controller ``name`` for a plant whose ``coefficient`` is at ``value``.

    Only ``matched_mpc`` uses ``value``; the others plan with the nominal value, draws from the
    training values, or an estimate. ``window`` and ``sensor_sd`` configure ``estimated_mpc``.
    """
    base = nominal_parameters(coefficient, convention)
    if name == "nominal_mpc":
        return NominalMPC(MPCSettings(horizon=horizon, parameters=base))
    if name == "matched_mpc":
        truth = base.override(**{coefficient: value})
        return NominalMPC(MPCSettings(horizon=horizon, parameters=truth))
    if name == "scenario_mpc":
        pool = load_contexts().training_values(coefficient, convention).tolist()
        return ScenarioMPC(
            PoolParameterProvider(base, coefficient, pool),
            ScenarioMPCSettings(horizon=horizon, n_scenarios=n_scenarios, seed=0),
        )
    if name == "estimated_mpc":
        if window is None:
            raise ValueError("estimated_mpc needs an estimation window")
        return EstimatedParameterMPC(
            MPCSettings(horizon=horizon),
            coefficient,
            convention=convention,
            window=window,
            sensor_sd=sensor_sd,
        )
    raise ValueError(f"unknown reference controller {name!r}; known: {REFERENCES}")
