"""The paper's experiments, under the names the paper gives them (Table 2).

Each experiment is a configuration file, ``ccgrl/configs/experiments/<name>.yaml``, and a class
that reads it: :meth:`~Experiment.runs` lists the policies it trains and
:meth:`~Experiment.evaluations` how each is evaluated. A policy that several experiments use has one
name and is trained once.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .base import Experiment, apply_override, resolve_config, training_of
from .identification import IdentificationExperiment
from .inferred_context import InferredContextExperiment
from .policy_vs_mpc import PolicyVsMPCExperiment
from .regime import RegimeExperiment
from .screen import ScreenExperiment
from .two_coefficients import TwoCoefficientsExperiment

EXPERIMENTS: dict[str, type[Experiment]] = {
    cls.name: cls
    for cls in (
        RegimeExperiment,
        InferredContextExperiment,
        ScreenExperiment,
        IdentificationExperiment,
        PolicyVsMPCExperiment,
        TwoCoefficientsExperiment,
    )
}
"""Every experiment, in the paper's order."""


def names() -> list[str]:
    return list(EXPERIMENTS)


def build(name: str, resolved: Mapping[str, Any]) -> Experiment:
    """The experiment ``name`` with a configuration from :func:`resolve_config`."""
    if name not in EXPERIMENTS:
        raise KeyError(f"unknown experiment {name!r}; known: {names()}")
    return EXPERIMENTS[name](resolved["experiment"], training_of(resolved))


def get(
    name: str, config_file: str | Path | None = None, overrides: Sequence[str] = ()
) -> Experiment:
    """The experiment ``name`` with its packaged configuration, ``config_file`` and ``overrides``."""
    return build(name, resolve_config(name, config_file, overrides))


def screen_experiment(resolved: Mapping[str, Any] | None = None) -> ScreenExperiment:
    """The screen experiment with a configuration from :func:`resolve_config`, or its packaged
    one; typed, for the screens and their settings that only this experiment has."""
    r = resolve_config("screen") if resolved is None else resolved
    return ScreenExperiment(r["experiment"], training_of(r))


__all__ = [
    "EXPERIMENTS",
    "Experiment",
    "IdentificationExperiment",
    "InferredContextExperiment",
    "PolicyVsMPCExperiment",
    "RegimeExperiment",
    "ScreenExperiment",
    "TwoCoefficientsExperiment",
    "apply_override",
    "build",
    "get",
    "names",
    "resolve_config",
    "screen_experiment",
]
