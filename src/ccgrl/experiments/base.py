"""What every experiment provides, and how its configuration is resolved."""

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, cast

import yaml

from ..evaluation import Evaluation
from ..protocol import EvaluationRole, Training, config_path, read_config, training_from_dict
from ..training import PolicyRun


class Experiment(ABC):
    """One experiment of the paper: the policies it trains and the controllers it evaluates.

    ``config`` is the experiment's configuration (``ccgrl/configs/experiments/<name>.yaml``) and
    ``training`` the shared training protocol, both as resolved by :func:`resolve_config`.
    """

    name: ClassVar[str]

    def __init__(self, config: Mapping[str, Any], training: Training) -> None:
        self.config = config
        self.training = training

    @property
    def title(self) -> str:
        return str(self.config["title"])

    @property
    def question(self) -> str:
        return str(self.config["question"])

    @property
    def roles(self) -> tuple[EvaluationRole, ...]:
        """The weather years the experiment is evaluated on; the validation years also select
        every policy's checkpoint during training, whatever the experiment."""
        return tuple(cast(list[EvaluationRole], self.config["roles"]))

    @abstractmethod
    def runs(self) -> list[PolicyRun]:
        """Every trained policy the experiment needs, for every training seed."""

    @abstractmethod
    def evaluations(self, role: EvaluationRole) -> list[Evaluation]:
        """Every trained policy and reference controller the experiment evaluates on the weather
        of ``role``, one of :attr:`roles`, and how."""


OPEN: tuple[tuple[str, ...], ...] = (("training", "env"), ("training", "algo_kwargs"))
"""Settings passed on to the libraries: the simulator's environment and the arguments of soft
actor-critic. They may hold any key those libraries accept, and the libraries check them; every
other key must already exist in the packaged configuration."""


def _is_open(path: tuple[str, ...]) -> bool:
    return any(path[: len(prefix)] == prefix for prefix in OPEN)


def _merge(
    base: dict[str, Any], update: Mapping[str, Any], path: tuple[str, ...] = ()
) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in update.items():
        where = (*path, key)
        if key not in out and not _is_open(path):
            raise KeyError(f"unknown configuration key {'.'.join(where)!r}")
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value, where)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_override(config: dict[str, Any], assignment: str) -> dict[str, Any]:
    """``config`` with one ``dotted.key=value`` assignment applied; the value is read as YAML and
    replaces the key's value whole.

    The key must already exist, so that a misspelt key fails instead of being ignored, unless it
    lies in one of the :data:`OPEN` settings.
    """
    key, sep, text = assignment.partition("=")
    if not sep or not key:
        raise ValueError(f"an override is key=value, got {assignment!r}")
    out = copy.deepcopy(config)
    node: Any = out
    *parents, leaf = key.split(".")
    path: tuple[str, ...] = ()
    for part in parents:
        if not isinstance(node, dict):
            raise KeyError(f"unknown configuration key {key!r}")
        if part not in node:
            if not _is_open(path):
                raise KeyError(f"unknown configuration key {key!r}")
            node[part] = {}
        node, path = node[part], (*path, part)
    if not isinstance(node, dict) or (leaf not in node and not _is_open(path)):
        raise KeyError(f"unknown configuration key {key!r}")
    node[leaf] = yaml.safe_load(text)
    return out


def resolve_config(
    name: str, config_file: str | Path | None = None, overrides: Sequence[str] = ()
) -> dict[str, Any]:
    """The configuration an experiment runs with, as ``{"experiment": ..., "training": ...}``.

    Precedence, lowest first: the packaged files, then ``config_file`` (a YAML mapping with either
    or both top-level keys, merged key by key), then each ``key=value`` override in order. A key the
    packaged files do not have is an error, except in the :data:`OPEN` settings, and the simulator
    checks its environment settings here, so that a misspelt one fails before any run starts.
    """
    path = config_path("experiments", f"{name}.yaml")
    if not path.exists():
        raise KeyError(f"unknown experiment {name!r}")
    resolved = {
        "experiment": read_config(path),
        "training": read_config(config_path("protocol", "training.yaml")),
    }
    if config_file is not None:
        update = read_config(config_file)
        unknown = set(update) - set(resolved)
        if unknown:
            raise KeyError(
                f"a configuration file has only {sorted(resolved)}; got {sorted(unknown)}"
            )
        resolved = _merge(resolved, update)
    for assignment in overrides:
        resolved = apply_override(resolved, assignment)
    _check_env(resolved["training"]["env"])
    return resolved


def _check_env(env: Mapping[str, Any]) -> None:
    from lettuce_greenhouse_gym.experiment import from_dict

    try:
        from_dict({"env": dict(env)})
    except TypeError as e:
        raise KeyError(f"unknown simulator setting in training.env: {e}") from e


def training_of(resolved: Mapping[str, Any]) -> Training:
    return training_from_dict(resolved["training"])
