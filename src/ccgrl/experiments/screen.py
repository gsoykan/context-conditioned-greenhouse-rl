"""Screen evaluation: does the pre-training screen predict where conditioning raises return?

The screens themselves are computed by :mod:`ccgrl.screens` (``ccgrl screen``). This experiment
trains and evaluates the per-season blind and conditioned policies of every screened coefficient,
whose return gap the screens are checked against.
"""

from typing import cast

from ..evaluation import Evaluation, PolicyEvaluation
from ..protocol import EvaluationRole, EvaluationSet
from ..screens import ScreenSettings
from ..training import Policy, PolicyRun
from .base import Experiment


class ScreenExperiment(Experiment):
    name = "screen"

    @property
    def cases(self) -> list[tuple[str, str | None]]:
        """Every screened coefficient as ``(name, convention)``."""
        return [(str(c["name"]), c.get("convention")) for c in self.config["coefficients"]]

    @property
    def settings(self) -> ScreenSettings:
        return ScreenSettings.from_config(self.config["screens"])

    def runs(self) -> list[PolicyRun]:
        return [
            PolicyRun.single(name, "per_season", cast(Policy, policy), seed, convention)
            for name, convention in self.cases
            for policy in self.config["policies"]
            for seed in self.training.seeds
        ]

    def evaluations(self, role: EvaluationRole) -> list[Evaluation]:
        sets = tuple(cast(list[EvaluationSet], self.config["evaluation_sets"]))
        return [PolicyEvaluation(run, "per_season", sets) for run in self.runs()]
