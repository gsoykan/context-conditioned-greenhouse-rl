"""Identification: does an online estimate keep the gain that the true value gives?

The conditioned per-season policy of each coefficient receives an online estimate of it, for every
estimation window and sensor-noise setting, on the same seasons as the blind and conditioned
policies: those of the coefficient's evaluation sets.
"""

from collections.abc import Mapping
from typing import Any, cast

from ..evaluation import Estimation, Evaluation, PolicyEvaluation
from ..protocol import EvaluationRole, EvaluationSet
from ..training import Policy, PolicyRun
from .base import Experiment


class IdentificationExperiment(Experiment):
    name = "identification"

    @property
    def coefficients(self) -> tuple[str, ...]:
        return tuple(str(e["coefficient"]) for e in self.config["estimation"])

    def runs(self) -> list[PolicyRun]:
        return [
            PolicyRun.single(coefficient, "per_season", cast(Policy, policy), seed)
            for coefficient in self.coefficients
            for policy in self.config["policies"]
            for seed in self.training.seeds
        ]

    def _entry(self, coefficient: str) -> Mapping[str, Any]:
        (entry,) = (e for e in self.config["estimation"] if e["coefficient"] == coefficient)
        return cast(Mapping[str, Any], entry)

    def estimations(self, coefficient: str) -> list[Estimation]:
        return [
            Estimation(int(window), dict(noise))
            for window in self._entry(coefficient)["windows"]
            for noise in self.config["sensor_noise"]
        ]

    def evaluations(self, role: EvaluationRole) -> list[Evaluation]:
        out: list[Evaluation] = []
        for run in self.runs():
            coefficient = run.coefficients[0]
            sets = tuple(cast(list[EvaluationSet], self._entry(coefficient)["evaluation_sets"]))
            out.append(PolicyEvaluation(run, "per_season", sets))
            if run.policy == "conditioned":
                out += [
                    PolicyEvaluation(run, "per_season", sets, estimation=estimation)
                    for estimation in self.estimations(coefficient)
                ]
        return out
