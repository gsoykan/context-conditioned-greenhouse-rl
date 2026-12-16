"""Conditioned versus inferred context: can recent observations replace the coefficient?

Blind, history and conditioned per-season policies of one coefficient are evaluated at the training
values, between them and beyond the training range, next to the model-based references.
"""

from typing import cast

from ..controllers import Reference
from ..evaluation import ControllerEvaluation, Evaluation, PolicyEvaluation
from ..protocol import EvaluationRole, EvaluationSet
from ..training import Policy, PolicyRun
from .base import Experiment


class InferredContextExperiment(Experiment):
    name = "inferred_context"

    def runs(self) -> list[PolicyRun]:
        c = self.config
        return [
            PolicyRun.single(c["coefficient"], "per_season", cast(Policy, policy), seed)
            for policy in c["policies"]
            for seed in self.training.seeds
        ]

    def evaluations(self, role: EvaluationRole) -> list[Evaluation]:
        c = self.config
        sets = tuple(cast(list[EvaluationSet], c["evaluation_sets"]))
        out: list[Evaluation] = [PolicyEvaluation(run, "per_season", sets) for run in self.runs()]
        out += [
            ControllerEvaluation(
                cast(Reference, controller),
                c["coefficient"],
                evaluation_sets=sets,
                horizon=int(c["horizon"]),
            )
            for controller in c["references"]
        ]
        return out
