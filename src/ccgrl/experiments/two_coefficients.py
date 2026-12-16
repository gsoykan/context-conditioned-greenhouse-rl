"""Two coefficients: do the gains of two coefficients add, and does a joint estimate keep them?

Two coefficients vary together per season. Four policies receive neither, one or both values; the
policy that receives both is also given their joint online estimate. Seasons cover a grid of
training-value pairs.
"""

import itertools

from ..evaluation import Estimation, Evaluation, PolicyEvaluation
from ..protocol import EvaluationRole, load_contexts
from ..training import PolicyRun
from .base import Experiment


class TwoCoefficientsExperiment(Experiment):
    name = "two_coefficients"

    @property
    def coefficients(self) -> tuple[str, ...]:
        return tuple(self.config["coefficients"])

    def grid(self) -> tuple[tuple[float, ...], ...]:
        """Every ``grid_stride``-th training value of each coefficient, all combinations."""
        contexts = load_contexts()
        stride = int(self.config["grid_stride"])
        values = (contexts.training_values(name).tolist() for name in self.coefficients)
        return tuple(itertools.product(*(v[::stride] for v in values)))

    def runs(self) -> list[PolicyRun]:
        return [
            PolicyRun(self.coefficients, "per_season", tuple(receives), seed)
            for receives in self.config["receives"]
            for seed in self.training.seeds
        ]

    def evaluations(self, role: EvaluationRole) -> list[Evaluation]:
        c = self.config
        grid = self.grid()
        out: list[Evaluation] = []
        for run in self.runs():
            out.append(PolicyEvaluation(run, "per_season", grid=grid))
            if run.policy == "conditioned":
                out += [
                    PolicyEvaluation(
                        run, "per_season", grid=grid, estimation=Estimation(w, dict(noise))
                    )
                    for w in self.windows
                    for noise in c["sensor_noise"]
                ]
        return out

    @property
    def windows(self) -> list[int]:
        """The windows of the joint estimate, in control steps."""
        return [int(w) for w in self.config["windows"]]
