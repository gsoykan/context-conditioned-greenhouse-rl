"""Regime of the coefficient: does conditioning raise return and profit, and does the regime matter?

Blind and conditioned policies are trained under both regimes, per coefficient, and each is
evaluated under its own regime at the training values. The crossed evaluation adds the per-step
policies of the cover tested with the coefficient fixed within the season. The per-season seasons
of the coefficients in ``band_sides`` also record the side of each band the climate left.
"""

from typing import cast

from ..evaluation import Evaluation, PolicyEvaluation
from ..protocol import EvaluationRole, EvaluationSet
from ..records import Regime
from ..training import Policy, PolicyRun
from .base import Experiment


class RegimeExperiment(Experiment):
    name = "regime"

    def runs(self) -> list[PolicyRun]:
        c = self.config
        return [
            PolicyRun.single(coefficient, cast(Regime, regime), cast(Policy, policy), seed)
            for coefficient in c["coefficients"]
            for regime in c["regimes"]
            for policy in c["policies"]
            for seed in self.training.seeds
        ]

    def evaluations(self, role: EvaluationRole) -> list[Evaluation]:
        c = self.config
        sets = tuple(cast(list[EvaluationSet], c["evaluation_sets"]))
        sides = set(c["band_sides"])
        out: list[Evaluation] = [
            PolicyEvaluation(
                run,
                run.regime,
                sets,
                int(c["per_step_episode_seeds"]),
                band_sides=run.regime == "per_season" and run.coefficients[0] in sides,
            )
            for run in self.runs()
        ]
        crossed = c["crossed"]
        out += [
            PolicyEvaluation(run, cast(Regime, crossed["evaluated_under"]))
            for run in self.runs()
            if run.coefficients[0] in crossed["coefficients"]
            and run.regime == crossed["trained_under"]
        ]
        return out
