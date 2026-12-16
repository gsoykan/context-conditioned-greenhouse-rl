"""Policy versus MPC with an estimate: which controller makes better use of the estimate?

The estimated-parameter MPC plans with the online estimate the estimated policy of the
identification experiment receives. No policy is trained here; the comparison reads the records
of the identification and the conditioned-versus-inferred experiments as well.
"""

from typing import cast

from ..evaluation import ControllerEvaluation, Estimation, Evaluation
from ..protocol import EvaluationRole, EvaluationSet
from ..training import PolicyRun
from .base import Experiment


class PolicyVsMPCExperiment(Experiment):
    name = "policy_vs_mpc"

    def runs(self) -> list[PolicyRun]:
        return []

    def evaluations(self, role: EvaluationRole) -> list[Evaluation]:
        c = self.config
        sets = tuple(cast(list[EvaluationSet], c["evaluation_sets"]))
        return [
            ControllerEvaluation(
                "estimated_mpc",
                c["coefficient"],
                evaluation_sets=sets,
                horizon=int(c["horizon"]),
                estimation=Estimation(int(c["window"]), dict(c["sensor_noise"])),
            )
        ]
