"""Context-conditioned reinforcement learning for greenhouse climate control.

The code behind the paper of the same title. *Context* means the physical coefficients of the
greenhouse model that differ between greenhouses and stay largely fixed within a season, such as the
cover's heat-transfer coefficient. The package defines how the context is drawn and what each policy
receives about it, trains and evaluates the policies and the reference controllers of every
experiment, and computes the paper's numbers, tables and figures from the evaluation records.

The environment, the dynamics and the training loop are those of ``lettuce_greenhouse_gym``.

The experiments are in :mod:`ccgrl.experiments` under the paper's names; ``ccgrl.experiments.get(
"regime").runs()`` lists the policies one trains, and the ``ccgrl`` command trains, selects and
evaluates them.
"""

from importlib.metadata import PackageNotFoundError, version

from .evaluation import ControllerEvaluation, Estimation, PolicyEvaluation
from .protocol import (
    EVALUATION_ROLES,
    EVALUATION_SETS,
    Analysis,
    Contexts,
    ContextSpec,
    EvaluationRole,
    EvaluationSet,
    Training,
    Weather,
    load_analysis,
    load_contexts,
    load_training,
    load_weather,
)
from .records import EvaluationRecord
from .training import PolicyRun

try:
    __version__ = version("context-conditioned-greenhouse-rl")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "EVALUATION_ROLES",
    "EVALUATION_SETS",
    "Analysis",
    "ContextSpec",
    "Contexts",
    "ControllerEvaluation",
    "Estimation",
    "EvaluationRecord",
    "EvaluationRole",
    "EvaluationSet",
    "PolicyEvaluation",
    "PolicyRun",
    "Training",
    "Weather",
    "__version__",
    "load_analysis",
    "load_contexts",
    "load_training",
    "load_weather",
]
