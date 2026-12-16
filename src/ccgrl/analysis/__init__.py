"""From evaluation records to the paper's numbers.

:mod:`~ccgrl.analysis.statistics` holds the paired comparisons over training seeds and
:mod:`~ccgrl.analysis.numbers` one function per experiment; :func:`numbers` computes every block
of one weather role at once.
"""

from .numbers import controller_key, learning_curves, load_role, numbers
from .statistics import METRICS, paired_difference, t_interval

__all__ = [
    "METRICS",
    "controller_key",
    "learning_curves",
    "load_role",
    "numbers",
    "paired_difference",
    "t_interval",
]
