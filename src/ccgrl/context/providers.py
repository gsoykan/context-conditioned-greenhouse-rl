"""How the context is drawn: finite pools of coefficient values, held for a season or redrawn every
step.

Both providers plug into ``lettuce_greenhouse_gym`` through its ``ParameterProvider`` hook. A pool
rather than a continuous range keeps the evaluation sets apart: a policy trained on the training
values is tested on values it has never seen. The factories :func:`pool_provider` and
:func:`product_pool_provider` are the ``parameters.provider`` targets of the experiment specs.
"""

from collections.abc import Sequence

import numpy as np
from lettuce_greenhouse_gym import ParameterProvider, ParameterSet

from ..protocol import EvaluationSet, load_contexts


class PoolParameterProvider(ParameterProvider):
    """One coefficient drawn uniformly from a finite pool, every other coefficient nominal.

    With ``per_step=False`` (the per-season regime) the value is drawn at reset and held for the
    season. With ``per_step=True`` (the per-step regime) it is redrawn before every transition. A
    pool of one value is a fixed plant, which is how a policy is evaluated at a single test value.
    """

    def __init__(
        self, base: ParameterSet, name: str, pool: Sequence[float], *, per_step: bool = False
    ) -> None:
        if name not in base.names:
            raise ValueError(f"unknown coefficient {name!r}; the model has {base.names}")
        if len(pool) == 0:
            raise ValueError("the pool must not be empty")
        self.base = base
        self.name = name
        self.pool = tuple(float(v) for v in pool)
        self.per_step = per_step

    def _draw(self, rng: np.random.Generator) -> ParameterSet:
        return self.base.override(**{self.name: self.pool[int(rng.integers(len(self.pool)))]})

    def sample(self, rng: np.random.Generator) -> ParameterSet:
        return self._draw(rng)

    def step(
        self, rng: np.random.Generator, step_index: int, current: ParameterSet
    ) -> ParameterSet | None:
        return self._draw(rng) if self.per_step else None


def pool_provider(
    constants: ParameterSet,
    name: str,
    *,
    convention: str | None = None,
    evaluation_set: EvaluationSet = "in_distribution",
    values: Sequence[float] | None = None,
    per_step: bool = False,
) -> PoolParameterProvider:
    """The pool for one coefficient, called by the package with the nominal parameter set.

    The pool is one evaluation set of the coefficient's grid (the training values by default) or
    the explicit ``values``. ``convention`` names an alternative nominal value (the leakage rate has
    two); the base set is moved to it, so the varied coefficient is defined around the right centre.
    """
    spec = load_contexts()[name]
    base = constants.override(**{name: spec.centre(convention)})
    pool = (
        list(values)
        if values is not None
        else load_contexts().evaluation_sets(name, convention)[evaluation_set].tolist()
    )
    return PoolParameterProvider(base, name, pool, per_step=per_step)


class ProductPoolProvider(ParameterProvider):
    """Several coefficients, each drawn independently and uniformly from its own pool at reset and
    held for the season: the plant of the two-coefficient experiment."""

    def __init__(
        self, base: ParameterSet, names: Sequence[str], pools: Sequence[Sequence[float]]
    ) -> None:
        if len(names) != len(pools) or not names:
            raise ValueError("one non-empty pool per coefficient is required")
        for name, pool in zip(names, pools, strict=True):
            if name not in base.names:
                raise ValueError(f"unknown coefficient {name!r}; the model has {base.names}")
            if len(pool) == 0:
                raise ValueError(f"empty pool for {name}")
        self.base = base
        self.names = tuple(names)
        self.pools = tuple(tuple(float(v) for v in pool) for pool in pools)

    def sample(self, rng: np.random.Generator) -> ParameterSet:
        draw = {
            n: pool[int(rng.integers(len(pool)))]
            for n, pool in zip(self.names, self.pools, strict=True)
        }
        return self.base.override(**draw)


def product_pool_provider(
    constants: ParameterSet,
    names: Sequence[str],
    *,
    evaluation_set: EvaluationSet = "in_distribution",
    values: Sequence[float] | None = None,
) -> ProductPoolProvider:
    """Every coefficient in ``names`` drawn from its ``evaluation_set``, or each fixed to one value
    (``values``, in the order of ``names``) for a test plant. Nominal values only."""
    contexts = load_contexts()
    base = constants.override(**{n: contexts[n].nominal for n in names})
    if values is not None:
        if len(values) != len(names):
            raise ValueError("one value per coefficient is required")
        pools: list[Sequence[float]] = [[float(v)] for v in values]
    else:
        pools = [contexts.evaluation_sets(n)[evaluation_set].tolist() for n in names]
    return ProductPoolProvider(base, names, pools)
