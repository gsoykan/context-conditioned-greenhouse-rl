import numpy as np
import pytest
from lettuce_greenhouse_gym import MODEL_COEFFS, EnvConfig, LettuceGreenhouseEnv, ParameterSet

from ccgrl.context import (
    PoolParameterProvider,
    pool_provider,
    product_pool_provider,
)
from ccgrl.protocol import load_contexts

BASE = ParameterSet.from_defaults(MODEL_COEFFS)
POOL = (0.5e-5, 0.75e-5, 1.0e-5)


def _env(provider) -> LettuceGreenhouseEnv:
    return LettuceGreenhouseEnv(EnvConfig(episode_days=0.5), parameter_provider=provider)


def test_pool_provider_draws_only_pool_values_and_keeps_the_rest_nominal():
    env = _env(PoolParameterProvider(BASE, "leak", POOL))
    drawn = set()
    for seed in range(12):
        _, info = env.reset(seed=seed)
        drawn.add(float(info["params"][BASE.idx("leak")]))
        others = np.delete(info["params"], BASE.idx("leak"))
        np.testing.assert_array_equal(others, np.delete(BASE.to_array(), BASE.idx("leak")))
    assert drawn == set(POOL)


def test_per_season_holds_and_per_step_redraws():
    env = _env(PoolParameterProvider(BASE, "leak", POOL))
    _, info = env.reset(seed=0)
    leak = info["params"][BASE.idx("leak")]
    for _ in range(5):
        _, _, _, _, info = env.step(np.zeros(3))
        assert info["params"][BASE.idx("leak")] == leak
    noisy = _env(PoolParameterProvider(BASE, "leak", POOL, per_step=True))
    noisy.reset(seed=0)
    values = {float(noisy.step(np.zeros(3))[4]["params"][BASE.idx("leak")]) for _ in range(20)}
    assert len(values) > 1


def test_the_draws_depend_only_on_the_seed():
    """Same seed, same sequence of values: what makes a per-step evaluation season repeatable."""

    def draws(seed: int) -> list[float]:
        env = _env(PoolParameterProvider(BASE, "leak", POOL, per_step=True))
        env.reset(seed=seed)
        return [float(env.step(np.zeros(3))[4]["params"][BASE.idx("leak")]) for _ in range(10)]

    assert draws(3) == draws(3)
    assert draws(3) != draws(4)


def test_pool_provider_validates_its_inputs():
    with pytest.raises(ValueError, match="unknown coefficient"):
        PoolParameterProvider(BASE, "nope", POOL)
    with pytest.raises(ValueError, match="empty"):
        PoolParameterProvider(BASE, "leak", ())


def test_pool_provider_factory_builds_the_training_pool_and_a_fixed_plant():
    provider = pool_provider(BASE, "heat_transfer_cover")
    training = load_contexts().training_values("heat_transfer_cover")
    assert provider.pool == tuple(float(v) for v in training)
    assert not provider.per_step
    tail = pool_provider(BASE, "heat_transfer_cover", evaluation_set="upper_tail")
    assert min(tail.pool) > max(provider.pool)
    leak = pool_provider(BASE, "leak", convention="original", values=[1e-4], per_step=True)
    assert leak.pool == (1e-4,)
    assert leak.base.get("leak") == 0.75e-4
    assert leak.per_step


def test_product_pool_provider_draws_each_coefficient_from_its_own_pool():
    names = ("heat_transfer_cover", "rad_heat_load")
    provider = product_pool_provider(BASE, names)
    contexts = load_contexts()
    rng = np.random.default_rng(0)
    for _ in range(20):
        drawn = provider.sample(rng)
        for name in names:
            assert drawn.get(name) in set(contexts.training_values(name).tolist())
    fixed = product_pool_provider(BASE, names, values=[5.0, 0.25])
    plant = fixed.sample(rng)
    assert (plant.get(names[0]), plant.get(names[1])) == (5.0, 0.25)
    with pytest.raises(ValueError, match="one value per coefficient"):
        product_pool_provider(BASE, names, values=[5.0])
