import numpy as np
import pytest
from lettuce_greenhouse_gym import EnvConfig, LettuceGreenhouseEnv
from lettuce_greenhouse_gym.experiment import (
    CallableSpec,
    ExperimentSpec,
    ParameterSpec,
    apply_wrappers,
    build_env,
)

from ccgrl.context import (
    HISTORY_STEPS,
    blind_observation,
    conditioned_observation,
    history_observation,
    multi_context_observation,
)
from ccgrl.protocol import load_contexts


def _env() -> LettuceGreenhouseEnv:
    return LettuceGreenhouseEnv(EnvConfig(episode_days=0.5))


def test_conditioned_observation_scales_by_the_training_range():
    env = conditioned_observation(_env(), "heat_transfer_cover")
    obs, _ = env.reset(seed=0)
    lo, hi = load_contexts().training_range("heat_transfer_cover")
    assert obs[-1] == pytest.approx((6.1 - lo) / (hi - lo))


def test_blind_and_conditioned_policies_have_the_same_input_width():
    blind = blind_observation(_env())
    conditioned = conditioned_observation(_env(), "heat_transfer_cover")
    assert blind.observation_space.shape == conditioned.observation_space.shape


def test_blind_observation_never_changes():
    env = blind_observation(_env())
    obs, _ = env.reset(seed=0)
    first = float(obs[-1])
    for _ in range(3):
        obs, *_ = env.step(np.zeros(3))
        assert float(obs[-1]) == first


def test_multi_context_observation_fills_only_the_conditioned_slots():
    names = ("heat_transfer_cover", "rad_heat_load")
    none = multi_context_observation(_env(), names)
    one = multi_context_observation(_env(), names, conditioned=["heat_transfer_cover"])
    both = multi_context_observation(_env(), names, conditioned=names)
    assert none.observation_space.shape == one.observation_space.shape
    assert one.observation_space.shape == both.observation_space.shape
    obs, _ = one.reset(seed=0)
    lo, hi = load_contexts().training_range("heat_transfer_cover")
    assert obs[-2] == pytest.approx((6.1 - lo) / (hi - lo))
    blind_obs, _ = none.reset(seed=0)
    assert obs[-1] == blind_obs[-1]


def test_history_observation_stacks_the_last_observations():
    base = _env()
    env = history_observation(base)
    assert env.observation_space.shape == (HISTORY_STEPS * base.observation_space.shape[0],)


def test_a_spec_reaches_the_provider_and_the_wrapper_by_name():
    spec = ExperimentSpec(
        env=EnvConfig(episode_days=0.5),
        parameters=ParameterSpec(
            provider=CallableSpec(
                "ccgrl.context.providers:pool_provider",
                {"name": "heat_transfer_cover", "per_step": True},
            )
        ),
        wrappers=(
            CallableSpec(
                "ccgrl.context.observation:conditioned_observation",
                {"name": "heat_transfer_cover"},
            ),
        ),
    )
    env = apply_wrappers(spec, build_env(spec))
    obs, _ = env.reset(seed=1)
    values = {float(obs[-1])}
    for _ in range(6):
        obs, *_ = env.step(np.zeros(3))
        values.add(float(obs[-1]))
    assert len(values) > 1
    assert all(-1e-9 <= v <= 1 + 1e-9 for v in values)


def _plant(**values: float):
    from lettuce_greenhouse_gym import (
        MODEL_COEFFS,
        FixedParameterProvider,
        FixedWeatherSampler,
        ParameterSet,
        WeatherScenario,
    )

    return LettuceGreenhouseEnv(
        EnvConfig(episode_days=1.0),
        parameter_provider=FixedParameterProvider(
            ParameterSet.from_defaults(MODEL_COEFFS).override(**values)
        ),
        weather_sampler=FixedWeatherSampler(WeatherScenario("bleiswijk_2014", 39.0)),
    )


def test_the_estimated_observation_replaces_the_value_by_its_estimate():
    from ccgrl.context import estimated_observation

    env = estimated_observation(_plant(heat_transfer_cover=5.0), ["heat_transfer_cover"], window=4)
    conditioned = conditioned_observation(_env(), "heat_transfer_cover")
    assert env.observation_space.shape == conditioned.observation_space.shape
    lo, hi = load_contexts().training_range("heat_transfer_cover")
    obs, _ = env.reset(seed=0)
    assert obs[-1] == pytest.approx((6.1 - lo) / (hi - lo))  # nominal until the window fills
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    estimates = []
    for _ in range(6):
        obs, _, _, _, info = env.step(action)
        estimates.append(info["estimate"]["heat_transfer_cover"])
    assert estimates[:3] == [6.1, 6.1, 6.1]
    assert estimates[-1] == pytest.approx(5.0, rel=1e-6)
    assert obs[-1] == pytest.approx((5.0 - lo) / (hi - lo), rel=1e-5)


def test_a_joint_estimate_fills_one_slot_per_coefficient():
    from ccgrl.context import EstimatedContextObservation

    names = ["heat_transfer_cover", "rad_heat_load"]
    env = EstimatedContextObservation(_plant(), names, window=4)
    both = multi_context_observation(_env(), names, conditioned=names)
    assert env.observation_space.shape == both.observation_space.shape
    _, _ = env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert set(info["estimate"]) == set(names)
    with pytest.raises(ValueError, match="single coefficient"):
        EstimatedContextObservation(_plant(), names, convention="original", window=4)
