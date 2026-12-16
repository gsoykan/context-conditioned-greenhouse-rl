import pytest
from lettuce_greenhouse_gym import (
    MODEL_COEFFS,
    EnvConfig,
    FixedParameterProvider,
    FixedWeatherSampler,
    LettuceGreenhouseEnv,
    ParameterSet,
    WeatherScenario,
)
from lettuce_greenhouse_gym.baselines import (
    MPCSettings,
    NominalMPC,
    ScenarioMPC,
    run_episode,
)

from ccgrl.controllers import EstimatedParameterMPC, nominal_parameters, reference_controller
from ccgrl.protocol import load_contexts

COVER = "heat_transfer_cover"


def test_each_reference_plans_with_its_own_value_of_the_coefficient():
    nominal = reference_controller("nominal_mpc", COVER, 5.0)
    matched = reference_controller("matched_mpc", COVER, 5.0)
    assert isinstance(nominal, NominalMPC)
    assert isinstance(matched, NominalMPC)
    assert nominal.settings.parameters.get(COVER) == 6.1
    assert matched.settings.parameters.get(COVER) == 5.0
    scenario = reference_controller("scenario_mpc", COVER, 5.0)
    assert isinstance(scenario, ScenarioMPC)
    leak = reference_controller("nominal_mpc", "leak", 1e-4, convention="original")
    assert leak.settings.parameters.get("leak") == load_contexts()["leak"].centre("original")


def test_malformed_references_are_refused():
    with pytest.raises(ValueError, match="estimation window"):
        reference_controller("estimated_mpc", COVER, 5.0)
    with pytest.raises(ValueError, match="unknown reference"):
        reference_controller("oracle", COVER, 5.0)


def test_the_estimated_parameter_mpc_replans_with_the_estimate():
    env = LettuceGreenhouseEnv(
        EnvConfig(episode_days=1.0),
        parameter_provider=FixedParameterProvider(
            ParameterSet.from_defaults(MODEL_COEFFS).override(**{COVER: 4.0})
        ),
        weather_sampler=FixedWeatherSampler(WeatherScenario("bleiswijk_2014", 39.0)),
    )
    controller = EstimatedParameterMPC(MPCSettings(horizon=3), COVER, window=4, rebuild_every=8)
    log = run_episode(env, controller, seed=0)
    estimates = [info["controller"]["estimate"][COVER] for info in log.info]
    assert estimates[:4] == [6.1] * 4
    assert estimates[-1] == pytest.approx(4.0, rel=1e-6)
    assert controller.rebuilds == 1  # at step 8, once the estimate has moved
    assert nominal_parameters(COVER).get(COVER) == 6.1
