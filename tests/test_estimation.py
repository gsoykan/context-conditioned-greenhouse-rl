import numpy as np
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
from lettuce_greenhouse_gym.baselines import EpisodeLog, GrowerHeuristic, run_episode
from lettuce_greenhouse_gym.model.vanhenten import VanHentenLettuce
from lettuce_greenhouse_gym.variables.states import STATE

from ccgrl.estimation import (
    CoefficientEstimator,
    JointCoefficientEstimator,
    OnlineEstimator,
    entered_rows,
    settled_errors,
)

COVER, RAD = "heat_transfer_cover", "rad_heat_load"
BASE = ParameterSet.from_defaults(MODEL_COEFFS)


def _season(days: float = 2.0, **values: float) -> EpisodeLog:
    """A grower-heuristic season on a plant whose named coefficients are set to ``values``."""
    env = LettuceGreenhouseEnv(
        EnvConfig(episode_days=days),
        parameter_provider=FixedParameterProvider(BASE.override(**values)),
        weather_sampler=FixedWeatherSampler(WeatherScenario("bleiswijk_2014", 39.0)),
    )
    return run_episode(env, GrowerHeuristic(), seed=0)


def test_both_coefficients_enter_the_temperature_balance_only():
    model = VanHentenLettuce(BASE)
    temperature = (STATE.idx("indoor_temp"),)
    assert entered_rows(model, BASE, COVER) == temperature
    assert entered_rows(model, BASE, RAD) == temperature


def test_one_coefficient_is_recovered_from_clean_transitions():
    log = _season(**{COVER: 5.0})
    estimate = CoefficientEstimator(COVER).estimate(log.x, log.u, log.v)
    assert estimate.converged
    assert estimate.value == pytest.approx(5.0, rel=1e-6)
    assert estimate.n_steps == log.u.shape[0]
    assert estimate.stderr < 1e-3


def test_two_coefficients_are_recovered_together_from_a_window_with_daylight():
    log = _season(**{COVER: 7.0, RAD: 0.15})
    joint = JointCoefficientEstimator((COVER, RAD)).estimate(log.x, log.u, log.v)
    assert joint.value_of(COVER) == pytest.approx(7.0, rel=1e-5)
    assert joint.value_of(RAD) == pytest.approx(0.15, rel=1e-5)
    assert np.isfinite(joint.condition_number)
    assert not joint.rank_deficient


def test_the_estimate_stays_within_its_bounds():
    log = _season(days=1.0, **{COVER: 5.0})
    estimator = CoefficientEstimator(COVER, bounds=(5.5, 6.5))
    assert estimator.estimate(log.x, log.u, log.v).value == pytest.approx(5.5)


def test_malformed_windows_are_refused():
    log = _season(days=0.5)
    estimator = CoefficientEstimator(COVER)
    with pytest.raises(ValueError, match="one more row"):
        estimator.estimate(log.x[:-1], log.u, log.v)
    with pytest.raises(ValueError, match="two transitions"):
        estimator.estimate(log.x[:2], log.u[:1], log.v[:1])
    with pytest.raises(ValueError, match="named once"):
        JointCoefficientEstimator((COVER, COVER))


def test_the_online_estimate_holds_the_nominal_value_until_the_window_fills():
    log = _season(days=1.0, **{COVER: 5.0})
    online = OnlineEstimator(CoefficientEstimator(COVER), window=6)
    online.reset(log.x[0])
    history = [
        online.observe(log.x[k + 1], log.u[k], log.v[k]).copy() for k in range(log.u.shape[0])
    ]
    assert all(h[0] == 6.1 for h in history[:5])
    assert history[5][0] == pytest.approx(5.0, rel=1e-6)
    assert history[-1][0] == pytest.approx(5.0, rel=1e-6)


def test_sensor_noise_is_reproducible_from_the_seed_and_biases_the_estimate():
    log = _season(days=1.0, **{COVER: 5.0})

    def run(seed: int) -> float:
        online = OnlineEstimator(
            CoefficientEstimator(COVER), window=24, sensor_sd={"indoor_temp": 0.1}, seed=seed
        )
        online.reset(log.x[0])
        for k in range(log.u.shape[0]):
            online.observe(log.x[k + 1], log.u[k], log.v[k])
        return float(online.estimate[0])

    assert run(0) == run(0)
    assert run(0) != run(1)
    assert run(0) != pytest.approx(5.0, rel=1e-6)
    with pytest.raises(ValueError, match="unknown states"):
        OnlineEstimator(CoefficientEstimator(COVER), window=4, sensor_sd={"air_temp": 0.1})


def test_settled_errors_average_the_second_half_per_coefficient():
    estimates = [[1.0, 10.0], [3.0, 10.0], [2.2, 11.0], [1.8, 9.0]]
    assert settled_errors(estimates, (2.0, 10.0)) == pytest.approx((0.1, 0.1))
