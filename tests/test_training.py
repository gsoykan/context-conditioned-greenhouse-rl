import json

import pytest
from lettuce_greenhouse_gym.experiment import to_dict

from ccgrl.protocol import load_contexts, load_training
from ccgrl.training import (
    PolicyRun,
    observation_specs,
    provider_spec,
    selection_seasons,
    training_spec,
)

COVER = "heat_transfer_cover"


def test_a_run_is_named_by_what_varies_how_what_the_policy_receives_and_the_seed():
    assert PolicyRun.single(COVER, "per_season", "conditioned", 100).name == (
        "heat_transfer_cover_per_season_conditioned_s100"
    )
    assert PolicyRun.single("leak", "per_step", "blind", 101, "benchmark").name == (
        "leak_benchmark_per_step_blind_s101"
    )
    two = PolicyRun((COVER, "rad_heat_load"), "per_season", (COVER,), 102)
    assert two.policy == "conditioned_on_heat_transfer_cover"
    assert (
        two.name
        == "heat_transfer_cover-rad_heat_load_per_season_conditioned_on_heat_transfer_cover_s102"
    )
    assert PolicyRun.single(COVER, "per_season", "history", 100).policy == "history"


def test_impossible_runs_are_refused():
    with pytest.raises(ValueError, match="unknown coefficients"):
        PolicyRun(("nope",), "per_season", (), 100)
    with pytest.raises(ValueError, match="regime"):
        PolicyRun((COVER,), "per_day", (), 100)
    with pytest.raises(ValueError, match="only receive"):
        PolicyRun((COVER,), "per_season", ("leak",), 100)
    with pytest.raises(ValueError, match="per season only"):
        PolicyRun((COVER, "rad_heat_load"), "per_step", (), 100)
    with pytest.raises(KeyError, match="convention"):
        PolicyRun.single(COVER, "per_season", "blind", 100, "original")


def test_the_training_spec_is_the_protocol_and_holds_no_path():
    spec = training_spec(PolicyRun.single(COVER, "per_season", "conditioned", 100))
    t = load_training()
    assert spec.train.algo == "sac"
    assert spec.train.total_timesteps == 192_000
    assert spec.train.checkpoint_every == 19_200
    assert spec.train.seed == 100
    assert spec.train.algo_kwargs["learning_starts"] == 17_460
    assert spec.train.algo_kwargs == dict(t.algo_kwargs)
    assert spec.env.weather_window == 13
    assert spec.weather.source == tuple(f"knmi_344_{y}" for y in range(2001, 2007))
    assert spec.weather.eval_source == ("knmi_344_2007", "knmi_344_2008")
    assert not spec.weather.files
    assert "/" not in json.dumps(to_dict(spec))


def test_providers_and_observations_follow_the_run():
    assert provider_spec([COVER], regime="per_step").kwargs == {"name": COVER, "per_step": True}
    fixed = provider_spec([COVER], values=[5.0])
    assert fixed.kwargs == {"name": COVER, "per_step": False, "values": [5.0]}
    assert provider_spec(["leak"], convention="original").kwargs["convention"] == "original"
    with pytest.raises(ValueError, match="per season only"):
        provider_spec([COVER, "rad_heat_load"], regime="per_step")
    blind = PolicyRun.single("leak", "per_season", "blind", 100, "original")
    assert training_spec(blind).parameters.provider.kwargs["convention"] == "original"
    assert observation_specs(blind)[0].target.endswith(":blind_observation")
    history = PolicyRun.single(COVER, "per_season", "history", 100)
    assert observation_specs(history)[0].target.endswith(":history_observation")
    two = PolicyRun((COVER, "rad_heat_load"), "per_season", ("rad_heat_load",), 100)
    assert training_spec(two).parameters.provider.target.endswith(":product_pool_provider")
    assert observation_specs(two)[0].kwargs == {
        "names": [COVER, "rad_heat_load"],
        "conditioned": ["rad_heat_load"],
    }


def test_selection_scores_on_validation_years_at_three_training_values():
    run = PolicyRun.single(COVER, "per_season", "conditioned", 100)
    seasons = selection_seasons(run)
    training = load_contexts().training_values(COVER).tolist()
    assert [s.weather.eval_source for s, _ in seasons] == ["knmi_344_2007"] * 3 + [
        "knmi_344_2008"
    ] * 3
    assert [s.parameters.provider.kwargs["values"] for s, _ in seasons[:3]] == [
        [training[0]],
        [training[6]],
        [training[-1]],
    ]
    assert {k for _, k in seasons} == {0}
    per_step = selection_seasons(PolicyRun.single(COVER, "per_step", "blind", 100))
    assert [k for _, k in per_step] == [100, 101, 100, 101]
