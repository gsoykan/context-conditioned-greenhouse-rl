from pathlib import Path

import numpy as np
import pytest
import yaml
from lettuce_greenhouse_gym import MODEL_COEFFS, ParameterSet

from ccgrl.protocol import (
    config_path,
    evaluation_sets,
    load_analysis,
    load_contexts,
    load_weather,
    training_indices,
)

BASE = ParameterSet.from_defaults(MODEL_COEFFS)


def test_contexts_match_the_package_nominals_and_name_real_coefficients():
    contexts = load_contexts()
    for name, spec in contexts.coefficients.items():
        assert name in BASE.names
        assert spec.nominal == pytest.approx(BASE.get(name))
    assert dict(contexts["leak"].conventions) == {"benchmark": 0.75e-5, "original": 0.75e-4}


def test_grid_and_evaluation_sets_have_the_documented_shape():
    contexts = load_contexts()
    assert training_indices(20, 0.6) == (4, 16)
    for name in ("heat_transfer_cover", "leak"):
        grid = contexts.grid(name)
        sets = contexts.evaluation_sets(name)
        assert grid.size == 20
        assert sets["in_distribution"].size == 12
        assert sets["interpolation"].size == 11
        assert sets["lower_tail"].size == 4
        assert sets["upper_tail"].size == 4
        lo, hi = contexts.training_range(name)
        assert np.all((sets["interpolation"] > lo) & (sets["interpolation"] < hi))
        assert not np.isin(sets["interpolation"], grid).any()
        assert np.all(sets["lower_tail"] < lo)
        assert np.all(sets["upper_tail"] > hi)
        assert np.all(np.diff(grid) > 0)


def test_heat_transfer_grid_is_linear_and_leak_grid_is_geometric():
    contexts = load_contexts()
    h = contexts.grid("heat_transfer_cover")
    np.testing.assert_allclose(np.diff(h), np.diff(h)[0])
    assert h[0] == pytest.approx(0.5 * 6.1)
    assert h[-1] == pytest.approx(1.5 * 6.1)
    lo, hi = contexts.training_range("heat_transfer_cover")
    assert (lo, hi) == pytest.approx((6.1 * (0.5 + 4 / 19), 6.1 * (0.5 + 15 / 19)))
    k = contexts.grid("leak")
    np.testing.assert_allclose(np.diff(np.log(k)), np.diff(np.log(k))[0])
    assert k[0] == pytest.approx(0.4 * 0.75e-5)
    assert k[-1] == pytest.approx(2.5 * 0.75e-5)
    np.testing.assert_allclose(contexts.grid("leak", convention="original"), 10 * k)
    sets = evaluation_sets(k, 0.6)
    training = sets["in_distribution"]
    np.testing.assert_allclose(sets["interpolation"], np.sqrt(training[:-1] * training[1:]))


def test_the_paper_values_of_the_heat_transfer_coefficient():
    """The values in the paper's protocol figure: twelve training values from 4.33 to 7.87."""
    sets = load_contexts().evaluation_sets("heat_transfer_cover")
    assert sets["in_distribution"][[0, -1]] == pytest.approx([4.3342, 7.8658], abs=1e-4)
    assert sets["lower_tail"][0] == pytest.approx(3.05)
    assert sets["upper_tail"][-1] == pytest.approx(9.15)


def test_an_unknown_context_or_convention_is_refused():
    contexts = load_contexts()
    with pytest.raises(KeyError, match="unknown context"):
        contexts.grid("nope")
    with pytest.raises(KeyError, match="no convention"):
        contexts.grid("heat_transfer_cover", convention="original")


def test_weather_years_are_disjoint_and_files_resolve_under_the_data_dir():
    weather = load_weather()
    roles = [set(weather.training_years), set(weather.validation_years), set(weather.test_years)]
    assert all(a.isdisjoint(b) for i, a in enumerate(roles) for b in roles[i + 1 :])
    files = weather.files("/data")
    assert files["knmi_344_2001"] == {"path": "/data/weather/knmi_344_2001.csv", "epoch_day": 1.0}
    assert len(files) == 10
    assert weather.sources("test") == ["knmi_344_2009", "knmi_344_2010"]
    assert weather.sources("validation") == ["knmi_344_2007", "knmi_344_2008"]
    assert weather.start_day == 39.0


def test_overlapping_weather_years_are_refused(tmp_path: Path):
    data = yaml.safe_load(config_path("protocol", "weather.yaml").read_text())
    data["test_years"] = [2008, 2009]
    path = tmp_path / "weather.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="disjoint"):
        load_weather(path)


def test_analysis_rules():
    assert load_analysis().profit_margin_fraction == 0.05


def test_packaged_configs_are_read_once_and_a_path_overrides_them(tmp_path: Path):
    assert load_contexts() is load_contexts()
    data = yaml.safe_load(config_path("protocol", "contexts.yaml").read_text())
    data["grid_size"] = 10
    path = tmp_path / "contexts.yaml"
    path.write_text(yaml.safe_dump(data))
    assert load_contexts(path).grid("leak").size == 10
    assert load_contexts().grid("leak").size == 20
