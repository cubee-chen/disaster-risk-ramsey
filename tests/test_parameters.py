from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from conftest import ROOT
from src.parameters import ModelParams


def test_default_is_valid_and_probabilities_sum_to_one(params):
    assert params.probabilities.sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(params.probabilities, [0.6, 0.32, 0.08])
    np.testing.assert_allclose(params.damage_rates, [0.0, 0.02, 0.10])
    assert params.mean_damage_rate == pytest.approx(0.32 * 0.02 + 0.08 * 0.10)


@pytest.mark.parametrize("p, pi", [(0.0, 0.0), (1.0, 1.0), (0.37, 0.61)])
def test_probabilities_sum_to_one_everywhere(params, p, pi):
    probs = replace(params, p=p, pi=pi).probabilities
    assert probs.sum() == pytest.approx(1.0, abs=1e-15)
    assert np.all(probs >= 0.0)


@pytest.mark.parametrize("change", [{"p": 1.2}, {"p": -0.1}, {"pi": 1.5}, {"pi": -0.01}])
def test_invalid_probabilities(params, change):
    with pytest.raises(ValueError):
        replace(params, **change)


@pytest.mark.parametrize("change", [{"delta_k": 1.0}, {"delta_k": -0.1}, {"delta_h": 1.0}, {"delta_h": -0.01}])
def test_invalid_depreciation(params, change):
    with pytest.raises(ValueError):
        replace(params, **change)


@pytest.mark.parametrize("change", [{"d1": 0.2, "d2": 0.1}, {"d2": 1.0}, {"d1": -0.01}, {"eta": -1.0},
                                    {"rho": 1.5}, {"rho": -0.1}])
def test_invalid_damage_parameters(params, change):
    with pytest.raises(ValueError):
        replace(params, **change)


@pytest.mark.parametrize("change", [{"sigma": 0.0}, {"sigma": -1.0}, {"beta": 1.0}, {"beta": 0.0},
                                    {"alpha": 1.0}, {"A": 0.0}, {"L": -1.0}])
def test_invalid_utility_and_technology(params, change):
    with pytest.raises(ValueError):
        replace(params, **change)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_rejected(params, bad):
    with pytest.raises(ValueError):
        replace(params, eta=bad)


def test_non_numeric_rejected(params):
    with pytest.raises(TypeError):
        replace(params, eta="5")


def test_frozen(params):
    with pytest.raises(FrozenInstanceError):
        params.p = 0.5  # type: ignore[misc]


def test_replace_creates_new_object(params):
    new = replace(params, p=0.6)
    assert new.p == 0.6 and params.p == 0.4


def test_json_round_trip(params, tmp_path):
    path = tmp_path / "p.json"
    params.to_json(path, metadata={"status": "provisional"})
    assert ModelParams.from_json(path) == params
    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps(params.to_dict()))
    assert ModelParams.from_json(flat) == params


def test_from_dict_rejects_unknown_and_missing(params):
    data = params.to_dict()
    with pytest.raises(KeyError):
        ModelParams.from_dict({**data, "M": 0.1})
    data.pop("eta")
    with pytest.raises(KeyError):
        ModelParams.from_dict(data)


def test_baseline_matches_member_A_calibration():
    from src import calibration

    P = calibration.baseline()
    mp = ModelParams.baseline()
    assert mp.beta == P.beta and mp.delta_k == P.delta_K and mp.delta_h == P.delta_H
    assert mp.eta == P.eta and mp.d1 == P.d1 and mp.d2 == P.d2 and mp.rho == P.rho
    assert mp.sigma == 1.0 and mp.L == 1.0


def test_config_files_load_and_baseline_json_is_current():
    prov = ModelParams.from_json(ROOT / "config" / "provisional.json")
    assert prov == ModelParams.default()
    base = ModelParams.from_json(ROOT / "config" / "baseline.json")
    for key, value in ModelParams.baseline().to_dict().items():
        assert getattr(base, key) == pytest.approx(value, rel=1e-12), key
