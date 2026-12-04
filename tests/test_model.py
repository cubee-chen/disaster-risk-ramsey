from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.model import DisasterRamseyModel
from src.parameters import ModelParams

K, H = 3.5, 0.05


# --------------------------------------------------------------------------- damage
def test_no_damage_in_state_zero(model):
    assert model.damage_k(K, H, 0) == 0.0
    assert model.damage_h(0) == 0.0


@pytest.mark.parametrize("s, d", [(1, 0.02), (2, 0.10)])
def test_damage_equals_unprotected_rate_without_prevention(model, s, d):
    assert model.damage_k(K, 0.0, s) == pytest.approx(d)


def test_damage_equals_unprotected_rate_when_eta_zero(params):
    m = DisasterRamseyModel(replace(params, eta=0.0))
    assert m.damage_k(K, H, 2) == pytest.approx(params.d2)


def test_damage_decreases_in_H_and_increases_in_K(model):
    hs = np.linspace(0.0, 0.5, 20)
    assert np.all(np.diff(model.damage_k(K, hs, 2)) < 0)
    ks = np.linspace(1.0, 6.0, 20)
    assert np.all(np.diff(model.damage_k(ks, H, 2)) > 0)
    # diminishing marginal damage reduction: D_K convex in H
    assert np.all(np.diff(model.damage_k(K, hs, 2), 2) > 0)


def test_prevention_damage(model, params):
    np.testing.assert_allclose(model.damage_h(np.array([0, 1, 2])), params.rho * params.damage_rates)


def test_domain_errors(model):
    with pytest.raises(ValueError):
        model.damage_k(0.0, H, 1)
    with pytest.raises(ValueError):
        model.damage_k(K, -0.1, 1)
    with pytest.raises(ValueError):
        model.damage_k(K, H, 3)


def test_array_broadcasting(model):
    out = model.production(np.array([3.0, 4.0]), 0.0, np.array([0, 2]))
    assert out.shape == (2,)


# --------------------------------------------------------------------------- production & laws of motion
def test_production_uses_surviving_capital(model, params):
    Q = (1.0 - model.damage_k(K, H, 2)) * K
    assert model.surviving_capital(K, H, 2) == pytest.approx(Q)
    assert model.production(K, H, 2) == pytest.approx(params.A * Q ** params.alpha)
    assert model.production(K, H, 0) == pytest.approx(K ** params.alpha)


def test_capital_accumulation_and_resource_constraint(model, params):
    s, i_k, i_h = 2, 0.2, 0.01
    k_next, h_next = model.capital_transition(K, H, s, i_k, i_h)
    D_K, D_H = model.damage_k(K, H, s), model.damage_h(s)
    assert k_next == pytest.approx((1 - params.delta_k) * (1 - D_K) * K + i_k)
    assert h_next == pytest.approx((1 - params.delta_h) * (1 - D_H) * H + i_h)
    C = model.consumption(K, H, s, i_k, i_h)
    assert C == pytest.approx(model.production(K, H, s) - i_k - i_h)
    assert C + k_next + h_next == pytest.approx(model.resources(K, H, s))
    with pytest.raises(ValueError):
        model.capital_transition(K, H, s, -0.1, 0.0)


# --------------------------------------------------------------------------- preferences
def test_log_utility(model):
    assert model.utility(2.0) == pytest.approx(np.log(2.0))
    assert model.marginal_utility(2.0) == pytest.approx(0.5)
    assert model.utility(0.0) == -np.inf and model.utility(-1.0) == -np.inf


def test_crra_utility_and_continuity_at_one(params):
    m2 = DisasterRamseyModel(replace(params, sigma=2.0))
    assert m2.utility(2.0) == pytest.approx((2.0 ** -1 - 1) / -1)
    assert m2.marginal_utility(2.0) == pytest.approx(0.25)
    for eps in (1e-6, 1e-9, 1e-12):
        m_near = DisasterRamseyModel(replace(params, sigma=1.0 + eps))
        assert m_near.utility(3.0) == pytest.approx(np.log(3.0), rel=1e-5)


def test_marginal_utility_matches_finite_difference(params):
    for sigma in (0.5, 1.0, 3.0):
        m = DisasterRamseyModel(replace(params, sigma=sigma))
        c, h = 1.3, 1e-6
        fd = (m.utility(c + h) - m.utility(c - h)) / (2 * h)
        assert m.marginal_utility(c) == pytest.approx(fd, rel=1e-6)


# --------------------------------------------------------------------------- derivatives
@pytest.mark.parametrize("s", [1, 2])
def test_analytical_derivatives_match_finite_differences(model, s):
    e = 1e-6
    dDK, dDH = model.damage_k_derivatives(K, H, s)
    assert dDK == pytest.approx((model.damage_k(K + e, H, s) - model.damage_k(K - e, H, s)) / (2 * e), rel=1e-6)
    assert dDH == pytest.approx((model.damage_k(K, H + e, s) - model.damage_k(K, H - e, s)) / (2 * e), rel=1e-6)
    Q_K, Q_H = model.surviving_capital_derivatives(K, H, s)
    q = model.surviving_capital
    assert Q_K == pytest.approx((q(K + e, H, s) - q(K - e, H, s)) / (2 * e), rel=1e-6)
    assert Q_H == pytest.approx((q(K, H + e, s) - q(K, H - e, s)) / (2 * e), rel=1e-6)
    Y_K, Y_H = model.production_derivatives(K, H, s)
    y = model.production
    assert Y_K == pytest.approx((y(K + e, H, s) - y(K - e, H, s)) / (2 * e), rel=1e-6)
    assert Y_H == pytest.approx((y(K, H + e, s) - y(K, H - e, s)) / (2 * e), rel=1e-6)


# --------------------------------------------------------------------------- steady states
def test_no_disaster_steady_state_satisfies_euler(model, params):
    ss = model.steady_state()
    mpk = params.alpha * ss["K"] ** (params.alpha - 1)
    assert params.beta * (mpk + 1 - params.delta_k) == pytest.approx(1.0)
    assert ss["C"] == pytest.approx(ss["Y"] - params.delta_k * ss["K"])
    assert ss["H"] == 0.0 and ss["I_H"] == 0.0


def test_mean_damage_steady_state_reduces_to_ramsey_when_p_zero(params):
    m = DisasterRamseyModel(replace(params, p=0.0))
    a, b = m.steady_state(), m.mean_damage_steady_state()
    assert b["K"] == pytest.approx(a["K"], rel=1e-12) and b["H"] == 0.0


def test_mean_damage_steady_state_matches_member_A():
    from src import calibration

    P = calibration.baseline()
    ours = DisasterRamseyModel(ModelParams.baseline()).mean_damage_steady_state()
    theirs = calibration.steady_state(P)
    for key in ("K", "H", "Y", "C", "I_K", "I_H", "h", "D_K"):
        assert ours[key] == pytest.approx(theirs[key], rel=1e-9), key
    # and the calibration targets of member A's memo
    assert ours["K_Y"] == pytest.approx(4.458, abs=1e-3)
    assert ours["h"] == pytest.approx(0.00291, abs=1e-5)


def test_resources_match_member_A(model):
    from src import calibration

    P = calibration.baseline()
    m = DisasterRamseyModel(ModelParams.baseline())
    for s in (0, 1, 2):
        assert m.resources(9.9, 0.03, s) == pytest.approx(P.resources(9.9, 0.03, s), rel=1e-14)
