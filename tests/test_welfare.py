from __future__ import annotations

import numpy as np
import pytest

from src.welfare import consumption_equivalent

BETA = 0.96


def test_cev_zero_for_identical_welfare():
    assert consumption_equivalent(20.0, 20.0, BETA, 1.0) == pytest.approx(0.0, abs=1e-15)
    assert consumption_equivalent(-5.0, -5.0, BETA, 2.0) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0])
def test_higher_welfare_gives_positive_cev(sigma):
    assert consumption_equivalent(1.0, 1.1, BETA, sigma) > 0
    assert consumption_equivalent(1.1, 1.0, BETA, sigma) < 0


@pytest.mark.parametrize("sigma", [0.5, 1.0, 1.0 + 1e-9, 2.0, 5.0])
def test_cev_exact_for_constant_consumption(sigma):
    def u(c):
        # expm1 form: the naive (c**(1-sigma) - 1)/(1-sigma) loses ~7 digits at sigma = 1 + 1e-9
        return np.log(c) if abs(sigma - 1) < 1e-12 else np.expm1((1 - sigma) * np.log(c)) / (1 - sigma)

    c_a, c_b = 1.0, 1.03
    W_A, W_B = u(c_a) / (1 - BETA), u(c_b) / (1 - BETA)
    assert consumption_equivalent(W_A, W_B, BETA, sigma) == pytest.approx(0.03, rel=1e-7)
    T = 50  # finite horizon variant
    S = (1 - BETA ** T) / (1 - BETA)
    assert consumption_equivalent(u(c_a) * S, u(c_b) * S, BETA, sigma, horizon=T) == pytest.approx(0.03, rel=1e-7)


def test_crra_cev_converges_to_log():
    W_A, W_B = 10.0, 10.5
    log_cev = consumption_equivalent(W_A, W_B, BETA, 1.0)
    for eps in (1e-3, 1e-5, 1e-8):
        assert consumption_equivalent(W_A, W_B, BETA, 1.0 + eps) == pytest.approx(log_cev, rel=10 * eps + 1e-9)
        assert consumption_equivalent(W_A, W_B, BETA, 1.0 - eps) == pytest.approx(log_cev, rel=10 * eps + 1e-9)


def test_invalid_power_base_rejected():
    with pytest.raises(ValueError):  # sigma = 2: 1 - (1-beta) W must be positive
        consumption_equivalent(30.0, 31.0, BETA, 2.0)


def test_value_function_welfare_and_monte_carlo(model, optimal_solution):
    K0 = model.mean_damage_steady_state()["K"]
    W = model.welfare(optimal_solution, K0, 0.0)
    V = [model.welfare(optimal_solution, K0, 0.0, s) for s in range(3)]
    assert W == pytest.approx(np.dot(model.params.probabilities, V))
    mc = model.expected_lifetime_utility(optimal_solution, K0, 0.0, T=200, n_paths=300, seed=0)
    # differences come from Monte Carlo noise and policy interpolation between grid nodes
    assert mc["mean"] == pytest.approx(mc["value_function"], abs=4 * mc["std_error"] + 0.01)


def test_discounted_utility_with_terminal_value(model, optimal_solution):
    res = model.simulate(optimal_solution, T=100, seed=4)
    plain = model.discounted_utility(res, terminal_value=False)
    full = model.discounted_utility(res, solution=optimal_solution)
    beta = model.params.beta
    assert plain == pytest.approx(np.sum(beta ** np.arange(100) * res["utility"]))
    expected_terminal = beta ** 100 * model.welfare(optimal_solution, res["K_next"].iloc[-1], res["H_next"].iloc[-1])
    assert full - plain == pytest.approx(expected_terminal)


def test_compare_welfare(model, optimal_solution, restricted_solution):
    K0 = model.mean_damage_steady_state()["K"]
    out = model.compare_welfare(restricted_solution, optimal_solution, K0, 0.0)
    assert out["cev"] >= -1e-6
