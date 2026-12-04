from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.model import DisasterRamseyModel


def test_same_seed_same_shocks(model):
    a = model.generate_shocks(500, seed=42)
    b = model.generate_shocks(500, seed=42)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, model.generate_shocks(500, seed=43))


def test_shock_frequencies(model, params):
    s = model.generate_shocks(200_000, seed=0)
    freq = np.bincount(s, minlength=3) / s.size
    np.testing.assert_allclose(freq, params.probabilities, atol=0.005)


def test_common_uniforms_are_monotone_in_p(params):
    u = np.random.default_rng(0).random(5000)
    low = DisasterRamseyModel(replace(params, p=0.2)).generate_shocks(None, uniforms=u)
    high = DisasterRamseyModel(replace(params, p=0.6)).generate_shocks(None, uniforms=u)
    assert np.all((high > 0) >= (low > 0))  # every disaster year under low p is one under high p


def test_custom_shocks_respected(model, optimal_solution):
    shocks = np.zeros(60, dtype=int)
    shocks[20] = 2
    res = model.simulate(optimal_solution, shocks=shocks)
    assert len(res) == 60
    np.testing.assert_array_equal(res["s"].to_numpy(), shocks)
    assert res["loss_k"].iloc[20] > 0 and res["loss_k"].drop(index=20).eq(0).all()
    with pytest.raises(ValueError):
        model.simulate(optimal_solution, T=50, shocks=shocks)
    with pytest.raises(ValueError):
        model.simulate(optimal_solution, shocks=np.array([0, 3]))


@pytest.mark.parametrize("name", ["optimal_solution", "restricted_solution", "fixed_solution"])
def test_simulation_accounting(model, params, request, name):
    sol = request.getfixturevalue(name)
    res = model.simulate(sol, T=1500, initial_h=0.01, seed=5)
    assert (res["C"] > 0).all() and (res["I_K"] >= 0).all() and (res["I_H"] >= 0).all()
    np.testing.assert_allclose(res["C"] + res["I_K"] + res["I_H"], res["Y"], rtol=1e-12)
    np.testing.assert_allclose(res["K_next"], (1 - params.delta_k) * res["K_surv"] + res["I_K"], rtol=1e-12)
    np.testing.assert_allclose(res["H_next"], (1 - params.delta_h) * res["H_surv"] + res["I_H"], rtol=1e-12)
    np.testing.assert_array_equal(res["K_next"].to_numpy()[:-1], res["K"].to_numpy()[1:])
    np.testing.assert_array_equal(res["H_next"].to_numpy()[:-1], res["H"].to_numpy()[1:])
    np.testing.assert_allclose(res["Y"], model.production(res["K"].to_numpy(), res["H"].to_numpy(),
                                                          res["s"].to_numpy()), rtol=1e-12)
    np.testing.assert_allclose(res["loss_k"], res["D_K"] * res["K"])
    assert not res["out_of_domain"].any()
    assert res["K"].between(sol.k_grid[0], sol.k_grid[-1]).all()
    assert res["H"].between(0.0, sol.h_grid[-1]).all()


def test_out_of_domain_raises(model, optimal_solution):
    with pytest.raises(ValueError):
        model.simulate(optimal_solution, T=10, initial_k=10 * optimal_solution.k_grid[-1])
    res = model.simulate(optimal_solution, T=5, initial_k=1.05 * optimal_solution.k_grid[-1],
                         allow_out_of_domain=True, seed=0)
    assert res["out_of_domain"].iloc[0]


def test_inconsistent_parameters_rejected(params, optimal_solution):
    other = DisasterRamseyModel(replace(params, p=0.6))
    with pytest.raises(ValueError):
        other.simulate(optimal_solution, T=10)
    with pytest.raises(ValueError):
        other.welfare(optimal_solution, 3.5, 0.0)


def test_reoptimize_policy_feasible(model, optimal_solution):
    res = model.simulate(optimal_solution, T=40, seed=2, policy_method="reoptimize")
    assert (res["C"] > 0).all() and (res["I_H"] >= 0).all() and (res["I_K"] >= 0).all()
    np.testing.assert_allclose(res["C"] + res["I_K"] + res["I_H"], res["Y"], rtol=1e-12)


def test_stationary_statistics(model, optimal_solution):
    res = model.simulate(optimal_solution, T=2000, seed=1)
    st = model.stationary_statistics(res, burn_in=200)
    assert st["n_obs"] == 1800
    assert st["mean_h_k"] == pytest.approx((res["H"] / res["K"]).iloc[200:].mean())
    assert st["ratio_mean_h_mean_k"] == pytest.approx(res["H"].iloc[200:].mean() / res["K"].iloc[200:].mean())
    for key in ("mean_k", "mean_h", "mean_y", "mean_c", "std_y", "std_c", "mean_i_k", "mean_i_h",
                "mean_i_k_y", "mean_i_h_y", "mean_total_investment_y", "mean_damage_k",
                "mean_damage_h", "mean_loss_k", "mean_loss_h"):
        assert key in st
    with pytest.raises(ValueError):
        model.stationary_statistics(res, burn_in=2000)
    cond = model.conditional_statistics(res, burn_in=200)
    assert set(cond.index) <= {0, 1, 2}
    assert cond.loc[0, "mean_damage_k"] == 0.0
    blocks = model.block_means(res, burn_in=200, n_blocks=4)
    assert len(blocks) == 4


def test_simulate_paths_shape(model, optimal_solution):
    out = model.simulate_paths(optimal_solution, n_paths=7, T=30, seed=0)
    assert out["C"].shape == (7, 30) and out["s"].shape == (7, 30)
