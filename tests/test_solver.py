from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.model import DisasterRamseyModel
from src.parameters import ModelParams
from src.solution import ModelSolution
from src.solver import SolverConfig, VFISolver


def _grid_resources(model, sol):
    K, Hh, S = np.meshgrid(sol.k_grid, sol.h_grid, np.arange(3), indexing="ij")
    return model.resources(K, Hh, S), model.production(K, Hh, S)


# --------------------------------------------------------------------------- convergence & feasibility
def test_vfi_converges(optimal_solution, quick_config):
    sol = optimal_solution
    assert sol.converged
    assert sol.residual < quick_config.tolerance
    assert sol.value_function.shape == (quick_config.n_k, quick_config.n_h, 3)
    assert sol.k_grid[0] > 0 and sol.h_grid[0] == 0.0


@pytest.mark.parametrize("name", ["optimal_solution", "restricted_solution", "fixed_solution"])
def test_policies_are_feasible(model, request, name):
    sol = request.getfixturevalue(name)
    R, Y = _grid_resources(model, sol)
    assert np.all(sol.policy_c > 0)
    assert np.all(sol.policy_ik >= 0) and np.all(sol.policy_ih >= 0)
    np.testing.assert_allclose(sol.policy_c + sol.policy_ik + sol.policy_ih, Y, rtol=1e-12)
    np.testing.assert_allclose(sol.policy_c + sol.policy_k + sol.policy_h, R, rtol=1e-12)


def test_no_disaster_ramsey_converges_to_analytical_steady_state(no_disaster_model):
    m = no_disaster_model
    ss = m.steady_state()
    sol = m.solve(SolverConfig.quick(n_k=41, n_h=4), allow_prevention=False)
    assert sol.converged
    res = m.simulate(sol, shocks=np.zeros(400, dtype=int), initial_k=0.85 * ss["K"], initial_h=0.0)
    assert res["K"].iloc[-1] == pytest.approx(ss["K"], rel=5e-3)
    assert res["C"].iloc[-1] == pytest.approx(ss["C"], rel=5e-3)


def test_no_prevention_when_p_zero(no_disaster_model):
    sol = no_disaster_model.solve(SolverConfig.quick(h_max=0.1))
    Y = sol.output[:, :, 0]
    assert np.all(sol.policy_ih[:, :, 0] <= 1e-8 * Y)


def test_no_prevention_when_eta_zero(params):
    m = DisasterRamseyModel(replace(params, eta=0.0))
    sol = m.solve(SolverConfig.quick(h_max=0.1))
    assert np.all(sol.policy_ih <= 1e-8 * sol.output)


def test_no_prevention_restriction_is_exact(model, restricted_solution):
    assert restricted_solution.regime == "no_prevention"
    assert np.all(restricted_solution.policy_ih == 0.0)
    res = model.simulate(restricted_solution, T=200, initial_h=0.05, seed=3)
    assert np.all(res["I_H"] == 0.0)
    assert res["H"].iloc[-1] < 0.05  # existing H depreciates


def test_fixed_share_restriction_is_exact(model, fixed_solution):
    sol = fixed_solution
    assert sol.regime == "fixed_share"
    np.testing.assert_allclose(sol.policy_ih / sol.output, 0.002, rtol=1e-12)
    res = model.simulate(sol, T=200, seed=3)
    np.testing.assert_allclose(res["I_H"] / res["Y"], 0.002, rtol=1e-12)


def test_inconsistent_restrictions_rejected(model, quick_config):
    with pytest.raises(ValueError):
        model.solve(quick_config, allow_prevention=False, fixed_prevention_share=0.05)
    with pytest.raises(ValueError):
        model.solve(quick_config, fixed_prevention_share=1.0)
    with pytest.raises(ValueError):
        SolverConfig(h_min=0.1)
    with pytest.raises(ValueError):
        SolverConfig(k_min=0.0)


def test_optimal_prevention_weakly_dominates_no_prevention(optimal_solution, restricted_solution, quick_config):
    gap = optimal_solution.value_function - restricted_solution.value_function
    bound = optimal_solution.diagnostics["error_bound_value_function"] + \
        restricted_solution.diagnostics["error_bound_value_function"]
    assert gap.min() >= -bound


@pytest.mark.filterwarnings("ignore:grid bounds bind")  # binds only far above the ergodic set
def test_grid_refinement_is_stable(model):
    shocks = model.generate_shocks(3000, seed=11)
    stats = []
    # The provisional economy sits close to the prevention threshold, so H/K needs a
    # reasonably fine H grid (H-moments converge more slowly than K and C).
    for n_k, n_h in [(20, 15), (40, 30)]:
        sol = model.solve(SolverConfig.quick(n_k=n_k, n_h=n_h, h_max=0.06))
        res = model.simulate(sol, shocks=shocks)
        stats.append(model.stationary_statistics(res, burn_in=500))
    coarse, fine = stats
    assert fine["mean_k"] == pytest.approx(coarse["mean_k"], rel=0.005)
    assert fine["mean_c"] == pytest.approx(coarse["mean_c"], rel=0.005)
    assert fine["mean_h_k"] == pytest.approx(coarse["mean_h_k"], abs=0.001)


def test_warm_start(model, quick_config, optimal_solution):
    again = model.solve(quick_config, initial_value=optimal_solution)
    assert again.iterations <= 2
    np.testing.assert_allclose(again.value_function, optimal_solution.value_function, atol=1e-5)


def test_reoptimization_reproduces_grid_policy(model, optimal_solution):
    sol = optimal_solution
    solver = VFISolver.from_solution(model, sol)
    K, Hh, S = np.meshgrid(sol.k_grid, sol.h_grid, np.arange(3), indexing="ij")
    out = solver.optimize_at(sol.value_function, K, Hh, S)
    np.testing.assert_allclose(out["K_next"], sol.policy_k, rtol=1e-12)
    np.testing.assert_allclose(out["H_next"], sol.policy_h, rtol=1e-12, atol=1e-15)


def test_save_and_load(optimal_solution, tmp_path):
    path = tmp_path / "sol.npz"
    optimal_solution.save(path)
    loaded = ModelSolution.load(path)
    assert loaded.params == optimal_solution.params and loaded.config == optimal_solution.config
    np.testing.assert_array_equal(loaded.value_function, optimal_solution.value_function)
    assert loaded.regime == optimal_solution.regime


def test_calibrated_baseline_solves():
    m = DisasterRamseyModel(ModelParams.baseline())
    sol = m.solve(SolverConfig.quick(n_k=15, n_h=10))
    assert sol.converged
    ss = m.mean_damage_steady_state()
    res = m.simulate(sol, T=1500, initial_k=ss["K"], initial_h=ss["H"], seed=1)
    stats = m.stationary_statistics(res, burn_in=300)
    # long-run prevention ratio close to member A's target H/K = 0.00291
    assert stats["mean_h_k"] == pytest.approx(ss["h"], rel=0.25)
    assert stats["mean_k"] == pytest.approx(ss["K"], rel=0.01)


def test_euler_residuals_small_at_interior_state(model, optimal_solution):
    sol = optimal_solution
    K0 = model.mean_damage_steady_state()["K"]
    out = model.euler_residuals(sol, K0, 0.02, 0)
    assert abs(out["residual_k"]) < 0.02
    if out["I_H"] == 0.0:  # KKT: marginal value of H below its cost
        assert out["residual_h"] < 0.02
