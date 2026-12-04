"""Welfare measures and consumption-equivalent variation (CEV).

Four distinct objects:

1. conditional value      V(K, H, s)            -> :func:`conditional_value`
2. pre-shock value        W(K, H) = sum_j p_j V -> :func:`pre_shock_value`
3. realised discounted utility of one path      -> :func:`discounted_utility`
4. expected lifetime utility (Monte Carlo)      -> :func:`expected_lifetime_utility`

CEV (regime A = reference, regime B = alternative): the proportional increase
lambda in *all* of A's consumption that makes A's welfare equal to B's.
With S = sum_{t<T} beta^t (S = 1/(1-beta) for an infinite horizon):

    log utility : lambda = exp((W_B - W_A) / S) - 1
    CRRA        : lambda = [(1 + (1-sigma) W_B / S) / (1 + (1-sigma) W_A / S)]^(1/(1-sigma)) - 1

which reduces to the specification's formulas when T is infinite. The CRRA
formula relies on the normalised utility (C^(1-sigma) - 1)/(1-sigma).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .interpolation import bilinear_eval, bilinear_weights, in_domain
from .simulation import Simulator, generate_shocks, validate_shocks
from .solution import ModelSolution

if TYPE_CHECKING:  # pragma: no cover
    from .model import DisasterRamseyModel


def _check_domain(solution: ModelSolution, k, h) -> None:
    if not np.all(in_domain(solution.k_grid, solution.h_grid, k, h)):
        raise ValueError("welfare requested outside the solution grid; no extrapolation is done")


def conditional_value(solution: ModelSolution, k, h, s):
    """V(K, H, s) by bilinear interpolation of the converged value function."""
    k, h, s = np.broadcast_arrays(np.asarray(k, float), np.asarray(h, float), np.asarray(s))
    _check_domain(solution, k, h)
    s = validate_shocks(s)
    ik, wk, ih, wh = bilinear_weights(solution.k_grid, solution.h_grid, k, h)
    V = solution.value_function
    out = sum(np.where(s == j, bilinear_eval(V[:, :, j], ik, wk, ih, wh), 0.0) for j in range(3))
    return float(out) if out.ndim == 0 else out


def pre_shock_value(solution: ModelSolution, k, h):
    """W(K, H) = sum_j p_j V(K, H, j): value before the period's shock is drawn."""
    k, h = np.broadcast_arrays(np.asarray(k, float), np.asarray(h, float))
    _check_domain(solution, k, h)
    ik, wk, ih, wh = bilinear_weights(solution.k_grid, solution.h_grid, k, h)
    out = bilinear_eval(solution.expected_value, ik, wk, ih, wh)
    return float(out) if out.ndim == 0 else out


def discounted_utility(results: pd.DataFrame, beta: float, solution: ModelSolution | None = None,
                       terminal_value: bool = True) -> float:
    """sum_{t<T} beta^t u(C_t), plus beta^T W(K_T, H_T) if `solution` is given.

    The terminal stocks are the last row's K_next, H_next; `solution` must be
    the one that generated the path.
    """
    u = results["utility"].to_numpy()
    disc = beta ** np.arange(u.size)
    total = float(disc @ u)
    if solution is not None and terminal_value:
        if abs(solution.params.beta - beta) > 0.0:
            raise ValueError("beta does not match the solution's discount factor")
        K_T, H_T = results["K_next"].iloc[-1], results["H_next"].iloc[-1]
        total += beta ** u.size * pre_shock_value(solution, K_T, H_T)
    return total


def expected_lifetime_utility(model: "DisasterRamseyModel", solution: ModelSolution, initial_k: float,
                              initial_h: float, T: int = 500, n_paths: int = 200, seed=None,
                              initial_state: int | None = None, terminal_value: bool = True,
                              policy_method: str = "interpolate") -> dict[str, float]:
    """Monte Carlo estimate of E_0 sum_t beta^t u(C_t) from (K0, H0).

    If `initial_state` is None the first shock is random (compare with
    W(K0, H0)); otherwise period 0 has state `initial_state` (compare with
    V(K0, H0, s)). With `terminal_value`, beta^T W(K_T, H_T) closes the sum.
    """
    P = model.params
    shocks = generate_shocks(P.probabilities, T, seed=seed, n_paths=n_paths)
    if initial_state is not None:
        shocks[:, 0] = int(initial_state)
    sim = Simulator(model, solution, policy_method=policy_method)
    res = sim.run(shocks, initial_k, initial_h)
    disc = P.beta ** np.arange(T)
    values = res["utility"] @ disc
    if terminal_value:
        values = values + P.beta ** T * pre_shock_value(solution, res["K_next"][:, -1], res["H_next"][:, -1])
    benchmark = (pre_shock_value(solution, initial_k, initial_h) if initial_state is None
                 else conditional_value(solution, initial_k, initial_h, initial_state))
    return {"mean": float(values.mean()),
            "std_error": float(values.std(ddof=1) / np.sqrt(n_paths)) if n_paths > 1 else float("nan"),
            "n_paths": int(n_paths), "T": int(T), "value_function": float(benchmark)}


def consumption_equivalent(W_A, W_B, beta: float, sigma: float, horizon: int | None = None):
    """CEV of regime B relative to reference regime A (0.01 = 1% of consumption).

    `horizon=None` means infinite-horizon welfare (value functions); pass the
    number of periods T for finite-horizon sums without terminal value.
    """
    W_A = np.asarray(W_A, dtype=float)
    W_B = np.asarray(W_B, dtype=float)
    if not (0.0 < beta < 1.0) or sigma <= 0.0:
        raise ValueError("need 0 < beta < 1 and sigma > 0")
    S = 1.0 / (1.0 - beta) if horizon is None else (1.0 - beta ** int(horizon)) / (1.0 - beta)
    if abs(sigma - 1.0) < 1e-12:
        out = np.expm1((W_B - W_A) / S)
    else:
        a = 1.0 - sigma
        base_A = 1.0 + a * W_A / S
        base_B = 1.0 + a * W_B / S
        if np.any(base_A <= 0.0) or np.any(base_B <= 0.0):
            raise ValueError("invalid welfare values for CRRA CEV: 1 + (1-sigma) W / S must be "
                             "positive (were they computed with the normalised utility?)")
        # log1p/expm1 form: numerically stable as sigma -> 1
        out = np.expm1((np.log1p(a * W_B / S) - np.log1p(a * W_A / S)) / a)
    return float(out) if out.ndim == 0 else out
