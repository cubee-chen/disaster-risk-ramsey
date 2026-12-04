"""Simulation engine and long-run (stationary) statistics.

Policy evaluation at off-grid states
------------------------------------
``policy_method="interpolate"`` (default): bilinearly interpolate the
investment shares i_K = I_K / Y and i_H = I_H / Y over (K, H) for the realised
state s, then rebuild

    I_K = i_K Y,  I_H = i_H Y,  C = Y - I_K - I_H,
    K' = (1-delta_k) K_surv + I_K,  H' = (1-delta_h) H_surv + I_H

at the actual continuous state. Interpolated shares are convex combinations
of feasible shares, so I_K >= 0, I_H >= 0 and C > 0 always hold, and the
resource constraint and laws of motion hold exactly. Under the no-prevention
and fixed-share regimes i_H is imposed exactly (0 or tau).

``policy_method="reoptimize"``: solve the one-period Bellman problem at the
actual state using the solution's value function. Exact corners off the grid;
slower (use for short paths, e.g. threshold checks).

Forced shock paths: when ``shocks`` is supplied the planner still follows the
policy solved under the stochastic environment (it does not foresee the path).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .interpolation import bilinear_eval_by_state, bilinear_weights, in_domain
from .solution import ModelSolution

if TYPE_CHECKING:  # pragma: no cover
    from .model import DisasterRamseyModel

POLICY_METHODS = ("interpolate", "reoptimize")
SIM_COLUMNS = ("t", "s", "K", "H", "K_surv", "H_surv", "D_K", "D_H", "loss_k", "loss_h",
               "Y", "C", "I_K", "I_H", "K_next", "H_next", "utility", "out_of_domain")


# ============================================================================
# shocks
# ============================================================================

def shocks_from_uniforms(probabilities: np.ndarray, uniforms) -> np.ndarray:
    """Map U(0,1) draws into states {0,1,2}.

    Use the same uniforms for economies with different (p, pi) to obtain
    comparable (common-random-number) disaster histories.
    """
    u = np.asarray(uniforms, dtype=float)
    if np.any((u < 0.0) | (u >= 1.0)):
        raise ValueError("uniform draws must lie in [0, 1)")
    cum = np.cumsum(probabilities)[:-1]
    return np.searchsorted(cum, u, side="right").astype(np.int64)


def generate_shocks(probabilities: np.ndarray, T: int, seed=None, n_paths: int | None = None,
                    uniforms=None) -> np.ndarray:
    """i.i.d. disaster states; shape (T,) or (n_paths, T). Reproducible with `seed`."""
    if uniforms is None:
        if T is None or int(T) < 1:
            raise ValueError("T must be a positive integer")
        rng = np.random.default_rng(seed)
        size = int(T) if n_paths is None else (int(n_paths), int(T))
        uniforms = rng.random(size)
    return shocks_from_uniforms(probabilities, uniforms)


def validate_shocks(shocks) -> np.ndarray:
    s = np.asarray(shocks)
    if s.size == 0:
        raise ValueError("empty shock sequence")
    if not np.issubdtype(s.dtype, np.integer):
        if not np.all(np.equal(np.mod(s, 1), 0)):
            raise ValueError("shocks must be integers in {0, 1, 2}")
        s = s.astype(np.int64)
    if np.any((s < 0) | (s > 2)):
        raise ValueError("shocks must be integers in {0, 1, 2}")
    return s


# ============================================================================
# simulator
# ============================================================================

class Simulator:
    """Simulate one or many paths under a solved policy.

    Parameters
    ----------
    model, solution : the solution must belong to `model.params`.
    policy_method : "interpolate" or "reoptimize".
    allow_out_of_domain : if False (default) a state leaving the solution's
        grid raises ValueError. If True the policy shares are evaluated at the
        nearest grid point (still feasible) and the period is flagged in the
        column ``out_of_domain``.
    """

    def __init__(self, model: "DisasterRamseyModel", solution: ModelSolution,
                 policy_method: str = "interpolate", allow_out_of_domain: bool = False) -> None:
        solution.check_params(model.params)
        if policy_method not in POLICY_METHODS:
            raise ValueError(f"policy_method must be one of {POLICY_METHODS}")
        self.model = model
        self.solution = solution
        self.params = model.params
        self.policy_method = policy_method
        self.allow_out_of_domain = allow_out_of_domain
        self._solver = None
        if policy_method == "reoptimize":
            from .solver import VFISolver
            self._solver = VFISolver.from_solution(model, solution)

    # ------------------------------------------------------------------ #
    def policy(self, k, h, s) -> dict[str, np.ndarray]:
        """Feasible policy at continuous states; arrays broadcast together."""
        sol, m, P = self.solution, self.model, self.params
        k, h, s = np.broadcast_arrays(np.asarray(k, float), np.asarray(h, float), np.asarray(s))
        s = validate_shocks(s) if s.size else s
        inside = in_domain(sol.k_grid, sol.h_grid, k, h)
        if not np.all(inside) and not self.allow_out_of_domain:
            bad = np.flatnonzero(~inside.ravel())[0]
            raise ValueError(
                f"state outside the solution grid: K={k.ravel()[bad]:.6g}, H={h.ravel()[bad]:.6g} "
                f"(grid K in [{sol.k_grid[0]:.6g}, {sol.k_grid[-1]:.6g}], H in [0, {sol.h_grid[-1]:.6g}]). "
                "Expand the grid or pass allow_out_of_domain=True.")

        Y = m.production(k, h, s)
        rk = (1.0 - P.delta_k) * m.surviving_capital(k, h, s)
        rh = (1.0 - P.delta_h) * m.surviving_prevention(h, s)

        if self.policy_method == "reoptimize":
            if not np.all(inside):
                raise ValueError("policy re-optimisation requires states inside the grid")
            out = self._solver.optimize_at(sol.value_function, k, h, s)
            I_K, I_H = out["I_K"], out["I_H"]
        else:
            kc = np.clip(k, sol.k_grid[0], sol.k_grid[-1])
            hc = np.clip(h, sol.h_grid[0], sol.h_grid[-1])
            ik, wk, ih, wh = bilinear_weights(sol.k_grid, sol.h_grid, kc, hc)
            share_k = bilinear_eval_by_state(sol.share_ik, ik, wk, ih, wh, s)
            if sol.regime == "no_prevention":
                share_h = np.zeros_like(share_k)
            elif sol.regime == "fixed_share":
                share_h = np.full_like(share_k, sol.fixed_prevention_share)
            else:
                share_h = bilinear_eval_by_state(sol.share_ih, ik, wk, ih, wh, s)
            I_K, I_H = share_k * Y, share_h * Y

        C = Y - I_K - I_H
        return {"Y": Y, "I_K": I_K, "I_H": I_H, "C": C, "K_next": rk + I_K, "H_next": rh + I_H,
                "share_ik": I_K / Y, "share_ih": I_H / Y, "out_of_domain": ~inside}

    # ------------------------------------------------------------------ #
    def run(self, shocks: np.ndarray, initial_k, initial_h) -> dict[str, np.ndarray]:
        """Simulate paths; `shocks` has shape (n_paths, T). Returns (n_paths, T) arrays."""
        m, P = self.model, self.params
        shocks = validate_shocks(shocks)
        if shocks.ndim != 2:
            raise ValueError("Simulator.run expects shocks of shape (n_paths, T)")
        n, T = shocks.shape
        K = np.broadcast_to(np.asarray(initial_k, dtype=float), (n,)).copy()
        H = np.broadcast_to(np.asarray(initial_h, dtype=float), (n,)).copy()
        if np.any(K <= 0.0) or np.any(H < 0.0):
            raise ValueError("initial capital must satisfy K > 0 and H >= 0")

        out = {name: np.empty((n, T)) for name in SIM_COLUMNS if name not in ("t", "s", "out_of_domain")}
        out["out_of_domain"] = np.zeros((n, T), dtype=bool)
        for t in range(T):
            s = shocks[:, t]
            D_K = m.damage_k(K, H, s)
            D_H = m.damage_h(s)
            pol = self.policy(K, H, s)
            out["K"][:, t], out["H"][:, t] = K, H
            out["D_K"][:, t], out["D_H"][:, t] = D_K, D_H
            out["K_surv"][:, t] = (1.0 - D_K) * K
            out["H_surv"][:, t] = (1.0 - D_H) * H
            out["loss_k"][:, t] = D_K * K
            out["loss_h"][:, t] = D_H * H
            for name in ("Y", "C", "I_K", "I_H", "K_next", "H_next"):
                out[name][:, t] = pol[name]
            out["utility"][:, t] = m.utility(pol["C"])
            out["out_of_domain"][:, t] = pol["out_of_domain"]
            K, H = pol["K_next"], pol["H_next"]
        out["s"] = shocks
        return out

    def simulate(self, shocks: np.ndarray, initial_k, initial_h) -> pd.DataFrame:
        """One path as a DataFrame (one row per period)."""
        res = self.run(np.atleast_2d(shocks), initial_k, initial_h)
        T = res["s"].shape[1]
        df = pd.DataFrame({name: (np.arange(T) if name == "t" else res[name][0]) for name in SIM_COLUMNS})
        df["s"] = df["s"].astype(int)
        df.attrs.update({"beta": self.params.beta, "regime": self.solution.regime,
                         "policy_method": self.policy_method})
        return df


# ============================================================================
# long-run statistics
# ============================================================================

def _after_burn_in(results: pd.DataFrame, burn_in: int) -> pd.DataFrame:
    if not isinstance(results, pd.DataFrame):
        raise TypeError("results must be the DataFrame returned by simulate()")
    burn_in = int(burn_in)
    if burn_in < 0 or burn_in >= len(results):
        raise ValueError(f"burn_in must satisfy 0 <= burn_in < T = {len(results)}")
    return results.iloc[burn_in:]


def _moments(df: pd.DataFrame) -> dict[str, float]:
    total_inv = df["I_K"] + df["I_H"]
    return {
        "n_obs": int(len(df)),
        "mean_k": df["K"].mean(), "mean_h": df["H"].mean(),
        "mean_y": df["Y"].mean(), "mean_c": df["C"].mean(),
        "std_k": df["K"].std(ddof=1) if len(df) > 1 else 0.0,
        "std_y": df["Y"].std(ddof=1) if len(df) > 1 else 0.0,
        "std_c": df["C"].std(ddof=1) if len(df) > 1 else 0.0,
        "mean_i_k": df["I_K"].mean(), "mean_i_h": df["I_H"].mean(),
        "mean_h_k": (df["H"] / df["K"]).mean(),             # mean of the ratio
        "ratio_mean_h_mean_k": df["H"].mean() / df["K"].mean(),  # ratio of the means
        "mean_k_y": (df["K"] / df["Y"]).mean(),
        "mean_i_k_y": (df["I_K"] / df["Y"]).mean(),
        "mean_i_h_y": (df["I_H"] / df["Y"]).mean(),
        "mean_total_investment_y": (total_inv / df["Y"]).mean(),
        "mean_damage_k": df["D_K"].mean(), "mean_damage_h": df["D_H"].mean(),
        "mean_loss_k": df["loss_k"].mean(), "mean_loss_h": df["loss_h"].mean(),
        "share_periods_ih_zero": float((df["I_H"] == 0.0).mean()),
    }


def stationary_statistics(results: pd.DataFrame, burn_in: int = 0) -> dict[str, float]:
    """Moments of a long simulation after discarding `burn_in` periods.

    One simulation does not establish that a stationary distribution has been
    reached; compare block means (:func:`block_means`), several seeds,
    different initial conditions and a finer solver grid.
    """
    df = _after_burn_in(results, burn_in)
    stats = _moments(df)
    stats["burn_in"] = int(burn_in)
    stats["share_periods_out_of_domain"] = float(df["out_of_domain"].mean()) if "out_of_domain" in df else 0.0
    return stats


def conditional_statistics(results: pd.DataFrame, burn_in: int = 0) -> pd.DataFrame:
    """Moments conditional on the current disaster state (rows indexed by s)."""
    df = _after_burn_in(results, burn_in)
    rows = {int(s): _moments(g) for s, g in df.groupby("s")}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("s")


def block_means(results: pd.DataFrame, burn_in: int = 0, n_blocks: int = 5,
                columns=("K", "H", "Y", "C", "I_H")) -> pd.DataFrame:
    """Means over consecutive blocks after burn-in; stable rows suggest stationarity."""
    df = _after_burn_in(results, burn_in)
    if n_blocks < 2 or n_blocks > len(df):
        raise ValueError("need 2 <= n_blocks <= number of periods after burn-in")
    blocks = np.array_split(np.arange(len(df)), n_blocks)
    out = pd.DataFrame([df.iloc[b][list(columns)].mean() for b in blocks])
    out.index.name = "block"
    return out
