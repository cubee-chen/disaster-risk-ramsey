"""`DisasterRamseyModel`: economic equations and the public API (facade).

Timing within period t (spec. 2.4): K_t, H_t given -> s_t drawn and observed
-> damage D_K(K_t, H_t, s_t), D_H(s_t) -> production with surviving K ->
planner chooses C_t, I_K,t, I_H,t -> surviving capital depreciates ->
K_{t+1} = (1-delta_k)(1-D_K) K_t + I_K,t,  H_{t+1} = (1-delta_h)(1-D_H) H_t + I_H,t.
Current prevention investment cannot reduce current damage.

All economic equations accept scalars or NumPy arrays (broadcasting) and
return floats for scalar input.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import simulation as _sim
from . import steady_state as _ss
from . import welfare as _welfare
from .parameters import ModelParams
from .solution import ModelSolution
from .solver import SolverConfig, VFISolver


def _out(x: np.ndarray):
    """Return a Python float for 0-d results, else the array."""
    return float(x) if np.ndim(x) == 0 else x


class DisasterRamseyModel:
    """Stochastic dual-capital Ramsey model with disaster risk.

    Parameters
    ----------
    params : ModelParams
        Immutable economic parameters. A model object never changes its
        parameters; build a new model for every scenario.
    """

    def __init__(self, params: ModelParams) -> None:
        if not isinstance(params, ModelParams):
            raise TypeError("params must be a ModelParams instance")
        self.params = params

    def __repr__(self) -> str:
        return f"DisasterRamseyModel({self.params!r})"

    # ================================================================== #
    # input checks
    # ================================================================== #
    @staticmethod
    def _state(s) -> np.ndarray:
        return _sim.validate_shocks(s) if np.size(s) else np.asarray(s, dtype=int)

    @staticmethod
    def _capital(k, h) -> tuple[np.ndarray, np.ndarray]:
        k = np.asarray(k, dtype=float)
        h = np.asarray(h, dtype=float)
        if np.any(~(k > 0.0)):
            raise ValueError("productive capital K must be strictly positive")
        if np.any(~(h >= 0.0)):
            raise ValueError("prevention capital H must be non-negative")
        return k, h

    # ================================================================== #
    # preferences
    # ================================================================== #
    def utility(self, c):
        """CRRA utility; log for sigma = 1; -inf for C <= 0 (infeasible)."""
        c = np.asarray(c, dtype=float)
        sigma = self.params.sigma
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_c = np.log(c)
            if self.params.is_log_utility:
                u = log_c
            else:  # expm1 keeps (C^(1-sigma) - 1)/(1-sigma) accurate when sigma is near 1
                u = np.expm1((1.0 - sigma) * log_c) / (1.0 - sigma)
            u = np.where(c > 0.0, u, -np.inf)
        return _out(u)

    def marginal_utility(self, c):
        """u'(C) = C^(-sigma); +inf for C <= 0."""
        c = np.asarray(c, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = np.where(c > 0.0, np.power(np.where(c > 0.0, c, 1.0), -self.params.sigma), np.inf)
        return _out(mu)

    # ================================================================== #
    # disaster damage
    # ================================================================== #
    def damage_k(self, k, h, s):
        """D_K(K, H, s) = d_s exp(-eta H / K)."""
        k, h = self._capital(k, h)
        s = self._state(s)
        return _out(self.params.damage_rates[s] * np.exp(-self.params.eta * h / k))

    def damage_h(self, s):
        """D_H(s) = rho d_s (depends on the unprotected rate, not on D_K)."""
        s = self._state(s)
        return _out(self.params.rho * self.params.damage_rates[s])

    def damage_k_derivatives(self, k, h, s) -> tuple[Any, Any]:
        """(dD_K/dK, dD_K/dH) = (D_K eta H / K^2, -D_K eta / K)."""
        k, h = self._capital(k, h)
        D = np.asarray(self.damage_k(k, h, s))
        eta = self.params.eta
        return _out(D * eta * h / k ** 2), _out(-D * eta / k)

    # ================================================================== #
    # capital and production
    # ================================================================== #
    def surviving_capital(self, k, h, s):
        """K_surv = (1 - D_K) K."""
        k, h = self._capital(k, h)
        return _out((1.0 - np.asarray(self.damage_k(k, h, s))) * k)

    def surviving_prevention(self, h, s):
        """H_surv = (1 - D_H) H."""
        h = np.asarray(h, dtype=float)
        if np.any(~(h >= 0.0)):
            raise ValueError("prevention capital H must be non-negative")
        return _out((1.0 - np.asarray(self.damage_h(s))) * h)

    def surviving_capital_derivatives(self, k, h, s) -> tuple[Any, Any]:
        """(Q_K, Q_H) with Q = K_surv: Q_K = 1 - D_K (1 + eta H/K), Q_H = eta D_K."""
        k, h = self._capital(k, h)
        D = np.asarray(self.damage_k(k, h, s))
        eta = self.params.eta
        return _out(1.0 - D * (1.0 + eta * h / k)), _out(eta * D)

    def production(self, k, h, s):
        """Y = A K_surv^alpha L^(1-alpha). H affects Y only through K_surv."""
        P = self.params
        Q = np.asarray(self.surviving_capital(k, h, s))
        return _out(P.A * Q ** P.alpha * P.L ** (1.0 - P.alpha))

    def production_derivatives(self, k, h, s) -> tuple[Any, Any]:
        """(Y_K, Y_H) = Y_Q * (Q_K, Q_H), Y_Q = alpha A Q^(alpha-1) L^(1-alpha)."""
        P = self.params
        Q = np.asarray(self.surviving_capital(k, h, s))
        Q_K, Q_H = (np.asarray(x) for x in self.surviving_capital_derivatives(k, h, s))
        Y_Q = P.alpha * P.A * Q ** (P.alpha - 1.0) * P.L ** (1.0 - P.alpha)
        return _out(Y_Q * Q_K), _out(Y_Q * Q_H)

    def resources(self, k, h, s):
        """Cash-on-hand R = Y + (1-delta_k) K_surv + (1-delta_h) H_surv, so C + K' + H' = R."""
        P = self.params
        Y = np.asarray(self.production(k, h, s))
        return _out(Y + (1.0 - P.delta_k) * np.asarray(self.surviving_capital(k, h, s))
                    + (1.0 - P.delta_h) * np.asarray(self.surviving_prevention(h, s)))

    def capital_transition(self, k, h, s, i_k, i_h) -> tuple[Any, Any]:
        """(K', H') = ((1-delta_k) K_surv + I_K, (1-delta_h) H_surv + I_H)."""
        P = self.params
        i_k, i_h = np.asarray(i_k, dtype=float), np.asarray(i_h, dtype=float)
        if np.any(i_k < 0.0) or np.any(i_h < 0.0):
            raise ValueError("investment must be non-negative (no disinvestment)")
        k_next = (1.0 - P.delta_k) * np.asarray(self.surviving_capital(k, h, s)) + i_k
        h_next = (1.0 - P.delta_h) * np.asarray(self.surviving_prevention(h, s)) + i_h
        return _out(k_next), _out(h_next)

    def consumption(self, k, h, s, i_k, i_h):
        """C = Y - I_K - I_H (disaster losses are NOT deducted again)."""
        return _out(np.asarray(self.production(k, h, s)) - np.asarray(i_k, float) - np.asarray(i_h, float))

    # ================================================================== #
    # benchmarks
    # ================================================================== #
    def steady_state(self) -> dict[str, float]:
        """Analytical no-disaster benchmark (p = 0, H = 0); used for validation."""
        return _ss.no_disaster_steady_state(self.params)

    def mean_damage_steady_state(self) -> dict[str, float]:
        """Deterministic steady state with d(s) at its mean (member A's calibration targets)."""
        return _ss.mean_damage_steady_state(self.params)

    # ================================================================== #
    # numerical solution
    # ================================================================== #
    def solve(self, config: SolverConfig | None = None, allow_prevention: bool = True,
              fixed_prevention_share: float | None = None,
              initial_value: ModelSolution | np.ndarray | None = None) -> ModelSolution:
        """Solve the Bellman equation by value function iteration.

        Parameters
        ----------
        config : numerical settings (default ``SolverConfig()``).
        allow_prevention : False imposes I_H = 0 (existing H still depreciates).
        fixed_prevention_share : tau; imposes I_H = tau * Y and optimises C, I_K.
        initial_value : warm start (a previous solution or an array (n_k, n_h, 3)).
        """
        solver = VFISolver(self, config, allow_prevention=allow_prevention,
                           fixed_prevention_share=fixed_prevention_share)
        return solver.solve(initial_value=initial_value)

    def get_policy(self, solution: ModelSolution, k, h, s, method: str = "interpolate",
                   allow_out_of_domain: bool = False) -> dict[str, Any]:
        """Policy at arbitrary continuous states: Y, C, I_K, I_H, K_next, H_next, shares.

        ``method="interpolate"`` interpolates investment shares (always
        feasible); ``method="reoptimize"`` re-solves the one-period problem
        with the solution's value function (exact corners off the grid).
        """
        sim = _sim.Simulator(self, solution, policy_method=method, allow_out_of_domain=allow_out_of_domain)
        return {name: _out(v) for name, v in sim.policy(k, h, s).items()}

    # ================================================================== #
    # simulation
    # ================================================================== #
    def generate_shocks(self, T: int, seed=None, n_paths: int | None = None, uniforms=None) -> np.ndarray:
        """i.i.d. disaster states, shape (T,) or (n_paths, T).

        Pass `uniforms` (U(0,1) draws) to map common random numbers into this
        model's probabilities, e.g. to compare economies with different p.
        """
        return _sim.generate_shocks(self.params.probabilities, T, seed=seed, n_paths=n_paths,
                                    uniforms=uniforms)

    def _initial_stocks(self, solution: ModelSolution, initial_k, initial_h):
        if initial_k is None:
            initial_k = solution.diagnostics.get("reference_steady_state", {}).get("K")
            if initial_k is None:
                initial_k = self.mean_damage_steady_state()["K"]
        return float(initial_k), float(initial_h)

    def simulate(self, solution: ModelSolution, T: int | None = None, initial_k: float | None = None,
                 initial_h: float = 0.0, shocks=None, seed=None, policy_method: str = "interpolate",
                 allow_out_of_domain: bool = False) -> pd.DataFrame:
        """Simulate one path; returns a DataFrame (see ``simulation.SIM_COLUMNS``).

        `initial_k` defaults to the mean-damage steady state K*. If `shocks`
        is given its length is the horizon (T, if also given, must match);
        otherwise T shocks are drawn with `seed`. The planner follows the
        policy solved under the stochastic environment even on a forced path.
        """
        if shocks is not None:
            shocks = _sim.validate_shocks(shocks)
            if shocks.ndim != 1:
                raise ValueError("simulate() takes a 1-D shock path; use simulate_paths() for many")
            if T is not None and int(T) != shocks.size:
                raise ValueError(f"T = {T} does not match len(shocks) = {shocks.size}")
        else:
            if T is None:
                raise ValueError("give T or a shock sequence")
            shocks = self.generate_shocks(T, seed=seed)
        k0, h0 = self._initial_stocks(solution, initial_k, initial_h)
        sim = _sim.Simulator(self, solution, policy_method=policy_method,
                             allow_out_of_domain=allow_out_of_domain)
        return sim.simulate(shocks, k0, h0)

    def simulate_paths(self, solution: ModelSolution, n_paths: int, T: int, initial_k: float | None = None,
                       initial_h: float = 0.0, shocks=None, seed=None,
                       policy_method: str = "interpolate") -> dict[str, np.ndarray]:
        """Simulate many paths at once; returns a dict of (n_paths, T) arrays."""
        if shocks is None:
            shocks = self.generate_shocks(T, seed=seed, n_paths=n_paths)
        k0, h0 = self._initial_stocks(solution, initial_k, initial_h)
        return _sim.Simulator(self, solution, policy_method=policy_method).run(np.atleast_2d(shocks), k0, h0)

    # ================================================================== #
    # statistics
    # ================================================================== #
    def stationary_statistics(self, results: pd.DataFrame, burn_in: int = 0) -> dict[str, float]:
        """Long-run moments after `burn_in` periods (see ``simulation.stationary_statistics``)."""
        return _sim.stationary_statistics(results, burn_in)

    def conditional_statistics(self, results: pd.DataFrame, burn_in: int = 0) -> pd.DataFrame:
        """Moments conditional on the disaster state s."""
        return _sim.conditional_statistics(results, burn_in)

    def block_means(self, results: pd.DataFrame, burn_in: int = 0, n_blocks: int = 5, columns=None) -> pd.DataFrame:
        """Block means after burn-in, to judge whether moments are stable."""
        kwargs = {} if columns is None else {"columns": columns}
        return _sim.block_means(results, burn_in, n_blocks, **kwargs)

    # ================================================================== #
    # welfare
    # ================================================================== #
    def welfare(self, solution: ModelSolution, initial_k, initial_h, initial_s=None):
        """V(K0, H0, s0) if `initial_s` is given, else pre-shock W(K0, H0)."""
        solution.check_params(self.params)
        if initial_s is None:
            return _welfare.pre_shock_value(solution, initial_k, initial_h)
        return _welfare.conditional_value(solution, initial_k, initial_h, initial_s)

    def discounted_utility(self, results: pd.DataFrame, solution: ModelSolution | None = None,
                           terminal_value: bool = True) -> float:
        """Realised discounted utility of a path (+ beta^T W(K_T, H_T) if `solution`)."""
        if solution is not None:
            solution.check_params(self.params)
        return _welfare.discounted_utility(results, self.params.beta, solution, terminal_value)

    def expected_lifetime_utility(self, solution: ModelSolution, initial_k: float, initial_h: float,
                                  T: int = 500, n_paths: int = 200, seed=None,
                                  initial_state: int | None = None) -> dict[str, float]:
        """Monte Carlo expected lifetime utility (with terminal value)."""
        return _welfare.expected_lifetime_utility(self, solution, initial_k, initial_h, T=T,
                                                  n_paths=n_paths, seed=seed, initial_state=initial_state)

    def consumption_equivalent(self, W_A, W_B, horizon: int | None = None):
        """CEV of B relative to reference A, using this model's beta and sigma."""
        return _welfare.consumption_equivalent(W_A, W_B, self.params.beta, self.params.sigma, horizon)

    def compare_welfare(self, reference: ModelSolution, alternative: ModelSolution,
                        initial_k: float, initial_h: float, initial_s: int | None = None) -> dict[str, float]:
        """Welfare of two policy regimes of THIS model from the same initial state, and the CEV."""
        W_A = self.welfare(reference, initial_k, initial_h, initial_s)
        W_B = self.welfare(alternative, initial_k, initial_h, initial_s)
        return {"W_reference": W_A, "W_alternative": W_B,
                "cev": self.consumption_equivalent(W_A, W_B),
                "reference_regime": reference.regime, "alternative_regime": alternative.regime}

    # ================================================================== #
    # Euler-equation diagnostics
    # ================================================================== #
    def euler_residuals(self, solution: ModelSolution, k, h, s, method: str = "interpolate") -> dict[str, Any]:
        """Unit-free Euler residuals at (k, h, s):

            res_K = beta E[u'(C') (Y_K' + (1-delta_k) Q_K')] / u'(C) - 1
            res_H = beta E[u'(C') (Y_H' + (1-delta_k) Q_H' + (1-delta_h)(1-D_H'))] / u'(C) - 1

        Both should be ~0 when today's and tomorrow's investments are interior.
        With I_H = 0 today, KKT requires res_H <= 0 (likewise res_K for I_K = 0).
        """
        P = self.params
        now = self.get_policy(solution, k, h, s, method=method)
        kp, hp = np.asarray(now["K_next"]), np.asarray(now["H_next"])
        mu_now = np.asarray(self.marginal_utility(now["C"]))
        rhs_k = np.zeros_like(mu_now)
        rhs_h = np.zeros_like(mu_now)
        for j, pj in enumerate(P.probabilities):
            if pj == 0.0:
                continue
            nxt = self.get_policy(solution, kp, hp, np.full(kp.shape, j), method=method)
            mu = np.asarray(self.marginal_utility(nxt["C"]))
            Y_K, Y_H = (np.asarray(x) for x in self.production_derivatives(kp, hp, j))
            Q_K, Q_H = (np.asarray(x) for x in self.surviving_capital_derivatives(kp, hp, j))
            D_H = self.damage_h(j)
            rhs_k += pj * mu * (Y_K + (1.0 - P.delta_k) * Q_K)
            rhs_h += pj * mu * (Y_H + (1.0 - P.delta_k) * Q_H + (1.0 - P.delta_h) * (1.0 - D_H))
        return {"residual_k": _out(P.beta * rhs_k / mu_now - 1.0),
                "residual_h": _out(P.beta * rhs_h / mu_now - 1.0),
                "I_K": now["I_K"], "I_H": now["I_H"]}
