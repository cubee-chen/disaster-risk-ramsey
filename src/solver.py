"""Value function iteration for the stochastic dual-capital Ramsey model.

Numerical strategy
------------------
State   : (K, H, s) on a tensor grid  k_grid x h_grid x {0, 1, 2}.
Controls: next-period stocks (K', H'), chosen on a *continuous* interval:

    K' in [K_lo, K_hi],  K_lo = max(retained_k, k_min),  K_hi = min(R - H' - c_floor, k_max)
    H' in [H_lo, H_hi],  H_lo = retained_h,               H_hi = min(R - K_lo - c_floor, h_max)

where R = Y + retained_k + retained_h is cash-on-hand, so C = R - K' - H'.
The lower bounds are exactly the zero-investment choices I_K = 0 and I_H = 0,
so corner solutions are represented exactly (not approximated by a grid).

Bellman operator: because shocks are i.i.d. the expected continuation value
EV(K', H') = sum_j p_j V(K', H', j) is computed once per iteration and
interpolated bilinearly. For every state the solver

    1. scans H' at `n_bracket_h` evenly spaced points (including the exact
       corner H' = H_lo) and at every H-grid node inside [H_lo, H_hi]
       (bilinear interpolation makes the outer problem kinked, and possibly
       locally non-concave, at the nodes),
    2. for each H' maximises over K' by golden-section search (endpoints,
       including the corner K' = K_lo, are evaluated exactly),
    3. refines H' by golden-section search between the neighbours of the best
       scan point.

All states are processed simultaneously (vectorised NumPy), so the cost of an
iteration is about (n_bracket_h + n_h + golden_iterations_h) x
golden_iterations_k array operations of length n_k * n_h * 3.

Acceleration: after each maximisation, `howard_steps` policy-evaluation steps
(modified policy iteration). Convergence is declared when the sup-norm change
of a *maximisation* step, ||T V - V||, is below `tolerance`. The final policy
is recovered from the final value function and the Bellman residual
||T V_final - V_final|| is reported. If the error stops improving for
`stall_iterations` maximisation steps (a sign that the approximate
maximisation is cycling) the solver stops and returns `converged=False`.

Grid boundaries: choices are restricted to the grid rectangle (no clipping of
next-period capital, no extrapolation). States where the grid, rather than the
economics, bounds the optimal choice are counted in `solution.diagnostics`.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from .interpolation import bilinear_eval, bilinear_weights, in_domain, locate
from .solution import ModelSolution
from .steady_state import mean_damage_steady_state

if TYPE_CHECKING:  # pragma: no cover
    from .model import DisasterRamseyModel

_INVPHI = (np.sqrt(5.0) - 1.0) / 2.0  # 0.618...


# ============================================================================
# configuration
# ============================================================================

@dataclass(frozen=True)
class SolverConfig:
    """Numerical settings (kept separate from the economic parameters).

    Grid bounds left as ``None`` are built from the mean-damage deterministic
    steady state (K*, H*), following member A's ``grid_hints``:
    K in [0.75 K*, 1.25 K*], H in [0, max(3 H*, 0.005 K*)].
    For a fixed prevention share tau, h_max is raised so that
    H' = (1-delta_h) H + tau Y stays on the grid.
    """

    n_k: int = 50
    n_h: int = 30
    k_min: float | None = None
    k_max: float | None = None
    h_min: float = 0.0
    h_max: float | None = None
    k_bounds_factor: tuple[float, float] = (0.75, 1.25)
    h_max_factor: float = 3.0
    h_max_min_ratio: float = 0.005
    h_grid_curvature: float = 1.0      # 1 = uniform; >1 puts more H nodes near 0
    max_h_expansions: int = 3          # automatic doublings of an auto-built h_max that binds

    tolerance: float = 1e-6
    max_iterations: int = 2000
    stall_iterations: int = 60         # stop (unconverged) if the error has not improved for this long
    howard_steps: int = 50             # 0 = plain value function iteration

    n_bracket_h: int = 5               # evenly spaced H' scan points (H-grid nodes are added)
    golden_iterations_h: int = 30
    golden_iterations_k: int = 40
    consumption_floor: float = 1e-10

    verbose: bool = False
    print_every: int = 10

    def __post_init__(self) -> None:
        object.__setattr__(self, "k_bounds_factor", tuple(float(x) for x in self.k_bounds_factor))
        if self.n_k < 3 or self.n_h < 3:
            raise ValueError("n_k and n_h must be at least 3")
        if self.h_min != 0.0:
            raise ValueError("h_min must be 0: the H grid has to include H = 0")
        lo, hi = self.k_bounds_factor
        if not (0.0 < lo < 1.0 < hi):
            raise ValueError("k_bounds_factor must satisfy 0 < lo < 1 < hi")
        if self.k_min is not None and self.k_min <= 0.0:
            raise ValueError("k_min must be positive (the K grid excludes zero)")
        if self.k_min is not None and self.k_max is not None and self.k_max <= self.k_min:
            raise ValueError("k_max must exceed k_min")
        if self.h_max is not None and self.h_max <= 0.0:
            raise ValueError("h_max must be positive")
        if self.h_max_factor <= 0 or self.h_max_min_ratio <= 0 or self.h_grid_curvature <= 0:
            raise ValueError("h_max_factor, h_max_min_ratio and h_grid_curvature must be positive")
        if self.stall_iterations < 1:
            raise ValueError("stall_iterations must be >= 1")
        if self.tolerance <= 0 or self.max_iterations < 1 or self.howard_steps < 0:
            raise ValueError("invalid tolerance / max_iterations / howard_steps")
        if self.max_h_expansions < 0:
            raise ValueError("max_h_expansions must be >= 0")
        if self.n_bracket_h < 3 or self.golden_iterations_h < 1 or self.golden_iterations_k < 1:
            raise ValueError("n_bracket_h >= 3 and golden iterations >= 1 are required")
        if self.consumption_floor <= 0:
            raise ValueError("consumption_floor must be positive")

    @classmethod
    def quick(cls, **overrides) -> "SolverConfig":
        """Small grid for unit tests and fast exploration."""
        base = dict(n_k=15, n_h=8, tolerance=1e-5, n_bracket_h=5,
                    golden_iterations_h=20, golden_iterations_k=25, howard_steps=40)
        base.update(overrides)
        return cls(**base)

    @classmethod
    def research(cls, **overrides) -> "SolverConfig":
        """Finer grid for results reported in the paper."""
        base = dict(n_k=60, n_h=50, tolerance=1e-7, golden_iterations_h=35,
                    golden_iterations_k=45, howard_steps=80)
        base.update(overrides)
        return cls(**base)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["k_bounds_factor"] = list(self.k_bounds_factor)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "SolverConfig":
        return cls(**data)


# ============================================================================
# vectorised golden-section search
# ============================================================================

def _golden_max(f: Callable, lo: np.ndarray, hi: np.ndarray, n_iter: int):
    """Maximise f elementwise on [lo, hi]; f(x) returns (value, aux).

    The endpoints are evaluated exactly and compared with the interior
    optimum, so corner solutions are found exactly.
    """
    a, b = lo.copy(), hi.copy()
    c = b - _INVPHI * (b - a)
    d = a + _INVPHI * (b - a)
    fc, auxc = f(c)
    fd, auxd = f(d)
    for _ in range(n_iter):
        left = fc >= fd                      # maximum lies in [a, d]
        a_new = np.where(left, a, c)
        b_new = np.where(left, d, b)
        x = np.where(left, b_new - _INVPHI * (b_new - a_new), a_new + _INVPHI * (b_new - a_new))
        x = np.clip(x, lo, hi)
        fx, auxx = f(x)
        c, d, fc, fd, auxc, auxd = (
            np.where(left, x, d), np.where(left, c, x),
            np.where(left, fx, fd), np.where(left, fc, fx),
            None if auxx is None else np.where(left, auxx, auxd),
            None if auxx is None else np.where(left, auxc, auxx),
        )
        a, b = a_new, b_new

    best_x = np.where(fc >= fd, c, d)
    best_f = np.maximum(fc, fd)
    best_aux = None if auxc is None else np.where(fc >= fd, auxc, auxd)
    for edge in (lo, hi):                    # exact corner candidates
        fe, auxe = f(edge)
        better = fe > best_f
        best_x = np.where(better, edge, best_x)
        best_f = np.where(better, fe, best_f)
        if best_aux is not None:
            best_aux = np.where(better, auxe, best_aux)
    return best_x, best_f, best_aux


# ============================================================================
# solver
# ============================================================================

REGIMES = ("optimal", "no_prevention", "fixed_share")


class VFISolver:
    """Value function iteration on a (K, H, s) grid with continuous controls.

    Parameters
    ----------
    model : DisasterRamseyModel
    config : SolverConfig
    allow_prevention : if False, I_H = 0 is imposed exactly.
    fixed_prevention_share : tau in [0, 1); imposes I_H = tau * Y exactly.
    k_grid, h_grid : optional explicit grids (used to rebuild a solver from a
        stored solution); otherwise built from `config`.
    """

    def __init__(self, model: "DisasterRamseyModel", config: SolverConfig | None = None,
                 allow_prevention: bool = True, fixed_prevention_share: float | None = None,
                 k_grid: np.ndarray | None = None, h_grid: np.ndarray | None = None) -> None:
        self.model = model
        self.params = model.params
        self.config = config or SolverConfig()
        self.allow_prevention = bool(allow_prevention)
        self.tau = self._validate_restrictions(allow_prevention, fixed_prevention_share)
        if self.tau is not None:
            self.regime = "fixed_share"
        else:
            self.regime = "optimal" if self.allow_prevention else "no_prevention"

        self.reference = mean_damage_steady_state(self.params)
        self._h_scale = 1.0
        self._auto_h = (k_grid is None or h_grid is None) and self.config.h_max is None
        if k_grid is None or h_grid is None:
            k_grid, h_grid = self._build_grids()
        self._set_grids(k_grid, h_grid)

    def _set_grids(self, k_grid, h_grid) -> None:
        self.k_grid = np.asarray(k_grid, dtype=float)
        self.h_grid = np.asarray(h_grid, dtype=float)
        if self.k_grid[0] <= 0.0:
            raise ValueError("the K grid must exclude zero")
        if self.h_grid[0] != 0.0:
            raise ValueError("the H grid must include zero as its first node")
        if np.any(np.diff(self.k_grid) <= 0) or np.any(np.diff(self.h_grid) <= 0):
            raise ValueError("grids must be strictly increasing")
        self.n_k, self.n_h = self.k_grid.size, self.h_grid.size

    # ------------------------------------------------------------------ #
    # set-up
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_restrictions(allow_prevention: bool, share: float | None) -> float | None:
        if share is None:
            return None
        share = float(share)
        if not np.isfinite(share) or not (0.0 <= share < 1.0):
            raise ValueError("fixed_prevention_share must lie in [0, 1)")
        if not allow_prevention and share > 0.0:
            raise ValueError("allow_prevention=False is inconsistent with a positive "
                             "fixed_prevention_share")
        if not allow_prevention:  # share == 0: identical to the no-prevention regime
            return None
        return share

    def _build_grids(self) -> tuple[np.ndarray, np.ndarray]:
        cfg, P, ref = self.config, self.params, self.reference
        K_ref, H_ref = ref["K"], ref["H"]
        k_min = cfg.k_min if cfg.k_min is not None else cfg.k_bounds_factor[0] * K_ref
        k_max = cfg.k_max if cfg.k_max is not None else cfg.k_bounds_factor[1] * K_ref
        if k_max <= k_min:
            raise ValueError("k_max must exceed k_min")
        if cfg.h_max is not None:
            h_max = cfg.h_max
        else:
            h_max = max(cfg.h_max_factor * H_ref, cfg.h_max_min_ratio * K_ref)
            if self.tau is not None and self.tau > 0.0:
                if P.delta_h <= 0.0:
                    raise ValueError("a positive fixed prevention share with delta_h = 0 makes H "
                                     "grow without bound; supply h_max explicitly")
                y_max = P.A * k_max ** P.alpha * P.L ** (1.0 - P.alpha)
                h_max = max(h_max, 1.25 * self.tau * y_max / P.delta_h)
            h_max *= self._h_scale
        k_grid = np.linspace(k_min, k_max, cfg.n_k)
        h_grid = h_max * np.linspace(0.0, 1.0, cfg.n_h) ** cfg.h_grid_curvature
        return k_grid, h_grid

    def state_quantities(self, k, h, s) -> dict[str, np.ndarray]:
        """Output, retained capital and cash-on-hand at states (k, h, s)."""
        m = self.model
        Y = m.production(k, h, s)
        rk = (1.0 - self.params.delta_k) * m.surviving_capital(k, h, s)
        rh = (1.0 - self.params.delta_h) * m.surviving_prevention(h, s)
        return {"Y": Y, "rk": rk, "rh": rh, "R": Y + rk + rh}

    def _grid_states(self) -> dict[str, np.ndarray]:
        K, H, S = np.meshgrid(self.k_grid, self.h_grid, np.arange(3), indexing="ij")
        q = self.state_quantities(K, H, S)
        return {name: np.ravel(v) for name, v in q.items()}

    def _bounds(self, q: dict) -> dict[str, np.ndarray]:
        """Feasible control bounds (inside the grid) at each state."""
        floor = self.config.consumption_floor
        k_lo = np.maximum(q["rk"], self.k_grid[0])
        if self.regime == "optimal":
            h_fix = None
            h_lo = q["rh"]
            h_hi = np.minimum(q["R"] - k_lo - floor, self.h_grid[-1])
            ok = (k_lo <= self.k_grid[-1]) & (h_lo <= h_hi)
        else:
            h_fix = q["rh"] if self.regime == "no_prevention" else q["rh"] + self.tau * q["Y"]
            h_lo = h_hi = h_fix
            ok = (k_lo <= self.k_grid[-1]) & (h_fix <= self.h_grid[-1]) & (q["R"] - k_lo - h_fix > floor)
        return {"k_lo": k_lo, "h_lo": h_lo, "h_hi": h_hi, "h_fix": h_fix, "feasible": ok}

    def _check_feasibility(self, q: dict, bounds: dict) -> None:
        bad = ~bounds["feasible"]
        if np.any(bad):
            idx = np.unravel_index(np.flatnonzero(bad)[0], (self.n_k, self.n_h, 3))
            raise ValueError(
                f"{int(bad.sum())} grid state(s) have no feasible action inside the grid "
                f"(first: K={self.k_grid[idx[0]]:.6g}, H={self.h_grid[idx[1]]:.6g}, s={idx[2]}). "
                "Expand k_max/h_max or narrow k_min, or reduce the fixed prevention share.")

    # ------------------------------------------------------------------ #
    # Bellman maximisation
    # ------------------------------------------------------------------ #
    def _maximize(self, EV: np.ndarray, q: dict, bounds: dict):
        """Apply the Bellman operator at the states described by q.

        Returns (value, K', H') arrays of the same length as the states.
        """
        cfg, beta = self.config, self.params.beta
        kg, hg = self.k_grid, self.h_grid
        n_k = self.n_k
        R, k_lo = q["R"], bounds["k_lo"]
        n = R.shape[0]
        rows = np.arange(n) * n_k
        floor = cfg.consumption_floor
        k_top = kg[-1]
        utility = self.model.utility

        def inner(h_next: np.ndarray):
            """max over K' given H'; returns (value, K')."""
            ih, wh = locate(hg, h_next)
            ev_h = (EV[:, ih] * (1.0 - wh) + EV[:, ih + 1] * wh).T.ravel()   # (n * n_k,)
            budget = R - h_next
            k_hi = np.maximum(np.minimum(budget - floor, k_top), k_lo)

            def f(k_next):
                ik, wk = locate(kg, k_next)
                pos = rows + ik
                ev = ev_h[pos] * (1.0 - wk) + ev_h[pos + 1] * wk
                return utility(budget - k_next) + beta * ev, None

            k_best, v_best, _ = _golden_max(f, k_lo, k_hi, cfg.golden_iterations_k)
            return v_best, k_best

        if self.regime != "optimal":
            h_next = bounds["h_fix"]
            value, k_next = inner(h_next)
            return value, k_next, h_next

        h_lo, h_hi = bounds["h_lo"], bounds["h_hi"]
        # Scan points: evenly spaced points (incl. the exact corner H' = H_lo) plus every
        # H-grid node inside [H_lo, H_hi]. Bilinear interpolation creates kinks (and local
        # maxima of the outer problem) at the nodes, so the nodes must be candidates.
        grid01 = np.linspace(0.0, 1.0, cfg.n_bracket_h)
        uniform = h_lo[None, :] + (h_hi - h_lo)[None, :] * grid01[:, None]
        nodes = np.clip(hg[:, None], h_lo[None, :], h_hi[None, :])
        scan_h = np.sort(np.vstack([uniform, nodes]), axis=0)
        scan_h = np.clip(scan_h, h_lo[None, :], h_hi[None, :])
        scan_h[0] = h_lo                                       # exact corner I_H = 0
        nb = scan_h.shape[0]
        scan_v = np.empty((nb, n))
        scan_k = np.empty((nb, n))
        for i in range(nb):
            scan_v[i], scan_k[i] = inner(scan_h[i])
        best = np.argmax(scan_v, axis=0)
        cols = np.arange(n)
        lo_b = scan_h[np.maximum(best - 1, 0), cols]
        hi_b = scan_h[np.minimum(best + 1, nb - 1), cols]
        h_star, v_star, k_star = _golden_max(inner, lo_b, hi_b, cfg.golden_iterations_h)

        scan_best_v = scan_v[best, cols]
        use_scan = scan_best_v >= v_star
        value = np.where(use_scan, scan_best_v, v_star)
        h_next = np.where(use_scan, scan_h[best, cols], h_star)
        k_next = np.where(use_scan, scan_k[best, cols], k_star)
        return value, k_next, h_next

    # ------------------------------------------------------------------ #
    # value function iteration
    # ------------------------------------------------------------------ #
    def _initial_value(self, q: dict, initial_value) -> np.ndarray:
        shape = (self.n_k, self.n_h, 3)
        if initial_value is None:
            c_share = float(np.clip(self.reference["C_Y"], 0.05, 0.95))
            if self.tau is not None:
                c_share = max(c_share - self.tau, 0.05 * (1.0 - self.tau))
            c0 = c_share * q["Y"]
            return (self.model.utility(c0) / (1.0 - self.params.beta)).reshape(shape)
        if isinstance(initial_value, ModelSolution):
            old = initial_value
            if old.value_function.shape == shape and np.array_equal(old.k_grid, self.k_grid) \
                    and np.array_equal(old.h_grid, self.h_grid):
                return old.value_function.copy()
            K, H = np.meshgrid(self.k_grid, self.h_grid, indexing="ij")
            if not np.all(in_domain(old.k_grid, old.h_grid, K, H)):
                raise ValueError("warm start: the new grid extends outside the old solution's grid")
            ik, wk, ih, wh = bilinear_weights(old.k_grid, old.h_grid, K, H)
            return np.stack([bilinear_eval(old.value_function[:, :, s], ik, wk, ih, wh)
                             for s in range(3)], axis=-1)
        V0 = np.asarray(initial_value, dtype=float)
        if V0.shape != shape or not np.all(np.isfinite(V0)):
            raise ValueError(f"initial_value must be a finite array of shape {shape}")
        return V0.copy()

    def solve(self, initial_value=None) -> ModelSolution:
        """Run VFI and return a :class:`ModelSolution` (check `.converged`).

        If h_max was built automatically and the optimal H' is held down by
        the top of the H grid, h_max is doubled and the model re-solved, up to
        ``config.max_h_expansions`` times. Remaining grid-bound binding is
        reported with a RuntimeWarning.
        """
        expansions = 0
        while True:
            solution = self._solve_once(initial_value)
            binding = solution.diagnostics["h_upper_grid_binding"]
            if binding == 0 or not self._auto_h or expansions >= self.config.max_h_expansions:
                break
            expansions += 1
            self._h_scale *= 2.0
            self._set_grids(*self._build_grids())
            initial_value = None  # the old grid cannot warm-start a larger domain
        solution.diagnostics["h_max_expansions"] = expansions
        d = solution.diagnostics
        if d["h_upper_grid_binding"] > 0 or d["k_upper_grid_binding"] > 0:
            warnings.warn(
                f"grid bounds bind at {d['h_upper_grid_binding']} states (H upper) and "
                f"{d['k_upper_grid_binding']} states (K upper); consider a larger h_max/k_max",
                RuntimeWarning, stacklevel=3)
        return solution

    def _solve_once(self, initial_value=None) -> ModelSolution:
        t0 = time.perf_counter()
        cfg, P = self.config, self.params
        probs = P.probabilities
        shape = (self.n_k, self.n_h, 3)

        q = self._grid_states()
        bounds = self._bounds(q)
        self._check_feasibility(q, bounds)
        V = self._initial_value(q, initial_value).ravel()

        history: list[float] = []
        converged = False
        stalled = False
        iteration = 0
        for iteration in range(1, cfg.max_iterations + 1):
            EV = V.reshape(shape) @ probs
            TV, k_next, h_next = self._maximize(EV, q, bounds)
            if not np.all(np.isfinite(TV)):
                raise FloatingPointError("non-finite value encountered during VFI")
            err = float(np.max(np.abs(TV - V)))
            history.append(err)
            if cfg.verbose and (iteration == 1 or iteration % cfg.print_every == 0):
                print(f"  VFI iteration {iteration:4d}   ||TV - V|| = {err:.3e}")
            V = TV
            if err < cfg.tolerance:
                converged = True
                break
            best_so_far = min(history)
            if len(history) > cfg.stall_iterations and min(history[-cfg.stall_iterations:]) > best_so_far:
                stalled = True  # no progress: approximate maximisation is cycling
                break
            if cfg.howard_steps > 0:  # modified policy iteration
                ik, wk, ih, wh = bilinear_weights(self.k_grid, self.h_grid, k_next, h_next)
                u_pol = self.model.utility(q["R"] - k_next - h_next)
                for _ in range(cfg.howard_steps):
                    EV = V.reshape(shape) @ probs
                    V = u_pol + P.beta * bilinear_eval(EV, ik, wk, ih, wh)

        # final policy from the final value function, and its Bellman residual
        EV = V.reshape(shape) @ probs
        TV, k_next, h_next = self._maximize(EV, q, bounds)
        residual = float(np.max(np.abs(TV - V)))
        if not converged:
            reason = (f"stalled (no improvement for {cfg.stall_iterations} iterations; try a finer "
                      "grid or more n_bracket_h)" if stalled else f"reached {cfg.max_iterations} iterations")
            warnings.warn(f"VFI did not converge: {reason}; last ||TV - V|| = {history[-1]:.3e}",
                          RuntimeWarning, stacklevel=3)

        policy = self._policy_arrays(q, k_next, h_next)
        diagnostics = self._diagnostics(q, bounds, k_next, h_next, policy)
        diagnostics.update({"error_history": history, "stalled": stalled, "solve_seconds": time.perf_counter() - t0,
                            "howard_steps": cfg.howard_steps,
                            "error_bound_value_function": residual / (1.0 - P.beta)})
        reshape = lambda a: np.asarray(a).reshape(shape)  # noqa: E731
        return ModelSolution(
            params=P, config=cfg, k_grid=self.k_grid.copy(), h_grid=self.h_grid.copy(),
            value_function=V.reshape(shape),
            policy_k=reshape(k_next), policy_h=reshape(h_next), policy_c=reshape(policy["C"]),
            policy_ik=reshape(policy["I_K"]), policy_ih=reshape(policy["I_H"]),
            share_ik=reshape(policy["share_ik"]), share_ih=reshape(policy["share_ih"]),
            output=reshape(q["Y"]),
            iterations=iteration, converged=converged, residual=residual,
            allow_prevention=self.allow_prevention, fixed_prevention_share=self.tau,
            regime=self.regime, diagnostics=diagnostics,
        )

    # ------------------------------------------------------------------ #
    # policies and diagnostics
    # ------------------------------------------------------------------ #
    def _policy_arrays(self, q: dict, k_next: np.ndarray, h_next: np.ndarray) -> dict:
        Y = q["Y"]
        I_K = np.maximum(k_next - q["rk"], 0.0)      # >= 0 by construction; removes round-off
        if self.regime == "no_prevention":
            I_H = np.zeros_like(Y)
            share_ih = np.zeros_like(Y)
        elif self.regime == "fixed_share":
            I_H = self.tau * Y
            share_ih = np.full_like(Y, self.tau)
        else:
            I_H = np.maximum(h_next - q["rh"], 0.0)
            share_ih = I_H / Y
        C = Y - I_K - I_H
        return {"I_K": I_K, "I_H": I_H, "C": C, "share_ik": I_K / Y, "share_ih": share_ih}

    def _diagnostics(self, q, bounds, k_next, h_next, policy) -> dict:
        kg, hg = self.k_grid, self.h_grid
        floor = self.config.consumption_floor
        eps_k = 1e-9 * (kg[-1] - kg[0])
        eps_h = 1e-9 * hg[-1]
        econ_k_hi = q["R"] - h_next - floor
        k_upper = (k_next >= kg[-1] - eps_k) & (econ_k_hi > kg[-1] + eps_k)
        k_lower = (q["rk"] < kg[0]) & (k_next <= kg[0] + eps_k)
        if self.regime == "optimal":
            econ_h_hi = q["R"] - bounds["k_lo"] - floor
            h_upper = (h_next >= hg[-1] - eps_h) & (econ_h_hi > hg[-1] + eps_h)
        else:
            h_upper = np.zeros_like(k_upper)
        n = k_next.size
        return {
            "n_states": n,
            "k_upper_grid_binding": int(k_upper.sum()),
            "k_lower_grid_binding": int(k_lower.sum()),
            "h_upper_grid_binding": int(h_upper.sum()),
            "share_states_ik_zero": float(np.mean(policy["I_K"] == 0.0)),
            "share_states_ih_zero": float(np.mean(policy["I_H"] == 0.0)),
            "min_consumption": float(policy["C"].min()),
            "reference_steady_state": dict(self.reference),
        }

    # ------------------------------------------------------------------ #
    # re-optimisation at arbitrary states (off-grid policy evaluation)
    # ------------------------------------------------------------------ #
    @classmethod
    def from_solution(cls, model: "DisasterRamseyModel", solution: ModelSolution) -> "VFISolver":
        return cls(model, solution.config, allow_prevention=solution.allow_prevention,
                   fixed_prevention_share=solution.fixed_prevention_share,
                   k_grid=solution.k_grid, h_grid=solution.h_grid)

    def optimize_at(self, value_function: np.ndarray, k, h, s) -> dict[str, np.ndarray]:
        """Solve the one-period Bellman problem at arbitrary (k, h, s) given V.

        Exact treatment of corners at off-grid states; used for
        ``policy_method="reoptimize"``.
        """
        k, h, s = np.broadcast_arrays(np.asarray(k, float), np.asarray(h, float), np.asarray(s))
        shape = k.shape
        k, h, s = k.ravel(), h.ravel(), s.ravel().astype(int)
        q = self.state_quantities(k, h, s)
        bounds = self._bounds(q)
        if not np.all(bounds["feasible"]):
            raise ValueError("no feasible action inside the grid at some requested state")
        EV = value_function @ self.params.probabilities
        value, k_next, h_next = self._maximize(EV, q, bounds)
        pol = self._policy_arrays(q, k_next, h_next)
        out = {"value": value, "K_next": q["rk"] + pol["I_K"], "H_next": q["rh"] + pol["I_H"],
               "Y": q["Y"], **pol}
        return {name: v.reshape(shape) for name, v in out.items()}
