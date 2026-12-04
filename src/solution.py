"""Structured solver output.

Array convention: every policy / value array has shape (n_k, n_h, 3), indexed
by (K node, H node, current disaster state s).

* ``policy_k``, ``policy_h`` are NEXT-PERIOD capital stocks K', H'.
* ``policy_ik``, ``policy_ih`` are current investment FLOWS I_K, I_H.
* ``share_ik``, ``share_ih`` are I_K / Y and I_H / Y; the simulator
  interpolates these shares (see ``simulation.py``) so that off-grid
  policies are always feasible.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .parameters import ModelParams


@dataclass
class ModelSolution:
    params: ModelParams
    config: Any  # SolverConfig (typed loosely to avoid a circular import)

    k_grid: np.ndarray
    h_grid: np.ndarray

    value_function: np.ndarray

    policy_k: np.ndarray
    policy_h: np.ndarray
    policy_c: np.ndarray

    policy_ik: np.ndarray
    policy_ih: np.ndarray

    share_ik: np.ndarray
    share_ih: np.ndarray
    output: np.ndarray

    iterations: int
    converged: bool
    residual: float

    allow_prevention: bool
    fixed_prevention_share: float | None
    regime: str
    diagnostics: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> tuple[int, int, int]:
        return self.value_function.shape

    @property
    def expected_value(self) -> np.ndarray:
        """Pre-shock value W(K, H) = sum_j p_j V(K, H, j) on the grid, shape (n_k, n_h)."""
        return self.value_function @ self.params.probabilities

    def check_params(self, params: ModelParams) -> None:
        """Raise if this solution was computed for different economic parameters."""
        if params != self.params:
            diff = {k: (v, getattr(params, k)) for k, v in self.params.to_dict().items()
                    if getattr(params, k) != v}
            raise ValueError("solution was computed for different parameters "
                             f"(solution value, model value): {diff}")

    def summary(self) -> str:
        d = self.diagnostics
        lines = [
            f"ModelSolution  regime={self.regime}"
            + (f" (tau={self.fixed_prevention_share})" if self.fixed_prevention_share is not None else ""),
            f"  converged={self.converged}  iterations={self.iterations}  "
            f"Bellman residual={self.residual:.2e}",
            f"  grid: K in [{self.k_grid[0]:.4g}, {self.k_grid[-1]:.4g}] ({self.k_grid.size} nodes), "
            f"H in [0, {self.h_grid[-1]:.4g}] ({self.h_grid.size} nodes)",
        ]
        if d:
            lines.append(
                f"  grid-bound binding states: K upper {d.get('k_upper_grid_binding')}, "
                f"K lower {d.get('k_lower_grid_binding')}, H upper {d.get('h_upper_grid_binding')} "
                f"of {d.get('n_states')}")
            lines.append(f"  states with I_H = 0: {100 * d.get('share_states_ih_zero', float('nan')):.1f}%   "
                         f"solve time {d.get('solve_seconds', float('nan')):.1f}s")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # persistence: lets member C reuse solutions without re-solving
    # ------------------------------------------------------------------ #
    _ARRAYS = ("k_grid", "h_grid", "value_function", "policy_k", "policy_h", "policy_c",
               "policy_ik", "policy_ih", "share_ik", "share_ih", "output")

    def save(self, path: str | Path) -> None:
        """Save to a compressed .npz file (arrays + JSON metadata)."""
        diag = {k: v for k, v in self.diagnostics.items()}
        meta = {
            "params": self.params.to_dict(), "config": self.config.to_dict(),
            "iterations": self.iterations, "converged": self.converged, "residual": self.residual,
            "allow_prevention": self.allow_prevention,
            "fixed_prevention_share": self.fixed_prevention_share, "regime": self.regime,
            "diagnostics": diag,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, meta=np.array(json.dumps(meta, default=float)),
                            **{name: getattr(self, name) for name in self._ARRAYS})

    @classmethod
    def load(cls, path: str | Path) -> "ModelSolution":
        from .solver import SolverConfig  # local import avoids a circular import

        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            arrays = {name: data[name] for name in cls._ARRAYS}
        return cls(params=ModelParams.from_dict(meta["params"]),
                   config=SolverConfig.from_dict(meta["config"]),
                   iterations=meta["iterations"], converged=meta["converged"],
                   residual=meta["residual"], allow_prevention=meta["allow_prevention"],
                   fixed_prevention_share=meta["fixed_prevention_share"],
                   regime=meta["regime"], diagnostics=meta["diagnostics"], **arrays)
