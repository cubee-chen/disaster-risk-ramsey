"""Bilinear interpolation on the (K, H) state grid.

Used by the solver (continuation value), the simulator (policy shares) and the
welfare module (value function). Points outside the grid are never
extrapolated silently: callers check the domain first with :func:`in_domain`.
"""
from __future__ import annotations

import numpy as np


def locate(grid: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the left index i and weight w with x = (1-w) grid[i] + w grid[i+1].

    `x` must lie inside [grid[0], grid[-1]]; values at the upper end get
    i = n-2, w = 1.
    """
    x = np.asarray(x, dtype=float)
    n = grid.shape[0]
    i = np.searchsorted(grid, x, side="right") - 1
    i = np.clip(i, 0, n - 2)
    # Clipping only absorbs round-off at the grid edges; callers reject points
    # that are genuinely outside the grid (see `in_domain`).
    w = np.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)
    return i, w


def bilinear_weights(k_grid: np.ndarray, h_grid: np.ndarray, k: np.ndarray, h: np.ndarray):
    """Indices and weights for bilinear interpolation at points (k, h)."""
    ik, wk = locate(k_grid, k)
    ih, wh = locate(h_grid, h)
    return ik, wk, ih, wh


def bilinear_eval(values: np.ndarray, ik, wk, ih, wh) -> np.ndarray:
    """Evaluate a 2-D array `values[k, h]` with precomputed weights."""
    return ((1.0 - wk) * (1.0 - wh) * values[ik, ih]
            + wk * (1.0 - wh) * values[ik + 1, ih]
            + (1.0 - wk) * wh * values[ik, ih + 1]
            + wk * wh * values[ik + 1, ih + 1])


def bilinear_eval_by_state(values: np.ndarray, ik, wk, ih, wh, s) -> np.ndarray:
    """Evaluate a 3-D array `values[k, h, s]` where `s` varies across points."""
    return ((1.0 - wk) * (1.0 - wh) * values[ik, ih, s]
            + wk * (1.0 - wh) * values[ik + 1, ih, s]
            + (1.0 - wk) * wh * values[ik, ih + 1, s]
            + wk * wh * values[ik + 1, ih + 1, s])


def in_domain(k_grid: np.ndarray, h_grid: np.ndarray, k, h, rel_tol: float = 1e-10) -> np.ndarray:
    """Boolean mask: is (k, h) inside the rectangle spanned by the grids?"""
    k = np.asarray(k, dtype=float)
    h = np.asarray(h, dtype=float)
    k_tol = rel_tol * (k_grid[-1] - k_grid[0])
    h_tol = rel_tol * max(h_grid[-1] - h_grid[0], 1e-300)
    return ((k >= k_grid[0] - k_tol) & (k <= k_grid[-1] + k_tol)
            & (h >= h_grid[0] - h_tol) & (h <= h_grid[-1] + h_tol))
