"""Deterministic benchmark steady states (initial version by member B).

Member C owns the analytical derivation in the paper and may extend this file.
Keep a single implementation here so that the solver, the tests and the paper
use the same formulas.

Two benchmarks are provided:

1. :func:`no_disaster_steady_state` -- the specification's benchmark: p = 0,
   H = 0. A standard deterministic Ramsey model with

       K_ss = (alpha A L^(1-alpha) / (1/beta - 1 + delta_k))^(1/(1-alpha)).

2. :func:`mean_damage_steady_state` -- member A's calibration benchmark: the
   deterministic economy in which d(s) is replaced by its mean
   dbar = sum_s Pr(s) d_s. Prevention capital solves the two Euler equations

       K:  1 = beta (Y_Q + 1 - delta_k) Q_K,         Q_K = 1 - (1 + eta h) D
       H:  1 = beta [(Y_Q + 1 - delta_k) eta D + (1 - delta_h)(1 - rho dbar)]

   with h = H/K and D = dbar exp(-eta h). Eliminating Y_Q gives
   eta D / Q_K = u with u = 1 - beta (1 - delta_h)(1 - rho dbar); if the left
   side is <= u at h = 0 the solution is the corner h = 0.

Neither is the long-run mean of the stochastic economy; use simulation for that.
"""
from __future__ import annotations

import math

from scipy.optimize import brentq

from .parameters import ModelParams


def no_disaster_steady_state(params: ModelParams) -> dict[str, float]:
    """Analytical steady state of the economy with p = 0 and H = 0."""
    A, L, alpha, beta, dk = params.A, params.L, params.alpha, params.beta, params.delta_k
    K = (alpha * A * L ** (1.0 - alpha) / (1.0 / beta - 1.0 + dk)) ** (1.0 / (1.0 - alpha))
    Y = A * K ** alpha * L ** (1.0 - alpha)
    I_K = dk * K
    C = Y - I_K
    return {"K": K, "H": 0.0, "Y": Y, "C": C, "I_K": I_K, "I_H": 0.0,
            "K_Y": K / Y, "C_Y": C / Y, "r": 1.0 / beta - 1.0}


def mean_damage_steady_state(params: ModelParams) -> dict[str, float]:
    """Deterministic steady state with d(s) replaced by its mean (member A's targets).

    Returns K, H, Y, C, I_K, I_H, the ratio h = H/K, the protected damage rate
    D_K, and the share of unprotected damage that prevention removes.
    """
    P = params
    dbar = P.mean_damage_rate
    u = 1.0 - P.beta * (1.0 - P.delta_h) * (1.0 - P.rho * dbar)

    def damage(h: float) -> float:
        return dbar * math.exp(-P.eta * h)

    def gap(h: float) -> float:  # marginal benefit of h minus its user cost
        D = damage(h)
        return P.eta * D / (1.0 - (1.0 + P.eta * h) * D) - u

    if dbar <= 0.0 or P.eta <= 0.0 or gap(0.0) <= 0.0:
        h = 0.0  # corner: prevention does not pay at the margin
    else:
        hi = 1.0 / P.eta
        while gap(hi) > 0.0:
            hi *= 2.0
        h = brentq(gap, 0.0, hi, xtol=1e-16, rtol=1e-15, maxiter=500)

    D = damage(h)
    Q_K = 1.0 - (1.0 + P.eta * h) * D
    mpk = 1.0 / (P.beta * Q_K) - (1.0 - P.delta_k)  # = alpha A Q^(alpha-1) L^(1-alpha)
    Q = (P.alpha * P.A * P.L ** (1.0 - P.alpha) / mpk) ** (1.0 / (1.0 - P.alpha))
    K = Q / (1.0 - D)
    H = h * K
    Y = P.A * Q ** P.alpha * P.L ** (1.0 - P.alpha)
    I_K = K - (1.0 - P.delta_k) * Q
    I_H = H * (1.0 - (1.0 - P.delta_h) * (1.0 - P.rho * dbar))
    C = Y - I_K - I_H
    return {"K": K, "H": H, "Y": Y, "C": C, "I_K": I_K, "I_H": I_H,
            "K_Y": K / Y, "I_Y": (I_K + I_H) / Y, "C_Y": C / Y, "h": h,
            "D_K": D, "dbar": dbar, "share_prevented": 1.0 - math.exp(-P.eta * h),
            "r": 1.0 / P.beta - 1.0}
