"""Economic parameters of the stochastic dual-capital Ramsey model.

`ModelParams` is the single, immutable container for *economic* parameters.
Numerical settings live in :class:`src.solver.SolverConfig`.

Three ways to build a parameter set:

* ``ModelParams.baseline()``      -- member A's calibration (imports
  ``src/calibration.py`` and converts its ``Params`` object).
* ``ModelParams.from_json(path)`` -- e.g. ``config/baseline.json`` or
  ``config/provisional.json``.
* ``ModelParams.default()``       -- provisional development/test values from
  the original specification. They are NOT an empirical calibration.

Change a parameter without mutating the original object::

    from dataclasses import replace
    new_params = replace(params, p=0.6)   # validation runs again
"""
from __future__ import annotations

import json
import math
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np

N_STATES = 3  # disaster states: 0 = none, 1 = moderate, 2 = severe


@dataclass(frozen=True)
class ModelParams:
    """Economic parameters (one period = one year).

    Attributes
    ----------
    alpha   : capital income share, 0 < alpha < 1
    beta    : discount factor, 0 < beta < 1
    sigma   : coefficient of relative risk aversion (sigma = 1 is log utility)
    delta_k : normal depreciation of productive capital K
    delta_h : normal depreciation of prevention capital H
    p       : annual probability of a disaster year (state 1 or 2)
    pi      : probability that a disaster year is severe (state 2)
    d1, d2  : unprotected productive-capital damage rates, 0 <= d1 <= d2 < 1
    eta     : effectiveness of prevention capital in D_K = d_s exp(-eta H/K)
    rho     : damage to prevention capital relative to d_s, D_H = rho d_s
    A, L    : TFP and labour (normalised to 1 by default)
    """

    alpha: float
    beta: float
    sigma: float
    delta_k: float
    delta_h: float
    p: float
    pi: float
    d1: float
    d2: float
    eta: float
    rho: float
    A: float = 1.0
    L: float = 1.0

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
                raise TypeError(f"parameter {f.name} must be a real number, got {value!r}")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"parameter {f.name} must be finite, got {value}")
            object.__setattr__(self, f.name, value)  # store plain floats

        checks = {
            "0 < beta < 1": 0.0 < self.beta < 1.0,
            "sigma > 0": self.sigma > 0.0,
            "0 < alpha < 1": 0.0 < self.alpha < 1.0,
            "0 <= delta_k < 1": 0.0 <= self.delta_k < 1.0,
            "0 <= delta_h < 1": 0.0 <= self.delta_h < 1.0,
            "0 <= p <= 1": 0.0 <= self.p <= 1.0,
            "0 <= pi <= 1": 0.0 <= self.pi <= 1.0,
            "0 <= d1 <= d2 < 1": 0.0 <= self.d1 <= self.d2 < 1.0,
            "eta >= 0": self.eta >= 0.0,
            "0 <= rho <= 1": 0.0 <= self.rho <= 1.0,
            "A > 0": self.A > 0.0,
            "L > 0": self.L > 0.0,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError("invalid parameters: " + "; ".join(failed))

    # ------------------------------------------------------------------ #
    # derived parameters
    # ------------------------------------------------------------------ #
    @property
    def probabilities(self) -> np.ndarray:
        """Probabilities of states (0, 1, 2): (1-p, p(1-pi), p pi). Sums to one."""
        return np.array([1.0 - self.p, self.p * (1.0 - self.pi), self.p * self.pi])

    @property
    def damage_rates(self) -> np.ndarray:
        """Unprotected damage rates (0, d1, d2), indexable by a state array."""
        return np.array([0.0, self.d1, self.d2])

    @property
    def mean_damage_rate(self) -> float:
        """Expected unprotected damage rate dbar = sum_s Pr(s) d_s."""
        return float(self.probabilities @ self.damage_rates)

    @property
    def is_log_utility(self) -> bool:
        return abs(self.sigma - 1.0) < 1e-12

    # ------------------------------------------------------------------ #
    # constructors
    # ------------------------------------------------------------------ #
    @classmethod
    def default(cls) -> "ModelParams":
        """Provisional development and test values from the original specification.

        These are NOT empirical estimates for Taiwan. Use them for unit tests
        and quick experiments; use :meth:`baseline` for the calibrated model.
        """
        return cls(alpha=0.282, beta=0.96, sigma=1.0, delta_k=0.055, delta_h=0.03,
                   p=0.4, pi=0.2, d1=0.02, d2=0.10, eta=5.0, rho=0.5, A=1.0, L=1.0)

    @classmethod
    def from_calibration(cls, calibrated: Any, sigma: float = 1.0, L: float = 1.0) -> "ModelParams":
        """Convert member A's ``calibration.Params`` object.

        Member A's object uses ``delta_K``/``delta_H`` and has no ``sigma`` or
        ``L`` (log utility and L = 1 are assumptions of that calibration).
        """
        return cls(alpha=calibrated.alpha, beta=calibrated.beta, sigma=sigma,
                   delta_k=calibrated.delta_K, delta_h=calibrated.delta_H,
                   p=calibrated.p, pi=calibrated.pi, d1=calibrated.d1, d2=calibrated.d2,
                   eta=calibrated.eta, rho=calibrated.rho, A=calibrated.A, L=L)

    @classmethod
    def baseline(cls, **choices: Any) -> "ModelParams":
        """Member A's calibrated baseline, recomputed from ``src/calibration.py``.

        Keyword arguments are passed to ``calibration.recalibrate`` (e.g.
        ``h_scale=2.0`` or ``fix_morakot=False``) for robustness runs.
        """
        from . import calibration  # local import: the model does not depend on it

        calibrated = calibration.recalibrate(**choices) if choices else calibration.baseline()
        return cls.from_calibration(calibrated)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelParams":
        """Build from a mapping; unknown or missing keys raise errors."""
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise KeyError(f"unknown parameter(s): {sorted(unknown)}")
        required = {f.name for f in fields(cls) if f.default is MISSING}
        missing = required - set(data)
        if missing:
            raise KeyError(f"missing parameter(s): {sorted(missing)}")
        return cls(**dict(data))

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelParams":
        """Load from JSON: either a flat mapping or ``{"parameters": {...}, "metadata": {...}}``."""
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if "parameters" in data:
            data = data["parameters"]
        return cls.from_dict(data)

    # ------------------------------------------------------------------ #
    # serialisation
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def to_json(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> None:
        """Write ``{"parameters": {...}, "metadata": {...}}``; floats keep full precision."""
        payload = {"parameters": self.to_dict(), "metadata": dict(metadata or {})}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
