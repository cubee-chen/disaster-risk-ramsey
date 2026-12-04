"""
parameters.py -- calibration of the typhoon / disaster-prevention model for Taiwan
==================================================================================
Advanced Macro term paper, "Optimal Capital Allocation under Disaster Risk".
Calibration by member A (Zhang Kairui). Read it with the doc "Calibration memo:
typhoon prevention model", which explains each number; its appendix links every
source used here.

THE MODEL THIS FILE CALIBRATES (annual, no growth, log utility, labour L = 1)
    typhoon state s in {0, 1, 2} = none / ordinary / severe, i.i.d. across years
        probs = [1 - p, p(1 - pi), p pi]          d = [0, d1, d2]
    D_K(s) = d[s] * exp(-eta * H / K)     share of productive capital destroyed
    D_H(s) = rho * d[s]                   share of prevention capital destroyed
    Kt = (1 - D_K) K                      productive capital left after the typhoon
    Y  = A * Kt**alpha
    C + K' + H' = Y + (1 - delta_K) Kt + (1 - delta_H)(1 - D_H) H
    V(K, H, s) = max over (K', H') of  ln C + beta * sum_j probs[j] * V(K', H', j)
K and H are in place before the year's typhoon state is drawn; the state then hits both.

HOW TO USE IT
    from parameters import baseline, steady_state, grid_hints
    P  = baseline()                   # calibrated parameters (frozen dataclass)
    ss = steady_state(P)              # deterministic steady state (d(s) replaced by its mean)
    P.resources(K, H, s)              # right-hand side of the budget: C + K' + H' = this
    P.output(K, H, s), P.damage_K(K, H, s), P.probs, P.d, P.utility(c)
    P2 = P.replace(p=0.95)            # an experiment: change one parameter, keep the rest
    P3 = recalibrate(h_scale=2.0)     # a robustness check: redo the whole calibration
    grid_hints(P)                     # K and H ranges for value-function iteration
Run `python parameters.py` to print the data, the calibration table, the checks
and the robustness runs.

FILE MAP
    1. DATA       every raw number used, with its source
    2. CHOICES    every judgment call, in one place
    3. MOMENTS    data -> the targets the model has to match
    4. PARAMS     the parameter set and the model's building blocks
    5. CALIBRATE  targets -> parameters, from the steady-state equations
    6. CHECKS     steady state, target errors, Euler residuals, robustness, report
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace as _dc_replace

import numpy as np

# =============================================================================
# 1. DATA -- every raw number used (links in the memo's appendix)
# =============================================================================

# Penn World Table 11.0 via FRED, Taiwan.   year: (labsh, rnna, rgdpna, csh_i)
#   labsh   labour share of GDP                              FRED LABSHPTWA156NRUG
#   rnna    capital stock, constant 2021 national prices     FRED RKNANPTWA666NRUG
#   rgdpna  real GDP, constant 2021 national prices          FRED RGDPNATWA666NRUG
#   csh_i   gross capital formation, share of GDP            FRED CSHICPTWA156NRUG
PWT = {
    2015: (0.650920629501343, 5161581.00, 1125121.750, 0.215756028890610),
    2016: (0.650920629501343, 5268292.50, 1149481.750, 0.208335921168327),
    2017: (0.650920629501343, 5365603.00, 1187545.375, 0.197713524103165),
    2018: (0.650920629501343, 5469024.50, 1220639.625, 0.213012203574181),
    2019: (0.650920629501343, 5608970.50, 1258039.250, 0.223650157451630),
    2020: (0.650920629501343, 5763351.50, 1300644.500, 0.234800979495049),
    2021: (0.650920629501343, 5970017.50, 1386752.875, 0.270064711570740),
    2022: (0.650920629501343, 6193902.00, 1422647.750, 0.277147978544235),
    2023: (0.650920629501343, 6350817.50, 1440848.500, 0.241250529885292),
}

# Penn World Table 11.0 exchange rate, NTD per USD, 2009 (FRED XRNCUSTWA618NRUG).
NTD_PER_USD_2009 = 33.06

# IMF World Economic Outlook: GDP at current prices, billions of USD (NGDPD), Taiwan.
GDP_USD_BN = {
    2000: 330.680, 2001: 299.276, 2002: 307.439, 2003: 317.381, 2004: 346.924,
    2005: 374.060, 2006: 386.450, 2007: 406.907, 2008: 415.901, 2009: 390.829,
    2010: 444.281, 2011: 483.974, 2012: 495.610, 2013: 512.943, 2014: 535.328,
    2015: 534.515, 2016: 543.081, 2017: 591.687, 2018: 610.690, 2019: 613.512,
    2020: 676.861, 2021: 776.965, 2022: 765.624, 2023: 757.387, 2024: 801.495,
}

# EM-DAT country profiles (HDX file emdat-country-profiles_2026_12_02.xlsx), rows with
# Country = "Taiwan (Province of China)" and Disaster Subtype = "Tropical cyclone".
#   year: (number of events, Total Damage in USD of that year)
#   None = EM-DAT lists the event(s) but gives no damage figure.
#   A year that is missing (2002, 2011) has no tropical-cyclone entry at all.
EMDAT_TYPHOON = {
    2000: (2, 285_000_000), 2001: (4, 1_045_000_000), 2003: (1, 115_000_000),
    2004: (5, 428_510_000), 2005: (4, 239_000_000), 2006: (2, 2_200_000),
    2007: (2, 60_000_000), 2008: (5, 142_400_000), 2009: (1, 250_000_000),
    2010: (2, 73_100_000), 2012: (2, 35_300_000), 2013: (3, 61_600_000),
    2014: (2, 420_000_000), 2015: (3, 26_000_000), 2016: (3, 180_000_000),
    2017: (1, 17_200_000), 2018: (1, 34_000_000), 2019: (1, None),
    2020: (1, None), 2021: (1, None), 2022: (1, 400_000),
    2023: (3, 10_000_000), 2024: (3, 286_000_000),
}

# Typhoon Morakot (2009). EM-DAT records USD 0.25 bn, which is below the Ministry of
# Agriculture's final farm-loss count alone (NTD 19.6 bn). The baseline replaces it with
# the NTD 120 bn special reconstruction budget of the 2009 Morakot special act.
MORAKOT_RECONSTRUCTION_NTD = 120e9

# MOEA / Water Resources Agency: national flood-control budgets, NTD.  (first, last, total)
MOEA_FLOOD_BUDGET_NTD = ((1982, 2013, 2795.22e8), (2014, 2026, 1851.11e8))

# DGBAS: nominal GDP of 2024, NTD (revised figure, release of November 2026).
GDP_NTD_2024 = 25.7281e12

# BEA Working Paper 2020-12, Table 4: government "conservation and development"
# structures (dams, levees, flood control) depreciate at 0.0152 a year (60-year life).
BEA_DELTA_CONSERVATION = 0.0152


# =============================================================================
# 2. CHOICES -- every judgment call; recalibrate(**changes) tries others
# =============================================================================

@dataclass(frozen=True)
class Choices:
    macro_years: tuple = (2015, 2023)     # averages for alpha, K/Y, I/Y (PWT ends in 2023)
    disaster_years: tuple = (2000, 2024)  # EM-DAT profiles start in 2000; 2025 is still filling in
    severe_share: float = 0.10            # severe = worst 10% of years, rounded up (3 of 25)
    fix_morakot: bool = True              # 2009 = reconstruction budget instead of EM-DAT
    h_scale: float = 1.0                  # scales the measured prevention stock (a lower bound)
    delta_H: float = BEA_DELTA_CONSERVATION
    rho: float = 0.0                      # prevention capital is not destroyed by typhoons


# =============================================================================
# 3. MOMENTS -- data -> the targets the model has to match
# =============================================================================

def prevention_stock_ntd(year: int, delta_H: float) -> float:
    """Perpetual inventory: spread each MOEA total evenly over its years, then
    depreciate each year's spending at delta_H until the end of `year`."""
    H = 0.0
    for first, last, total in MOEA_FLOOD_BUDGET_NTD:
        per_year = total / (last - first + 1)
        for t in range(first, min(last, year) + 1):
            H += per_year * (1.0 - delta_H) ** (year - t)
    return H


def moments_from_data(ch: Choices = Choices()) -> dict:
    """Return the calibration targets and the year-by-year typhoon table behind them."""
    y0, y1 = ch.macro_years
    macro = [PWT[y] for y in sorted(PWT) if y0 <= y <= y1]
    alpha = float(1.0 - np.mean([row[0] for row in macro]))
    K_Y = float(np.mean([row[1] / row[2] for row in macro]))
    I_Y = float(np.mean([row[3] for row in macro]))

    # Typhoon losses: D_t = damage_t / GDP_t / (K/Y) = share of the capital stock lost.
    a, b = ch.disaster_years
    years = []
    for y in range(a, b + 1):
        events, damage = EMDAT_TYPHOON.get(y, (0, None))
        if y == 2009 and ch.fix_morakot:
            damage = MORAKOT_RECONSTRUCTION_NTD / NTD_PER_USD_2009
        loss_gdp = None if damage is None else damage / (GDP_USD_BN[y] * 1e9)
        D = None if loss_gdp is None else loss_gdp / K_Y
        years.append({"year": y, "events": events, "damage_usd": damage,
                      "gdp_usd_bn": GDP_USD_BN[y], "loss_gdp": loss_gdp, "D": D})

    # States: 0 = no typhoon entry; 2 = the worst `severe_share` of all years; 1 = the rest.
    N = len(years)
    n_severe = math.ceil(ch.severe_share * N - 1e-9)
    ranked = sorted((r for r in years if r["events"] > 0 and r["D"] is not None),
                    key=lambda r: r["D"], reverse=True)
    severe_years = {r["year"] for r in ranked[:n_severe]}
    for r in years:
        r["state"] = 0 if r["events"] == 0 else (2 if r["year"] in severe_years else 1)

    n_hit = sum(r["state"] >= 1 for r in years)
    p = n_hit / N
    pi = len(severe_years) / n_hit
    # Years with events but no damage figure count toward p, not toward the averages.
    D1 = float(np.mean([r["D"] for r in years if r["state"] == 1 and r["D"] is not None]))
    D2 = float(np.mean([r["D"] for r in years if r["state"] == 2]))

    # Prevention capital relative to productive capital, end of 2024.
    H_ntd = ch.h_scale * prevention_stock_ntd(2024, ch.delta_H)
    h = H_ntd / (K_Y * GDP_NTD_2024)

    return {"alpha": alpha, "K_Y": K_Y, "I_Y": I_Y, "p": p, "pi": pi, "D1": D1,
            "D2": D2, "Dbar": p * (1 - pi) * D1 + p * pi * D2, "h": h, "H_ntd": H_ntd,
            "delta_H": ch.delta_H, "rho": ch.rho, "years": years, "choices": ch}


# =============================================================================
# 4. PARAMS -- the parameter set and the model's building blocks
# =============================================================================

@dataclass(frozen=True)
class Params:
    beta: float       # discount factor
    alpha: float      # capital share
    delta_K: float    # depreciation of productive capital
    delta_H: float    # depreciation of prevention capital
    eta: float        # effectiveness of prevention capital
    rho: float        # vulnerability of prevention capital
    p: float          # probability of a typhoon year
    pi: float         # probability that a typhoon year is severe
    d1: float         # unprotected damage share, ordinary year
    d2: float         # unprotected damage share, severe year
    A: float = 1.0    # TFP (normalisation)

    @property
    def probs(self) -> np.ndarray:
        return np.array([1 - self.p, self.p * (1 - self.pi), self.p * self.pi])

    @property
    def d(self) -> np.ndarray:
        return np.array([0.0, self.d1, self.d2])

    @property
    def dbar(self) -> float:
        return float(self.probs @ self.d)

    def damage_K(self, K, H, s):
        return self.d[s] * np.exp(-self.eta * np.asarray(H) / np.asarray(K))

    def damage_H(self, s):
        return self.rho * self.d[s]

    def K_tilde(self, K, H, s):
        return (1.0 - self.damage_K(K, H, s)) * K

    def output(self, K, H, s):
        return self.A * self.K_tilde(K, H, s) ** self.alpha

    def resources(self, K, H, s):
        """Right-hand side of C + K' + H' = Y + (1-dK) Kt + (1-dH)(1-D_H) H."""
        Kt = self.K_tilde(K, H, s)
        return (self.A * Kt ** self.alpha + (1 - self.delta_K) * Kt
                + (1 - self.delta_H) * (1 - self.damage_H(s)) * H)

    @staticmethod
    def utility(c):
        c = np.asarray(c, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(c > 0, np.log(np.where(c > 0, c, 1.0)), -np.inf)

    def replace(self, **changes) -> "Params":
        return _dc_replace(self, **changes).validate()

    def validate(self) -> "Params":
        checks = {
            "0 < beta < 1": 0 < self.beta < 1,
            "0 < alpha < 1": 0 < self.alpha < 1,
            "0 < delta_K < 1": 0 < self.delta_K < 1,
            "0 <= delta_H < 1": 0 <= self.delta_H < 1,
            "eta >= 0": self.eta >= 0,
            "0 <= rho <= 1": 0 <= self.rho <= 1,
            "0 <= p <= 1": 0 <= self.p <= 1,
            "0 <= pi <= 1": 0 <= self.pi <= 1,
            "0 <= d1 <= d2 < 1": 0 <= self.d1 <= self.d2 < 1,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError("invalid parameters: " + ", ".join(failed))
        return self


# =============================================================================
# 5. CALIBRATE -- targets -> parameters, from the steady-state equations
# =============================================================================

def calibrate(ch: Choices = Choices(), tol: float = 1e-14, max_iter: int = 1000) -> Params:
    """Solve the steady-state equations for delta_K, beta, eta, d1, d2 (memo, section 3).

    Expected damage share Dbar = p(1-pi) D1 + p pi D2, unprotected damage dbar = Dbar e^(eta h):
      law of motion of K:   delta_K = 1 - (1 - i_K)/(1 - Dbar),
                            i_K = (I/Y)/(K/Y) - h [1 - (1-delta_H)(1 - rho dbar)]
      Euler equation, K:    beta = 1 / { [alpha/((K/Y)(1-Dbar)) + 1 - delta_K] [1 - (1 + eta h) Dbar] }
      Euler equation, H:    eta = u (1 - Dbar) / (Dbar (1 + u h)),  u = 1 - beta (1-delta_H)(1 - rho dbar)
      damage split:         d2/d1 = D2/D1,  p(1-pi) d1 + p pi d2 = dbar
    beta, eta and dbar depend on each other, so they are iterated to a fixed point.
    """
    m = moments_from_data(ch)
    alpha, K_Y, I_Y, h = m["alpha"], m["K_Y"], m["I_Y"], m["h"]
    p, pi, D1, D2, Dbar = m["p"], m["pi"], m["D1"], m["D2"], m["Dbar"]
    dH, rho = m["delta_H"], m["rho"]

    eta, dbar = 0.0, Dbar
    for _ in range(max_iter):
        i_K = I_Y / K_Y - h * (1 - (1 - dH) * (1 - rho * dbar))
        delta_K = 1 - (1 - i_K) / (1 - Dbar)
        beta = 1 / ((alpha / (K_Y * (1 - Dbar)) + 1 - delta_K) * (1 - (1 + eta * h) * Dbar))
        u = 1 - beta * (1 - dH) * (1 - rho * dbar)
        eta_new = u * (1 - Dbar) / (Dbar * (1 + u * h))
        dbar_new = Dbar * math.exp(eta_new * h)
        done = abs(eta_new - eta) <= tol * eta_new and abs(dbar_new - dbar) <= tol * dbar_new
        eta, dbar = eta_new, dbar_new
        if done:
            break
    else:
        raise RuntimeError("calibration did not converge")

    d1 = dbar / (p * (1 - pi) + p * pi * D2 / D1)
    return Params(beta=beta, alpha=alpha, delta_K=delta_K, delta_H=dH, eta=eta, rho=rho,
                  p=p, pi=pi, d1=d1, d2=d1 * D2 / D1).validate()


def baseline() -> Params:
    return calibrate(Choices())


def recalibrate(**changes) -> Params:
    """Redo the calibration with other choices, e.g. recalibrate(fix_morakot=False)."""
    return calibrate(Choices(**changes))


# =============================================================================
# 6. CHECKS -- steady state, target errors, Euler residuals, robustness, report
# =============================================================================

def steady_state(P: Params) -> dict:
    """Deterministic steady state with d(s) replaced by its mean dbar.

    The calibration targets are defined here. The stochastic model's long-run averages
    will differ slightly (precautionary saving), so compare them after solving.
    """
    dbar = P.dbar
    u = 1 - P.beta * (1 - P.delta_H) * (1 - P.rho * dbar)

    def D_of(h):
        return dbar * math.exp(-P.eta * h)

    def h_gap(h):  # marginal benefit of prevention minus its user cost u
        D = D_of(h)
        return P.eta * D / (1 - (1 + P.eta * h) * D) - u

    if h_gap(0.0) <= 0:
        h = 0.0  # prevention does not pay: corner solution
    else:
        lo, hi = 0.0, 1.0
        while h_gap(hi) > 0:
            hi *= 2
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if h_gap(mid) > 0 else (lo, mid)
        h = 0.5 * (lo + hi)

    D = D_of(h)
    mpk = 1 / (P.beta * (1 - (1 + P.eta * h) * D)) - (1 - P.delta_K)  # = alpha A Kt^(alpha-1)
    Kt = (P.alpha * P.A / mpk) ** (1 / (1 - P.alpha))
    K = Kt / (1 - D)
    H = h * K
    Y = P.A * Kt ** P.alpha
    I_K = K - (1 - P.delta_K) * Kt
    I_H = H * (1 - (1 - P.delta_H) * (1 - P.rho * dbar))
    C = Y - I_K - I_H
    return {"K": K, "H": H, "Y": Y, "C": C, "I_K": I_K, "I_H": I_H,
            "K_Y": K / Y, "I_Y": (I_K + I_H) / Y, "C_Y": C / Y, "h": h,
            "D_K": D, "dbar": dbar, "share_prevented": 1 - math.exp(-P.eta * h),
            "r": 1 / P.beta - 1}


def euler_residuals(P: Params, ss: dict | None = None, step: float = 1e-6) -> dict:
    """beta * dR/dK - 1 and beta * dR/dH - 1 at the steady state, by finite differences,
    where R is the budget's right-hand side with d(s) replaced by dbar. Both should be ~0."""
    ss = ss or steady_state(P)
    dbar = P.dbar

    def R(K, H):
        Kt = (1 - dbar * math.exp(-P.eta * H / K)) * K
        return P.A * Kt ** P.alpha + (1 - P.delta_K) * Kt + (1 - P.delta_H) * (1 - P.rho * dbar) * H

    K, H = ss["K"], ss["H"]
    eK, eH = step * K, step * K
    dR_dK = (R(K + eK, H) - R(K - eK, H)) / (2 * eK)
    dR_dH = (R(K, H + eH) - R(K, H - eH)) / (2 * eH)
    return {"K": P.beta * dR_dK - 1, "H": P.beta * dR_dH - 1}


def target_errors(P: Params, ch: Choices = Choices()) -> dict:
    """Model steady state minus data target, for each matched moment."""
    m, ss = moments_from_data(ch), steady_state(P)
    return {"K/Y": ss["K_Y"] - m["K_Y"], "I/Y": ss["I_Y"] - m["I_Y"],
            "H/K": ss["h"] - m["h"], "expected damage": ss["D_K"] - m["Dbar"]}


def grid_hints(P: Params) -> dict:
    """Ranges for value-function iteration: K within 25% of its steady state,
    H from zero to three times its steady state."""
    ss = steady_state(P)
    return {"K_min": 0.75 * ss["K"], "K_max": 1.25 * ss["K"],
            "H_min": 0.0, "H_max": 3.0 * ss["H"], "K_ss": ss["K"], "H_ss": ss["H"]}


ROBUSTNESS = (
    ("Baseline", {}),
    ("Morakot as EM-DAT records it", {"fix_morakot": False}),
    ("Prevention stock doubled", {"h_scale": 2.0}),
    ("delta_H = 0.025 (40-year life)", {"delta_H": 0.025}),
    ("Severe = worst 5% of years", {"severe_share": 0.05}),
    ("Severe = worst 20% of years", {"severe_share": 0.20}),
)


def robustness() -> list:
    rows = []
    for name, changes in ROBUSTNESS:
        P = recalibrate(**changes)
        ss = steady_state(P)
        rows.append({"case": name, "beta": P.beta, "delta_K": P.delta_K, "eta": P.eta,
                     "p": P.p, "pi": P.pi, "d1": P.d1, "d2": P.d2, "dbar": P.dbar,
                     "share_prevented": ss["share_prevented"]})
    return rows


PARAM_INFO = {  # name: (meaning, how it is set)
    "alpha":   ("capital share", "data: 1 - PWT labour share, 2015-2023 mean"),
    "delta_H": ("depreciation, prevention capital", "external: BEA, conservation & development"),
    "rho":     ("vulnerability of prevention capital", "assumption: 0"),
    "p":       ("P(typhoon year)", "data: EM-DAT, share of 2000-2024 with a typhoon entry"),
    "pi":      ("P(severe | typhoon year)", "data: worst 10% of years / typhoon years"),
    "delta_K": ("depreciation, productive capital", "internal: law of motion of K"),
    "beta":    ("discount factor", "internal: Euler equation for K"),
    "eta":     ("effectiveness of prevention", "internal: Euler equation for H"),
    "d1":      ("unprotected damage, ordinary year", "internal: damage function, D1"),
    "d2":      ("unprotected damage, severe year", "internal: damage function, D2/D1"),
    "A":       ("TFP", "normalisation: 1"),
}


def print_report(ch: Choices = Choices()) -> None:
    m, P = moments_from_data(ch), calibrate(ch)
    ss = steady_state(P)
    line = "-" * 78
    print("TYPHOON YEARS (EM-DAT tropical cyclones; D = damage / GDP / (K/Y))")
    print(f"{'year':>5} {'events':>6} {'damage USD m':>13} {'GDP USD bn':>11} {'D (% of K)':>11} {'state':>6}")
    for r in m["years"]:
        dmg = "-" if r["damage_usd"] is None else f"{r['damage_usd'] / 1e6:,.1f}"
        D = "-" if r["D"] is None else f"{100 * r['D']:.4f}"
        note = "  (reconstruction budget)" if r["year"] == 2009 and ch.fix_morakot else ""
        print(f"{r['year']:>5} {r['events']:>6} {dmg:>13} {r['gdp_usd_bn']:>11.1f} {D:>11} {r['state']:>6}{note}")
    print(line)
    print("TARGETS")
    print(f"  K/Y = {m['K_Y']:.4f}   I/Y = {m['I_Y']:.4f}   H/K = {m['h']:.5f}"
          f"   (H = NTD {m['H_ntd'] / 1e9:,.1f} bn at end-2024)")
    print(f"  p = {m['p']:.4f}   pi = {m['pi']:.4f}   D1 = {m['D1']:.3e}   D2 = {m['D2']:.3e}"
          f"   expected damage = {m['Dbar']:.3e}")
    print(line)
    print("CALIBRATED PARAMETERS")
    for name, (meaning, how) in PARAM_INFO.items():
        print(f"  {name:<8}= {getattr(P, name):<12.6g} {meaning:<36} {how}")
    print(line)
    print("STEADY STATE (deterministic, d(s) at its mean)")
    print(f"  K = {ss['K']:.4f}  H = {ss['H']:.5f}  Y = {ss['Y']:.4f}  C/Y = {ss['C_Y']:.4f}"
          f"  r = {ss['r']:.4f}  damage prevented = {100 * ss['share_prevented']:.1f}%")
    print("CHECKS (should all be ~0)")
    for k, v in {**target_errors(P, ch), **{"Euler " + k: v for k, v in euler_residuals(P, ss).items()}}.items():
        print(f"  {k:<18}{v: .2e}")
    print(line)
    print("ROBUSTNESS")
    print(f"  {'case':<32}{'beta':>8}{'delta_K':>9}{'eta':>8}{'pi':>7}{'d1':>11}{'d2':>11}{'prevented':>10}")
    for r in robustness():
        print(f"  {r['case']:<32}{r['beta']:>8.4f}{r['delta_K']:>9.4f}{r['eta']:>8.1f}{r['pi']:>7.3f}"
              f"{r['d1']:>11.3e}{r['d2']:>11.3e}{100 * r['share_prevented']:>9.1f}%")
    print(line)
    g = grid_hints(P)
    print(f"GRID HINTS  K in [{g['K_min']:.3f}, {g['K_max']:.3f}]   H in [0, {g['H_max']:.4f}]")


if __name__ == "__main__":
    print_report()
