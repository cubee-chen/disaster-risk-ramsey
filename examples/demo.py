"""Minimal tour of the public API for member C.

Run from the project root:   python examples/demo.py   (about one minute)

Every step uses public methods only; the research experiments themselves
(full sweeps, figures, tables) belong in src/experiments.py and
src/visualization.py.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import DisasterRamseyModel  # noqa: E402
from src.parameters import ModelParams  # noqa: E402
from src.solver import SolverConfig  # noqa: E402

pd.set_option("display.width", 120)
pd.set_option("display.float_format", lambda x: f"{x:.6g}")


def main() -> None:
    # ------------------------------------------------------------------ 1. solve
    params = ModelParams.from_json(ROOT / "config" / "baseline.json")  # member A's calibration
    model = DisasterRamseyModel(params)
    config = SolverConfig()  # default grid; SolverConfig.research() for the paper
    solution = model.solve(config=config)
    print("1. Baseline solution")
    print(solution.summary())

    ss = model.mean_damage_steady_state()
    print(f"   deterministic mean-damage steady state: K = {ss['K']:.4f}, H = {ss['H']:.5f}, "
          f"H/K = {ss['h']:.5f}")

    # ------------------------------------------------------------------ 2. long-run simulation
    results = model.simulate(solution=solution, T=10_000, seed=42)
    stats = model.stationary_statistics(results, burn_in=1_000)
    print("\n2. Long-run moments (T = 10,000, burn-in 1,000)")
    for key in ("mean_k", "mean_h", "mean_h_k", "mean_y", "mean_c", "mean_i_h_y",
                "mean_damage_k", "share_periods_ih_zero"):
        print(f"   {key:<24}{stats[key]: .6g}")
    print("   block means (should be stable):")
    print(model.block_means(results, burn_in=1_000, n_blocks=3).to_string())

    # ------------------------------------------------------------------ 3. comparative statics in p
    print("\n3. Comparative statics in p (each p re-solved)")
    uniforms = np.random.default_rng(0).random(4_000)  # common random numbers across p
    rows = []
    for p in (0.3, 0.6, 0.92):
        scenario = DisasterRamseyModel(replace(params, p=p))
        sol_p = scenario.solve(config=config)
        res_p = scenario.simulate(sol_p, shocks=scenario.generate_shocks(None, uniforms=uniforms),
                                  initial_k=ss["K"], initial_h=ss["H"])
        st = scenario.stationary_statistics(res_p, burn_in=1_000)
        # policy at a common state (K*, H = 0, s = 0), re-optimised so that corners are exact
        pol = scenario.get_policy(sol_p, ss["K"], 0.0, 0, method="reoptimize")
        rows.append({"p": p, "mean_h_k": st["mean_h_k"], "mean_i_h_y": st["mean_i_h_y"],
                     "mean_c": st["mean_c"], "I_H at (K*,0,0)": pol["I_H"]})
    print(pd.DataFrame(rows).to_string(index=False))

    # ------------------------------------------------------------------ 4. regimes and welfare
    print("\n4. No prevention vs optimal prevention (same shocks, same initial state)")
    restricted = model.solve(config=config, allow_prevention=False)
    shocks = model.generate_shocks(T=1_000, seed=42)
    k0 = ss["K"]
    opt_path = model.simulate(solution, initial_k=k0, initial_h=0.0, shocks=shocks)
    res_path = model.simulate(restricted, initial_k=k0, initial_h=0.0, shocks=shocks)
    table = pd.DataFrame({
        "optimal": model.stationary_statistics(opt_path, burn_in=200),
        "no prevention": model.stationary_statistics(res_path, burn_in=200),
    }).loc[["mean_k", "mean_h", "mean_y", "mean_c", "mean_loss_k"]]
    print(table.to_string())
    cmp_ = model.compare_welfare(restricted, solution, k0, 0.0)
    print(f"   W(no prevention) = {cmp_['W_reference']:.6f}   W(optimal) = {cmp_['W_alternative']:.6f}"
          f"   CEV = {100 * cmp_['cev']:.4f}% of consumption")

    # ------------------------------------------------------------------ 5. forced severe disaster
    print("\n5. Forced severe disaster in year 5 (planner follows the stochastic policy)")
    forced = np.zeros(30, dtype=int)
    forced[5] = 2
    a = model.simulate(solution, shocks=forced, initial_k=k0, initial_h=ss["H"])
    b = model.simulate(restricted, shocks=forced, initial_k=k0, initial_h=0.0)
    print(pd.DataFrame({"t": a["t"], "Y optimal": a["Y"], "Y no prev.": b["Y"],
                        "loss_k optimal": a["loss_k"], "loss_k no prev.": b["loss_k"]}).iloc[3:10].to_string(index=False))

    # ------------------------------------------------------------------ 6. fixed prevention share
    tau = 0.0002  # I_H = 0.02% of output, close to the optimal long-run share
    fixed = model.solve(config=config, fixed_prevention_share=tau)
    cmp_fixed = model.compare_welfare(fixed, solution, k0, ss["H"])
    print(f"\n6. Fixed share tau = {tau}: CEV of optimal policy relative to fixed = "
          f"{100 * cmp_fixed['cev']:.5f}% of consumption")


if __name__ == "__main__":
    main()
