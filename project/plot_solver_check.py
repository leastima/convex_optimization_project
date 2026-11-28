"""Summarize step 1 (solver_check.py): convergence curves + iteration/time table.

Author: Xiaozhen Gan
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# reference categorical palette, fixed order (dataviz skill references/palette.md, light mode)
SOLVERS = [("gd", "GD (fixed step)", "#257de0"),
           ("adagd", "AdaGD (official code)", "#f47230"),
           ("fista", "FISTA (paper, no restart)", "#00b894"),
           ("fista_restart", "FISTA + restart", "#f2a600"),
           ("fista_sc_restart", "FISTA + restart, strong-convex momentum", "#ee7fac")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/explore/solver_check")
    args = parser.parse_args()
    traj = pd.read_csv(args.input / "trajectories.csv").drop_duplicates(
        ["lmbd", "mu", "image", "solver", "iter"], keep="last")
    summ = pd.read_csv(args.input / "summary.csv")
    import json
    L = json.loads((args.input / "manifest.json").read_text())["L"]

    # f* per (params, image): best objective reached by any solver
    key = ["lmbd", "mu", "image"]
    fstar = traj.groupby(key).objective.min().rename("fstar")
    f0 = traj[traj.iter == 0].groupby(key).objective.first().rename("f0")
    traj = traj.join(fstar, on=key).join(f0, on=key)
    traj["rel_gap"] = (traj.objective - traj.fstar) / (traj.f0 - traj.fstar)

    # ---- table: iterations, time, agreement of final answers
    ref = summ[summ.solver == "adagd"].set_index(key)
    summ = summ.join(ref[["final_psnr_db"]].rename(columns={"final_psnr_db": "adagd_psnr"}), on=key)
    summ = summ.join(fstar, on=key)
    summ["psnr_minus_adagd_db"] = summ.final_psnr_db - summ.adagd_psnr
    summ["objective_rel_to_best"] = (summ.final_objective - summ.fstar) / summ.fstar
    table = (summ.groupby(["lmbd", "mu", "solver"], sort=False)
             .agg(iterations_mean=("iterations", "mean"), iterations_max=("iterations", "max"),
                  seconds_total=("solver_seconds", "sum"),
                  max_abs_psnr_diff_vs_adagd_db=("psnr_minus_adagd_db", lambda s: s.abs().max()),
                  max_objective_rel_to_best=("objective_rel_to_best", "max"),
                  hit_max_iter=("stop_reason", lambda s: int((s == "max_iter").sum())))
             .reset_index())
    table.to_csv(args.input / "solver_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # ---- figure: median relative objective gap vs iteration, one panel per (lambda, mu)
    params = list(dict.fromkeys(zip(summ.lmbd, summ.mu)))
    fig, axes = plt.subplots(1, len(params), figsize=(max(4.6 * len(params), 9), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    floor = 1e-9
    for ax, (lmbd, mu) in zip(axes, params):
        sub = traj[(traj.lmbd == lmbd) & (traj.mu == mu) & (traj.iter > 0)]
        # strongly convex theory: kappa = (1 + lmbd*mu*L) / 1
        kappa = 1 + lmbd * mu * L
        k = np.arange(1, 3001)
        ax.plot(k, (1 - 1 / kappa) ** k, ls="--", lw=1, color="#9c9c9c", zorder=1)
        ax.plot(k, (1 - 1 / np.sqrt(kappa)) ** k, ls=":", lw=1.2, color="#9c9c9c", zorder=1)
        ax.text(1.2, 3e-7, f"κ = 1 + λμL ≈ {kappa:.0f}\n- - GD theory (1 − 1/κ)^k\n··· accelerated theory (1 − 1/√κ)^k",
                color=TEXT2, fontsize=7.5, va="top")
        for name, label, color in SOLVERS:
            s = sub[sub.solver == name]
            if s.empty:
                continue
            med = s.groupby("iter").rel_gap.median().clip(lower=floor)
            ax.plot(med.index, med.values, lw=2, color=color, label=label, zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(floor, 2); ax.set_xlim(1, 3000)
        ax.set_title(f"λ = {lmbd:.3g}, μ = {mu:g}", color=TEXT, fontsize=10)
        ax.set_xlabel("iteration k", color=TEXT2)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].set_ylabel("relative objective gap  (f_k − f*) / (f_0 − f*)\nmedian over 4 Set12 images",
                       color=TEXT2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("CRR-NN proximal denoising (σ = 25, model t = 10):\nall solvers reach the same minimum, "
                 "at very different speeds", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 0.92))
    fig.savefig(args.input / "convergence.png", dpi=180)
    print(f"saved {args.input / 'convergence.png'}")


if __name__ == "__main__":
    main()
