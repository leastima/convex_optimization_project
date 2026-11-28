"""Figure for the diagnostic: converged PSNR as a function of lambda (mu = 16) vs. the

Author: Xiaozhen Gan
official 200-step early-stopped AdaGD, on Set12 (validation) and BSD68 (test, diagnostic)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CONV, EARLY = "#257de0", "#f47230"  # palette slots 1, 2
OFFICIAL = 11.31370849898476

res = ROOT / "results/explore"
set12 = pd.read_csv(res / "retune_converged/per_point_log.csv").drop_duplicates(["lmbd", "mu"], keep="last")
set12 = set12[(set12.mu == 16.0) & set12.lmbd.between(10.85, 11.85)].sort_values("lmbd")
set12_A = pd.read_csv(res / "diag_early_stop_vs_lambda/part1_set12.csv").A_200step.mean()
bsd = pd.read_csv(res / "diag_early_stop_vs_lambda/part2_summary.csv").sort_values("lmbd")
bsd_A = pd.read_csv(res / "bsd68_abc/per_image.csv").query("group == 'A'").psnr_db.mean()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
axes[1].set_xlim(9.9, 11.45)
axes[1].set_ylim(27.95, 28.09)
panels = [(axes[0], set12.lmbd, set12.psnr, set12_A, "Set12 (validation, where λ was tuned)"),
          (axes[1], bsd.lmbd, bsd.mean_psnr, bsd_A, "BSD68 (test) — diagnostic only (λ = 9, 9.5 off-scale below)")]
for ax, lam, ps, a, title in panels:
    ax.plot(lam, ps, "-o", color=CONV, lw=2, ms=5, label="solved to the minimum (FISTA + restart)")
    ax.axhline(a, color=EARLY, lw=2, ls="--", label="official: AdaGD stopped at 200 steps (λ = 11.31)")
    ax.axvline(OFFICIAL, color="#bbbbbb", lw=1, ls=":")
    ax.text(OFFICIAL, ax.get_ylim()[0], " official λ", color=TEXT2, fontsize=8, va="bottom")
    ax.set_title(title, color=TEXT, fontsize=10)
    ax.set_xlabel("λ  (μ = 16)", color=TEXT2)
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8)
axes[0].set_ylabel("mean PSNR (dB)", color=TEXT2)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.suptitle("Early stopping vs. a different λ: on Set12 no converged λ reaches the early-stopped result; "
             "on BSD68 a smaller λ ≈ 11.0 does", color=TEXT, fontsize=10.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.1, 1, 0.94))
fig.savefig(res / "diag_early_stop_vs_lambda/early_stop_vs_lambda.png", dpi=180)
print("saved")
