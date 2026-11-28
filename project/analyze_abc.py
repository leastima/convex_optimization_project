"""Step 3 analysis: paired per-image differences on BSD68 with bootstrap CIs.

Author: Xiaozhen Gan
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROTOCOL = json.loads((ROOT / "project/analysis_protocol.json").read_text())
COMPARISONS = [("B", "A", "B − A\nofficial λ,μ: minimum vs 200-step AdaGD"),
               ("C", "A", "C − A\nre-tuned λ*,μ*: minimum vs 200-step AdaGD"),
               ("C", "B", "C − B\nre-tuned vs official λ,μ (both at minimum)"),
               ("B_adagd", "B", "B′ − B\nAdaGD vs FISTA (both at minimum)")]
TEXT, TEXT2, GRID, DOT, MEAN = "#191919", "#666666", "#e6e6e6", "#257de0", "#191919"


def bootstrap_ci(diff, n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/explore/bsd68_abc")
    args = parser.parse_args()
    d = pd.read_csv(args.input / "per_image.csv")
    wide = d.pivot(index="image", columns="group", values="psnr_db")
    obj = d.pivot(index="image", columns="group", values="objective")
    its = d.pivot(index="image", columns="group", values="iterations")
    n_boot, seed = PROTOCOL["paired_bootstrap"]["resamples"], PROTOCOL["paired_bootstrap"]["seed"]
    thr = PROTOCOL["primary_psnr_effect_threshold_db"]

    summary = {"n_images": int(len(wide)), "mean_psnr_db": wide.mean().to_dict(),
               "mean_iterations": its.mean().to_dict(), "comparisons": []}
    rows = []
    for a, b, label in COMPARISONS:
        if a not in wide or b not in wide:
            continue
        diff = (wide[a] - wide[b]).to_numpy()
        lo, hi = bootstrap_ci(diff, n_boot, seed)
        entry = {"comparison": f"{a}-{b}", "mean_db": float(diff.mean()), "ci95_db": [float(lo), float(hi)],
                 "n_better": int((diff > 0).sum()), "n_worse": int((diff < 0).sum()),
                 "max_abs_db": float(np.abs(diff).max()),
                 "exceeds_threshold": bool(abs(diff.mean()) >= thr),
                 "ci_excludes_zero": bool(lo > 0 or hi < 0)}
        summary["comparisons"].append(entry)
        rows.append((label, diff, entry))
    # objective: is A (early stopped) really higher on the energy than B?
    if {"A", "B"} <= set(obj):
        rel = ((obj["A"] - obj["B"]) / obj["B"]).to_numpy()
        summary["A_minus_B_objective_relative"] = {"min": float(rel.min()), "median": float(np.median(rel)),
                                                   "n_A_higher": int((rel > 0).sum())}
    (args.input / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(11, 1.35 * len(rows) + 1.8))
    ax.axvspan(-thr, thr, color="#f0f0f0", zorder=0)
    ax.axvline(0, color="#9c9c9c", lw=1, zorder=1)
    rng = np.random.default_rng(0)
    for i, (label, diff, e) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.scatter(diff, y + rng.uniform(-0.18, 0.18, len(diff)), s=14, color=DOT, alpha=0.55,
                   edgecolor="white", linewidth=0.5, zorder=2)
        ax.plot(e["ci95_db"], [y - 0.32, y - 0.32], color=MEAN, lw=2, zorder=3)
        ax.plot([e["mean_db"]], [y - 0.32], "o", color=MEAN, ms=6, zorder=4)
        ax.text(0.99, y + 0.40, f"mean {e['mean_db']:+.4f} dB  [95% CI {e['ci95_db'][0]:+.4f}, {e['ci95_db'][1]:+.4f}]"
                f"   better on {e['n_better']}/{len(diff)}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5, color=TEXT)
    ax.set_xlabel("per-image PSNR difference (dB) · dots = 68 BSD68 images · black = mean with 95% bootstrap CI"
                  " · grey band = ±0.01 dB (training-seed noise)", color=TEXT2, fontsize=8)
    ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", colors=TEXT2, labelsize=8)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("Does solving the convex problem to its minimum change the result?  (BSD68, σ = 25, model t = 10)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.input / "paired_differences.png", dpi=180)
    print(f"saved {args.input / 'paired_differences.png'}")


if __name__ == "__main__":
    main()
