"""Mechanism figure + spectral check of d = x_A - x_B (BSD68, diagnostic).

Author: Xiaozhen Gan

(a) |d| on a crop next to the clean crop: where does early stopping differ from the minimizer?
(b) Rayleigh quotients (curvature) of several directions, from results/explore/mechanism.
(c) Where A's advantage comes from: edge (10% of pixels) vs flat (50%) vs rest.
Spectral check: share of ||d||^2 at low spatial frequencies (|f| < 0.1 cycles/pixel), first 10 images.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "project"), str(ROOT / "official")]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from models import utils
import solver_check as sc
from iteration_sweep import load_inputs

DEVICE = "cpu"  # set from --device in main()
L0, M0 = 11.31370849898476, 16.0
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = ROOT / "results/explore/mechanism"


def low_freq_share(v, cutoff=0.1):
    F = np.abs(np.fft.fft2(v)) ** 2
    fy = np.fft.fftfreq(v.shape[0])[:, None]
    fx = np.fft.fftfreq(v.shape[1])[None, :]
    return float(F[np.sqrt(fx ** 2 + fy ** 2) < cutoff].sum() / F.sum())


def main():
    global DEVICE, OUT
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input", type=Path, default=OUT, help="output folder of mechanism_early_stop.py")
    args = parser.parse_args()
    DEVICE, OUT = args.device, args.input
    sc.TOL = 1e-7
    nothing = lambda *a: None
    model, inputs = load_inputs(DEVICE)
    tests = [r for r in inputs if r[0] == "test"][:10]
    spectral, keep = [], None
    with torch.no_grad():
        for i, (_, name, clean, noisy) in enumerate(tests):
            y = noisy.to(DEVICE)
            xa, _ = utils.AdaGD(y, model, lmbd=L0, mu=M0, max_iter=200, tol=1e-6)
            xb, _, _ = sc.solve("fista_restart", model, y, L0, M0, 3000, nothing)
            d = (xa - xb).cpu()[0, 0].double().numpy()
            n = (noisy - clean)[0, 0].double().numpy()
            spectral.append({"image": name, "low_freq_share_d": low_freq_share(d),
                             "low_freq_share_noise": low_freq_share(n),
                             "mean_d_over_rms_d": float(abs(d.mean()) / np.sqrt((d ** 2).mean()))})
            if i == 0:
                keep = (name, clean[0, 0].numpy(), d)
    sp = pd.DataFrame(spectral)
    sp.to_csv(OUT / "spectral_check.csv", index=False)
    spec = {"median_low_freq_share_d": float(sp.low_freq_share_d.median()),
            "median_low_freq_share_noise": float(sp.low_freq_share_noise.median()),
            "low_freq_definition": "|f| < 0.1 cycles/pixel (3.1% of the frequency plane)",
            "median_abs_mean_over_rms": float(sp.mean_d_over_rms_d.median())}
    (OUT / "spectral_check.json").write_text(json.dumps(spec, indent=2) + "\n")
    print("SPECTRAL " + json.dumps(spec), flush=True)

    summ = json.loads((OUT / "summary.json").read_text())
    q = summ["rayleigh_median"]
    name, clean, d = keep
    h, w = clean.shape
    r0, c0, size = h // 2 - 100, w // 2 - 100, 200

    fig = plt.figure(figsize=(12.5, 4.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.25, 1.2], wspace=0.4)
    ax = fig.add_subplot(gs[0]); ax.imshow(clean[r0:r0 + size, c0:c0 + size], cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"clean ({name}, crop)", fontsize=9, color=TEXT); ax.axis("off")
    ax = fig.add_subplot(gs[1])
    lim = np.percentile(np.abs(d), 99.5)
    ax.imshow(np.abs(d[r0:r0 + size, c0:c0 + size]), cmap="Blues", vmin=0, vmax=lim)
    ax.set_title("|x_A − x_B|: early stop − minimizer", fontsize=9, color=TEXT); ax.axis("off")

    ax = fig.add_subplot(gs[2])
    labels = ["x_A − x_B\n(early-stop gain)", "error of B\n(x_B − clean)", "noise\n(y − clean)",
              "removed\n(y − x_B)", "white noise\n(reference)"]
    vals = [q["q_d_A_minus_B"], q["q_error_B"], q["q_noise"], q["q_removed_y_minus_B"], q["q_white"]]
    colors = ["#f47230"] + ["#257de0"] * 4
    ax.barh(range(len(vals))[::-1], vals, color=colors, height=0.6)
    for yv, v in zip(range(len(vals))[::-1], vals):
        ax.text(v * 1.08, yv, f"{v:.2f}", va="center", fontsize=8, color=TEXT2)
    ax.set_xscale("log"); ax.set_xlim(0.8, summ["kappa"] * 1.5); ax.set_ylim(-1.1, len(vals) - 0.5)
    ax.axvline(1, color="#9c9c9c", lw=1, ls=":"); ax.axvline(summ["kappa"], color="#9c9c9c", lw=1, ls=":")
    ax.text(1.03, -0.75, "min 1", fontsize=7.5, color=TEXT2)
    ax.text(summ["kappa"] * 0.95, -0.75, f"max κ={summ['kappa']:.0f}", fontsize=7.5, color=TEXT2, ha="right")
    ax.set_yticks(range(len(vals))[::-1]); ax.set_yticklabels(labels, fontsize=7.5, color=TEXT)
    ax.set_title("curvature v'Hv / v'v (median, 68 images)", fontsize=9, color=TEXT)
    ax.tick_params(axis="x", labelsize=7.5, colors=TEXT2)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    ax = fig.add_subplot(gs[3])
    tot = summ["dSSE_sum_total"]
    parts = [("edges\n10% px", summ["dSSE_sum_edge"] / tot),
             ("flat\n50% px", summ["dSSE_sum_flat"] / tot),
             ("rest\n40% px", (tot - summ["dSSE_sum_edge"] - summ["dSSE_sum_flat"]) / tot)]
    ax.bar(range(3), [p[1] * 100 for p in parts], color=["#257de0", "#ec4647", "#9c9c9c"], width=0.6)
    for i, (_, v) in enumerate(parts):
        ax.text(i, v * 50, f"{v*100:+.0f}%", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set_xticks(range(3)); ax.set_xticklabels([p[0] for p in parts], fontsize=7.5, color=TEXT)
    ax.set_ylabel("share of A's total squared-error gain", fontsize=8, color=TEXT2)
    ax.set_title("where early stopping helps (BSD68)", fontsize=9, color=TEXT)
    ax.tick_params(axis="y", labelsize=7.5, colors=TEXT2)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    fig.suptitle("Why stopping at 200 steps beats the exact minimizer: the difference lives in directions the "
                 "regularizer barely curves (≈ 1), and pays off at edges", fontsize=10.5, color=TEXT, x=0.01, ha="left")
    fig.savefig(OUT / "mechanism.png", dpi=180, bbox_inches="tight")
    print("saved", flush=True)


if __name__ == "__main__":
    main()
