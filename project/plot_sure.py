"""Figures for the SURE-tuned spatially weighted CRR-NN (BSD68, sigma = 25).

Author: Xiaozhen Gan

Figure 1 (sure_results.png), from results/explore/sure_bsd68/{scores,summary}.csv:
  (a) per-image PSNR gain of the SURE pick over the official 200-step result (A), sorted
  (b) same, over the teammate's fixed rule (rho = 0.5, lambda x 1.0)
  (c) SURE estimate vs true MSE for every (image, candidate)
Figure 2 (sure_example.png): recomputes one image (the median-gain image by default) on the
chosen device: clean / noisy / A / SURE pick crops and the edge-weight map.
"""
import argparse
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

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"


def bootstrap_ci(diff, seed=20261126, resamples=10000):
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), (resamples, len(diff)))].mean(axis=1)
    return np.percentile(boot, [2.5, 97.5])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(labelsize=7.5, colors=TEXT2)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def gain_panel(ax, diff, color, title, label):
    order = np.sort(diff)[::-1]
    ax.bar(np.arange(len(order)), order, width=0.8, color=color, linewidth=0)
    ax.axhline(0, color=GRAY, lw=1)
    lo, hi = bootstrap_ci(diff)
    ax.axhline(diff.mean(), color=TEXT, lw=1, ls="--")
    better, worse = int((diff > 0.01).sum()), int((diff < -0.01).sum())
    ax.text(0.97, 0.95, f"mean {diff.mean():+.3f} dB\n95% CI [{lo:+.3f}, {hi:+.3f}]\n"
            f"{better} better / {worse} worse (>0.01 dB)", ha="right", va="top", fontsize=7.5, color=TEXT,
            transform=ax.transAxes)
    ax.text(len(order) * 0.5, diff.mean(), "mean", fontsize=7, color=TEXT2, va="bottom")
    ax.set_xlim(-1, len(order))
    ax.set_xticks([])
    ax.set_xlabel(f"{len(order)} BSD68 images, sorted", fontsize=8, color=TEXT2)
    ax.set_ylabel(label, fontsize=8, color=TEXT2)
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    style(ax)


def figure_results(run, out):
    d = pd.read_csv(run / "scores.csv")
    s = pd.read_csv(run / "summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.2, 1.2, 1], "wspace": 0.32})
    gain_panel(axes[0], (s.sure_pick_psnr - s.A).to_numpy(), BLUE,
               "(a) SURE pick vs official 200-step CRR-NN", "PSNR gain (dB)")
    gain_panel(axes[1], (s.sure_pick_psnr - s["teammate_fixed_rho0.5_m1.0"]).to_numpy(), BLUE,
               "(b) SURE pick vs fixed rule (ρ=0.5, λ×1)", "PSNR gain (dB)")
    ax = axes[2]
    e = d["sure_eps0.002"] * 1e3
    t = d.mse_true * 1e3
    ax.scatter(t, e, s=8, color=BLUE, alpha=0.45, linewidths=0)
    lim = [min(t.min(), e.min()) * 0.95, max(t.max(), e.max()) * 1.05]
    ax.plot(lim, lim, color=GRAY, lw=1, ls=":")
    ax.text(lim[1] * 0.75, lim[1] * 0.55, "y = x", fontsize=7.5, color=TEXT2, ha="left")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ticks = [v for v in [0.5, 1, 2, 4, 8] if lim[0] <= v <= lim[1]]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("true MSE (×10⁻³, uses clean image)", fontsize=8, color=TEXT2)
    ax.set_ylabel("SURE estimate (×10⁻³, noisy image only)", fontsize=8, color=TEXT2)
    rho = s.spearman_sure_vs_mse
    ax.set_title(f"(c) SURE tracks the true error ({len(d)} points)\nrank corr. per image: median {rho.median():.3f}"
                 f"\nSURE picks the true best in {(s.sure_pick == s.oracle_pick).sum()}/{len(s)} images",
                 fontsize=9, color=TEXT, loc="left")
    style(ax); ax.grid(True, axis="x", color=GRID, lw=0.6)
    fig.suptitle("SURE-tuned spatially weighted CRR-NN on BSD68 (σ = 25): parameters chosen per image without "
                 "clean data", fontsize=10.5, color=TEXT, x=0.01, ha="left", y=1.03)
    fig.savefig(out / "sure_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_example(run, out, device, image=None):
    import sure_pilot as sp
    import solver_check as sc
    from models import utils
    s = pd.read_csv(run / "summary.csv")
    gain = s.sure_pick_psnr - s.A
    row = s.iloc[(gain - gain.median()).abs().argmin()] if image is None else s.set_index("image").loc[image].reset_index()
    name, pick = row["image"], row["sure_pick"]
    rho, mult = float(pick.split("_m")[0][3:]), float(pick.split("_m")[1])
    model = sc.prepare_model(device)
    data = {n: (c, y) for n, c, y in sp.load_data("bsd68", 68, device)}
    clean, noisy = data[name]
    y = noisy.to(device)
    with torch.no_grad():
        xa, _ = utils.AdaGD(y, model, lmbd=sp.L0, mu=sp.M0, max_iter=200, tol=1e-6)
        a = sp.make_weights(xa, rho)
        xs, _ = sp.fista_restart(model, y, mult * sp.L0, sp.M0, a, xa)
    psnr = lambda x: -10 * np.log10(((x.cpu().double() - clean.double()) ** 2).mean().item())
    h, w = clean.shape[2:]
    size = min(h, w, 200)
    r0, c0 = (h - size) // 2, (w - size) // 2
    crop = lambda v: v.detach().cpu()[0, 0, r0:r0 + size, c0:c0 + size].numpy()
    panels = [("clean", clean, None), (f"noisy  {psnr(noisy):.2f} dB", noisy, None),
              (f"official 200-step  {psnr(xa):.2f} dB", xa, None),
              (f"SURE pick (ρ={rho:g}, λ×{mult:g})  {psnr(xs):.2f} dB", xs, None),
              ("weight map a (dark = less smoothing)", a, "w")]
    # zoom window: the zs x zs patch (inside the crop) where the SURE pick reduces squared error most
    zs = 56
    ea, es = crop(xa) - crop(clean), crop(xs) - crop(clean)
    gain_map = torch.from_numpy(ea ** 2 - es ** 2)[None, None].double()
    box = torch.nn.functional.avg_pool2d(gain_map, zs, stride=4)[0, 0]
    zr, zc = np.unravel_index(int(box.argmax()), box.shape)
    zr, zc = zr * 4, zc * 4
    zoom = lambda v: crop(v)[zr:zr + zs, zc:zc + zs]
    zpsnr = lambda v: -10 * np.log10(((zoom(v).astype(np.float64) - zoom(clean)) ** 2).mean())

    fig, axes = plt.subplots(2, 5, figsize=(14, 6.6))
    fig.subplots_adjust(left=0.01, right=0.97, top=0.9, hspace=0.18, wspace=0.08)
    for ax, (title, v, kind) in zip(axes[0], panels):
        if kind == "w":
            im = ax.imshow(crop(v), cmap="Blues_r", vmin=0, vmax=float(v.max()))
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=7, colors=TEXT2); cb.outline.set_visible(False)
        else:
            ax.imshow(crop(v), cmap="gray", vmin=0, vmax=1)
        ax.add_patch(plt.Rectangle((zc - 0.5, zr - 0.5), zs, zs, fill=False, ec=ORANGE, lw=1.5))
        ax.set_title(title, fontsize=8.5, color=TEXT)
        ax.axis("off")
    zoom_panels = [("zoom: clean", clean), (f"zoom: noisy  {zpsnr(noisy):.2f} dB", noisy),
                   (f"zoom: official 200-step  {zpsnr(xa):.2f} dB", xa),
                   (f"zoom: SURE pick  {zpsnr(xs):.2f} dB", xs)]
    for ax, (title, v) in zip(axes[1], zoom_panels):
        ax.imshow(zoom(v), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=8.5, color=TEXT)
        ax.axis("off")
    ax = axes[1, 4]
    diff = np.abs(ea) - np.abs(es)
    zd = diff[zr:zr + zs, zc:zc + zs]
    lim = float(np.percentile(np.abs(zd), 99))
    im = ax.imshow(zd, cmap="RdBu", vmin=-lim, vmax=lim, interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7, colors=TEXT2); cb.outline.set_visible(False)
    ax.set_title("|err official| − |err SURE|\n(blue = SURE closer to clean)", fontsize=8.5, color=TEXT)
    ax.axis("off")
    fig.suptitle(f"{name} (median-gain image; top: central {size}×{size} crop, bottom: {zs}×{zs} zoom where SURE gains most, orange "
                 f"box)", fontsize=10, color=TEXT, x=0.01, ha="left", y=0.98)
    fig.savefig(out / "sure_example.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"example {name}: A {psnr(xa):.4f}  SURE pick {pick} {psnr(xs):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "results/explore/sure_bsd68")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image", default=None, help="example image (default: median gain)")
    args = parser.parse_args()
    figure_results(args.run, args.run)
    figure_example(args.run, args.run, args.device, args.image)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
