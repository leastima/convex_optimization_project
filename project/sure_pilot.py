"""Pilot: can SURE pick the spatial-weight strength and lambda per image, without clean images?

Author: Xiaozhen Gan

Pipeline for a candidate c = (rho, m), given a noisy image y:
  1. guide g = official AdaGD, 200 steps, uniform official (lambda, mu)  (= method A)
  2. nonnegative edge weights a = make_weights(g, rho)   (teammate's rule; rho = 0 -> a = 1)
  3. x_c(y) = argmin 0.5||x - y||^2 + (m*lambda/mu) * sum_k a * psi_k(mu W_k x)
     -> still strongly convex (nonnegative combination of convex ridge potentials);
        solved to the minimum with FISTA + restart (tol 1e-7, cap 3000).
Candidate "A" is the guide itself (official 200-step early stop).

Monte-Carlo SURE (Ramani et al. 2008), applied to the whole pipeline as a black box:
  SURE(c) = ||x_c(y) - y||^2/n - sigma^2 + 2 sigma^2/n * b'(x_c(y + eps b) - x_c(y))/eps
an unbiased estimate of the MSE ||x_c(y) - clean||^2/n that never uses the clean image.
Two eps values are recorded to check numerical stability. The clean image is used ONLY to
report the true MSE next to SURE.

Pilot data: Set12 01-05 with the official validation noise (development images; BSD68 is
kept untouched for a later test).
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "project"), str(ROOT / "official")]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models import utils
import solver_check as sc

L0, M0 = 11.31370849898476, 16.0
SIGMA = 25 / 255
RHOS = [0.0, 0.25, 0.5, 0.75]
MULTS = [0.9, 1.0, 1.1]
EPSILONS = [2e-3, 5e-3]


def make_weights(guide, rho):
    """Teammate's deterministic edge-weight rule (experiment_spatial_weights.make_weights)."""
    if rho == 0:
        return torch.ones_like(guide)
    g = guide.cpu().double()  # weights are computed on CPU in float64
    grid = torch.arange(-3, 4, device=g.device, dtype=g.dtype)
    gauss = torch.exp(-.5 * grid.square()); gauss /= gauss.sum()
    s = F.conv2d(F.pad(g, (3, 3, 0, 0), mode="reflect"), gauss[None, None, None, :])
    s = F.conv2d(F.pad(s, (0, 0, 3, 3), mode="reflect"), gauss[None, None, :, None])
    sobel = g.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None] / 8
    p = F.pad(s, (1, 1, 1, 1), mode="reflect")
    strength = (F.conv2d(p, sobel).square() + F.conv2d(p, sobel.transpose(-1, -2)).square()).sqrt()
    scale = float(np.quantile(strength.cpu().numpy(), .9))
    raw = 1 - rho * (strength / max(scale, 1e-12)).clamp(0, 1)
    return (raw / raw.mean()).to(device=guide.device, dtype=guide.dtype)


def weighted_grad(model, x, y, lmbd, mu, a):
    """Gradient of 0.5||x-y||^2 + (lmbd/mu) sum a*psi(mu W x): (x-y) + lmbd W'(a * sigma(W mu x))."""
    return (x - y) + lmbd * model.conv_layer.transpose(a * model.activation(model.conv_layer(mu * x)))


def fista_restart(model, y, lmbd, mu, a, x0, tol=1e-7, max_iter=3000):
    alpha = 1 / (1 + lmbd * mu * model.L.item() * a.max().item())  # Lipschitz bound with weights
    x, z, t = x0.clone(), x0.clone(), 1.0
    for k in range(1, max_iter + 1):
        x_old = x
        step = alpha * weighted_grad(model, z, y, lmbd, mu, a)
        x = z - step
        t_old, t = t, 0.5 * (1 + math.sqrt(1 + 4 * t * t))
        z = x + (t_old - 1) / t * (x - x_old)
        if torch.sum(step * (x - x_old)) > 0:  # adaptive restart
            t, x, z = 1.0, x_old.clone(), x_old.clone()
            continue
        if (torch.norm(x_old - x) / torch.norm(x_old)).item() < tol:
            break
    return x, k


def run_pipelines(model, y, warm=None):
    """All candidate outputs for one input y. warm: outputs at the unperturbed y (warm starts)."""
    with torch.no_grad():
        guide, _ = utils.AdaGD(y, model, lmbd=L0, mu=M0, max_iter=200, tol=1e-6)
        out, iters = {"A": guide}, {"A": 200}
        for rho in RHOS:
            a = make_weights(guide, rho)
            for m in MULTS:
                key = f"rho{rho}_m{m}"
                x0 = warm[key] if warm is not None else guide
                out[key], iters[key] = fista_restart(model, y, m * L0, M0, a, x0)
    return out, iters


def load_data(dataset, images, device, noise_seed=None):
    """(name, clean_cpu, noisy_cpu) triples. set12: official validation noise; bsd68: official test
    noise, or (noise_seed given) a fresh N(0, sigma^2) realization per image, seed noise_seed + index."""
    if dataset == "set12":
        torch.manual_seed(0)
        noise = torch.zeros((1, 1, 512, 512)).normal_()
        for name, clean in sc.load_set12(images):
            h, w = clean.shape[2:]
            yield name, clean, clean + SIGMA * noise[:, :, :h, :w]
    else:
        from iteration_sweep import load_inputs  # teammate's reproduction of the official test noise
        _, inputs = load_inputs(device)
        for i, (_, name, clean, noisy) in enumerate([r for r in inputs if r[0] == "test"][:images]):
            if noise_seed is not None:
                g = torch.Generator().manual_seed(noise_seed + i)
                noisy = clean + SIGMA * torch.randn(clean.shape, generator=g)
            yield name, clean, noisy


def main():
    global RHOS, MULTS, EPSILONS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset", choices=["set12", "bsd68"], default="set12")
    parser.add_argument("--images", nargs="+", default=[f"{i:02d}.png" for i in range(1, 6)],
                        help="set12 file names (ignored for bsd68)")
    parser.add_argument("--limit", type=int, default=68, help="bsd68: first N test images")
    parser.add_argument("--noise-seed", type=int, default=None,
                        help="bsd68: use a fresh noise realization instead of the official test noise")
    parser.add_argument("--rhos", nargs="+", type=float, default=RHOS)
    parser.add_argument("--mults", nargs="+", type=float, default=MULTS)
    parser.add_argument("--epsilons", nargs="+", type=float, default=EPSILONS)
    parser.add_argument("--output", type=Path, default=ROOT / "results/explore/sure_pilot")
    parser.add_argument("--resume", action="store_true", help="skip images already in scores.csv")
    parser.add_argument("--summarize-only", action="store_true", help="recompute summary from scores.csv")
    args = parser.parse_args()
    RHOS, MULTS, EPSILONS = args.rhos, args.mults, args.epsilons
    scores = args.output / "scores.csv"
    if args.summarize_only:
        return summarize(pd.read_csv(scores), args)
    if scores.exists() and not args.resume:
        raise RuntimeError(f"Refusing to overwrite an existing run: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rows = pd.read_csv(scores).to_dict("records") if scores.exists() else []
    done = {r["image"] for r in rows}

    model = sc.prepare_model(args.device)
    selection = args.images if args.dataset == "set12" else args.limit
    for idx, (name, clean, noisy) in enumerate(load_data(args.dataset, selection, args.device, args.noise_seed)):
        if name in done:
            continue
        tick = time.perf_counter()
        y = noisy.to(args.device)
        n = y.numel()
        b = torch.randn(y.shape, generator=torch.Generator().manual_seed(1000 + idx)).to(args.device)
        base, iters = run_pipelines(model, y)
        perturbed = {eps: run_pipelines(model, y + eps * b, warm=base)[0] for eps in EPSILONS}
        for key, x in base.items():
            row = {"image": name, "candidate": key, "iterations": iters[key],
                   "mse_true": ((x.cpu().double() - clean.double()) ** 2).mean().item()}
            fit = ((x - y) ** 2).sum().item() / n
            for eps in EPSILONS:
                div = (b * (perturbed[eps][key] - x)).sum().item() / eps
                row[f"div_eps{eps}"] = div / n
                row[f"sure_eps{eps}"] = fit - SIGMA ** 2 + 2 * SIGMA ** 2 * div / n
            row["psnr_true"] = -10 * math.log10(row["mse_true"])
            rows.append(row)
        pd.DataFrame(rows).to_csv(scores, index=False)
        print(f"{idx + 1} {name} done in {time.perf_counter() - tick:.0f}s", flush=True)

    summarize(pd.DataFrame(rows), args)


def paired_ci(diff, seed=20261126, resamples=10000):
    """Paired bootstrap 95% CI of the mean difference (same protocol as analyze_abc.py)."""
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), (resamples, len(diff)))].mean(axis=1)
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def summarize(d, args):
    e0 = f"sure_eps{EPSILONS[0]}"
    summary = []
    for name, g in d.groupby("image", sort=False):
        g = g.set_index("candidate")
        pick_sure, pick_oracle = g[e0].idxmin(), g.mse_true.idxmin()
        row = {"image": name, "A": g.psnr_true["A"],
               "teammate_fixed_rho0.5_m1.0": g.psnr_true["rho0.5_m1.0"],
               "sure_pick": pick_sure, "sure_pick_psnr": g.psnr_true[pick_sure],
               "oracle_pick": pick_oracle, "oracle_psnr": g.psnr_true[pick_oracle],
               "spearman_sure_vs_mse": g[e0].rank().corr(g.mse_true.rank()),
               "max_rel_sure_error": ((g[e0] - g.mse_true).abs() / g.mse_true).max()}
        if len(EPSILONS) > 1:
            row["sure_eps_disagreement"] = (g[e0] - g[f"sure_eps{EPSILONS[1]}"]).abs().max() / g.mse_true.mean()
        summary.append(row)
    s = pd.DataFrame(summary)
    s.to_csv(args.output / "summary.csv", index=False)
    print(s.to_string(index=False), flush=True)
    cols = ["A", "teammate_fixed_rho0.5_m1.0", "sure_pick_psnr", "oracle_psnr"]
    means = s[cols].mean().to_dict()
    comparisons = {}
    for base in ["A", "teammate_fixed_rho0.5_m1.0"]:
        diff = (s.sure_pick_psnr - s[base]).to_numpy()
        comparisons[f"sure_minus_{base}"] = {"mean_db": float(diff.mean()), "ci95": paired_ci(diff),
                                             "n_better": int((diff > 0.01).sum()), "n_worse": int((diff < -0.01).sum()),
                                             "n_images": len(diff)}
    print("MEANS " + json.dumps(means), flush=True)
    print("PAIRED " + json.dumps(comparisons), flush=True)
    print("PICKS " + json.dumps(s.sure_pick.value_counts().to_dict()), flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "dataset": args.dataset, "images": args.images if args.dataset == "set12" else f"first {args.limit} BSD68",
        "rhos": RHOS, "lambda_multipliers": MULTS, "epsilons": EPSILONS,
        "noise": "set12: official validation noise (seed 0 field); bsd68: iteration_sweep.load_inputs official test noise",
        "noise_seed": getattr(args, "noise_seed", None),
        "probe": "b ~ N(0,1), torch.Generator seed 1000+image_index, shared by all candidates",
        "selection": "per image, argmin SURE; the clean image is used only to report the true MSE",
        "solver": "FISTA+restart tol 1e-7 cap 3000, warm start from guide (perturbed: from unperturbed output)",
        "means_psnr": means, "paired": comparisons, "device": args.device, "torch": torch.__version__}, indent=2) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
