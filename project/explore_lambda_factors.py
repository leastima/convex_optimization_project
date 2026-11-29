"""Development-only local regularization sensitivity on four Set12 images.

Compute the derivative of reconstruction error with respect to fixed spatial
weights at a uniform optimum, accounting for the coupled image through H^-1.
Compare it to observable features without prescribing their desired signs.
This is a local diagnostic using clean references, not a deployable weight map
or an independently optimal lambda at each pixel. BSD68 is not read or scored.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as functional

from compare_newton_cg import FrozenObjective, conjugate_gradient
from experiment_spatial_weights import SpatialObjective, solve
from iteration_sweep import ROOT


FEATURES = {"gradient": "Guide gradient", "local_std": "Local contrast (std)",
            "highpass_rms": "High-frequency activity", "coherence": "Directional coherence",
            "zero_slope_fraction": "Zero-slope activation fraction",
            "guide_error_oracle": "Guide error (oracle diagnostic)"}


def psnr(x, clean):
    return -10*math.log10((x-clean).square().mean().item())


def refine(base, start, noisy, weights=None):
    if weights is None:
        weights = torch.ones_like(noisy)
    objective = SpatialObjective(base, weights)
    variable = start.detach().cpu().double().clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([variable], max_iter=100, max_eval=200,
                                  tolerance_grad=1e-10, tolerance_change=1e-14,
                                  history_size=20, line_search_fn="strong_wolfe")
    calls = 0
    def closure():
        nonlocal calls
        optimizer.zero_grad()
        value = objective.value_tensor(variable, noisy)
        value.backward()
        calls += 1
        return value
    optimizer.step(closure)
    x = variable.detach()
    with torch.no_grad():
        residual = objective.gradient(x, noisy).norm().item()/math.sqrt(x.numel())
    if residual > 1e-7:
        raise RuntimeError(f"Reference precision insufficient: {residual}")
    return x, {"reference_gradient_rms": residual, "refinement_calls": calls}


def average(x, size=7):
    return functional.avg_pool2d(functional.pad(x, (size//2,)*4, mode="reflect"), size, stride=1)


def guide_features(guide, clean):
    g = torch.arange(-3, 4, dtype=guide.dtype)
    g = torch.exp(-g.square()/2)
    g /= g.sum()
    smooth = functional.conv2d(functional.pad(guide, (3, 3, 0, 0), mode="reflect"), g[None, None, None, :])
    smooth = functional.conv2d(functional.pad(smooth, (0, 0, 3, 3), mode="reflect"), g[None, None, :, None])
    sobel = guide.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None]/8
    padded = functional.pad(smooth, (1, 1, 1, 1), mode="reflect")
    gx = functional.conv2d(padded, sobel)
    gy = functional.conv2d(padded, sobel.transpose(-1, -2))
    j11, j22, j12 = average(gx.square()), average(gy.square()), average(gx*gy)
    return {"gradient": (gx.square()+gy.square()).sqrt(),
            "local_std": (average(guide.square())-average(guide).square()).clamp(min=0).sqrt(),
            "highpass_rms": average((guide-smooth).square()).sqrt(),
            "coherence": ((j11-j22).square()+4*j12.square()).sqrt()/(j11+j22+1e-12),
            "guide_error_oracle": average((guide-clean).square()).sqrt()}


def bins(values, name):
    if name == "zero_slope_fraction":
        return np.minimum((values*5).astype(int), 4)
    # Exact within-image quintiles; continuous fields avoid quantile ties.
    order = np.argsort(values, kind="stable")
    labels = np.empty(len(values), dtype=int)
    labels[order] = np.minimum(np.arange(len(values))*5//len(values), 4)
    return labels


def sensitivity(base, x, noisy, clean, features):
    with torch.no_grad():
        _, _, _, slopes = base.gradient(x, noisy, state=True)
        error = x-clean
        vector, iterations, cg_residual = conjugate_gradient(base, -error, slopes, 1e-5, 200)
        true_residual = ((base.hvp(vector, slopes)-error).norm()/error.norm()).item()
        if true_residual > 2e-5:
            raise RuntimeError(f"Hessian solve inaccurate: {true_residual}")
        activation, _, _ = base.spline(base.mu*base.forward(x))
        # h_p = d(half SSE)/da_p, summed over channels sharing the same weight.
        hypergradient = -base.lmbd*(activation*base.forward(vector)).sum(dim=1, keepdim=True)
        valid = torch.ones_like(x, dtype=torch.bool)
        valid[..., :6, :] = False
        valid[..., -6:, :] = False
        valid[..., :, :6] = False
        valid[..., :, -6:] = False
        centered = hypergradient-hypergradient[valid].mean()
        mse = error.square().mean().item()
        # Positive score: strengthening here while redistributing from the
        # remaining interior is locally helpful. Divide the sum by N for dPSNR.
        preference = -20/(math.log(10)*mse)*centered
        features = {**features, "zero_slope_fraction": (slopes == 0).double().mean(dim=1, keepdim=True)}
        correlations, group_rows, group_labels = [], [], {}
        scores = preference[valid].numpy()
        for name, field in features.items():
            values = field[valid].numpy()
            rank_x = pd.Series(values).rank().to_numpy()
            rank_s = pd.Series(scores).rank().to_numpy()
            correlation = float(np.corrcoef(rank_x, rank_s)[0, 1]) if rank_x.std() > 0 else float("nan")
            correlations.append({"feature": name, "spearman_with_strength_preference": correlation})
            labels = bins(values, name)
            group_labels[name] = labels
            for group in sorted(set(labels)):
                mask = labels == group
                group_rows.append({"feature": name, "bin": int(group+1), "pixels": int(mask.sum()),
                                   "feature_mean": float(values[mask].mean()),
                                   "mean_strength_preference": float(scores[mask].mean()),
                                   "fraction_preferring_stronger": float((scores[mask] > 0).mean()),
                                   "dpsnr_d_epsilon": float(scores[mask].sum()/x.numel())})
        conditional = []
        for gradient_bin in range(5):
            for texture_bin in range(5):
                mask = ((group_labels["gradient"] == gradient_bin) &
                        (group_labels["highpass_rms"] == texture_bin))
                if mask.any():
                    conditional.append({"gradient_bin": gradient_bin+1, "highpass_bin": texture_bin+1,
                                        "pixels": int(mask.sum()), "mean_strength_preference": float(scores[mask].mean())})
        high = torch.zeros_like(valid)
        high[valid] = torch.from_numpy(group_labels["gradient"] == 4)
        direction = high.double()-high.sum().item()/valid.sum().item()*valid.double()
        assert abs(direction.sum().item()) < 1e-8
        global_derivative = -20/(math.log(10)*mse*x.numel())*hypergradient.sum().item()
    return correlations, group_rows, conditional, direction, preference, valid, {
        "cg_iterations": iterations, "cg_relative_residual": true_residual,
        "uniform_lambda_multiplier_psnr_derivative": global_derivative}


def verify_quadratic():
    identity = [(torch.ones(1, 1, 1, 1, dtype=torch.float64), (0, 0), (1, 1), 1)]
    snapshot = {"layers": identity, "coefficients": torch.tensor([[-2., -1., 0., 1., 2.]], dtype=torch.float64),
                "grid": 1., "lambda": 2., "mu": 3.}
    base = FrozenObjective(snapshot, "cpu", torch.float64)
    noisy = torch.linspace(.01, .1, 24, dtype=torch.float64).reshape(1, 1, 4, 6)
    clean = .6*noisy
    optimum = noisy/7
    error = optimum-clean
    with torch.no_grad():
        _, _, _, slopes = base.gradient(optimum, noisy, state=True)
        v, _, _ = conjugate_gradient(base, -error, slopes, 1e-10, 20)
        activation, _, _ = base.spline(base.mu*base.forward(optimum))
        calculated = -base.lmbd*(activation*base.forward(v)).sum(dim=1, keepdim=True)
        exact = error*(-6*noisy/49)
    assert torch.allclose(calculated, exact, atol=1e-15, rtol=1e-12)
    return {"known_quadratic_hypergradient_max_error": (calculated-exact).abs().max().item()}


def plot(output, groups, correlations):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    colors = {16.: "#3178a8", 20.: "#b6783d"}
    for ax, (feature, title) in zip(axes.flat, FEATURES.items()):
        subset = groups[groups.feature == feature]
        for mu, by_mu in subset.groupby("mu"):
            for _, per_image in by_mu.groupby("image"):
                ax.plot(per_image.bin, per_image.mean_strength_preference, color=colors.get(mu, "gray"), alpha=.18, lw=.8)
            means = by_mu.groupby("bin").mean_strength_preference.mean()
            ax.plot(means.index, means, "o-", color=colors.get(mu, "gray"), label=f"mu={mu:g}")
        ax.axhline(0, color="gray", ls="--", lw=.8)
        ax.set(title=title, xlabel="Feature group: low to high", ylabel="Local strength preference")
    axes[0, 0].legend()
    fig.suptitle("Development diagnostic: positive favors stronger regularization, negative weaker; faint lines = images", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(output/"factor_group_preferences.png", dpi=165)
    plt.close(fig)
    table = correlations.groupby(["feature", "mu"]).spearman_with_strength_preference.median().unstack()
    table = table.reindex(FEATURES)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    shown = ax.imshow(table, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set(xticks=range(len(table.columns)), xticklabels=[f"mu={mu:g}" for mu in table.columns],
           yticks=range(len(table)), yticklabels=[FEATURES[name] for name in table.index])
    for row in range(len(table)):
        for col in range(len(table.columns)):
            ax.text(col, row, f"{table.iloc[row, col]:+.2f}", ha="center", va="center")
    ax.set_title("Median within-image Spearman correlation\nPositive: larger feature favors stronger regularization")
    fig.colorbar(shown, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(output/"factor_correlations.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--images", nargs="+", default=["01.png", "05.png", "09.png", "12.png"])
    parser.add_argument("--mus", nargs="+", type=float, default=[16., 20.])
    parser.add_argument("--snapshot", type=Path, default=ROOT/"results/reconstruction_mechanism_verification/frozen_operator.pt")
    parser.add_argument("--output", type=Path, default=ROOT/"results/lambda_factor_exploration")
    args = parser.parse_args()
    if args.mus[0] != 16. or min(args.mus) <= 0:
        parser.error("First mu must be 16 to supply the common guide; scales must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/"protocol.json").exists():
        raise RuntimeError("Refusing to overwrite a factor exploration")
    torch.set_num_threads(4)
    snapshot = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    protocol = {"purpose": "Development-only screening, not final testing or independent per-pixel optimal lambdas",
                "images": args.images, "dataset": "Set12 only; BSD68 is not read", "noise_sigma": 25,
                "noise_protocol": "Independent validation generator seed12345, identical to our spatial-weight pilot",
                "mus": args.mus, "lambda": snapshot["lambda"], "common_guide": "Uniform mu16 at 200 updates, fixed across mu comparisons",
                "features": FEATURES, "reference_target_rms": 1e-7,
                "sensitivity": "H v = x*-clean; h_p=-lambda sum_c sigma(mu W x*)_cp (Wv)_cp; center h over interior for mean-preserving weight redistribution",
                "interpretation": "Local first-order preference only; features correlated; clean reference used to measure sensitivity, never a proposed deployable weight input",
                "curve_aggregation": "Per-image groups then equal-image averaging; saturation uses fixed fraction bins, others within-image quintiles",
                "excluded_border": 6, "snapshot": str(args.snapshot),
                "math_checks": verify_quadratic(), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    generator = torch.Generator().manual_seed(12345)
    images = []
    for path in sorted((ROOT/"official/training/data/images/BSD/Set12").glob("*.png")):
        values = np.asarray(Image.open(path))
        if values.ndim == 3:
            values = values[:, :, 0]
        clean = torch.from_numpy(np.float32(values/255.))[None, None]
        noisy = clean+25/255*torch.randn(clean.shape, generator=generator)
        if path.name in args.images:
            images.append((path.name, clean.double(), noisy.double()))
    if len(images) != len(args.images):
        raise RuntimeError("Missing requested Set12 image")
    all_groups, all_correlations, all_conditional, points, checks = [], [], [], [], []
    solver_args = argparse.Namespace()
    for name, clean, noisy in images:
        guide, previous = None, None
        for mu in args.mus:
            began = time.perf_counter()
            configuration = {**snapshot, "mu": mu}
            base = FrozenObjective(configuration, args.device, torch.float32)
            reference = FrozenObjective(configuration, "cpu", torch.float64)
            y = noisy.float().to(args.device)
            start = y if previous is None else previous.float().to(args.device)
            with torch.no_grad():
                preliminary, pilot, timing = solve(SpatialObjective(base, torch.ones_like(y)), y, start, 9e-6, 2000, guide is None)
            x, precision = refine(reference, preliminary, noisy)
            previous = x
            if guide is None:
                guide = pilot.cpu().double()
            features = guide_features(guide, clean)
            correlations, groups, conditional, direction, preference, valid, cg = sensitivity(reference, x, noisy, clean, features)
            identity = {"image": name, "mu": mu}
            all_correlations.extend([{**identity, **row} for row in correlations])
            all_groups.extend([{**identity, **row} for row in groups])
            all_conditional.extend([{**identity, **row} for row in conditional])
            points.append({**identity, "psnr_db": psnr(x, clean), **precision, **cg, "seconds": time.perf_counter()-began})
            if name == args.images[0]:
                activation, _, _ = reference.spline(reference.mu*reference.forward(x))
                # Recompute h.d from the preference map; centering vanishes as d sums to zero.
                predicted = (preference*direction).sum().item()/x.numel()
                for epsilon in [-.02, .02]:
                    weights_cpu = 1+epsilon*direction
                    assert weights_cpu.min().item() > 0 and abs(weights_cpu.mean().item()-1.) < 1e-12
                    with torch.no_grad():
                        z, _, _ = solve(SpatialObjective(base, weights_cpu.float().to(args.device)), y,
                                        x.float().to(args.device), 9e-6, 2000)
                    z, p = refine(reference, z, noisy, weights_cpu)
                    observed = psnr(z, clean)-psnr(x, clean)
                    checks.append({**identity, "epsilon": epsilon, "predicted_psnr_change_db": epsilon*predicted,
                                   "observed_psnr_change_db": observed, **p})
                np.savez_compressed(args.output/f"diagnostic_{Path(name).stem}_mu{mu:g}.npz",
                                    clean=clean.numpy(), guide=guide.numpy(), solution=x.numpy(),
                                    preference=preference.numpy(), **{key: value.numpy() for key, value in features.items()})
            for filename, rows in [("group_preferences.csv", all_groups), ("feature_correlations.csv", all_correlations),
                                   ("conditional_preferences.csv", all_conditional), ("reference_points.csv", points),
                                   ("finite_weight_checks.csv", checks)]:
                pd.DataFrame(rows).to_csv(args.output/filename, index=False)
            print(json.dumps({"completed": identity, "psnr": points[-1]["psnr_db"], **precision, **cg,
                              "seconds": time.perf_counter()-began}), flush=True)
    groups, correlations = pd.DataFrame(all_groups), pd.DataFrame(all_correlations)
    plot(args.output, groups, correlations)
    summary = {**protocol, "completed": True, "reference_points": points, "finite_weight_checks": checks,
               "median_feature_correlations": correlations.groupby(["feature", "mu"]).spearman_with_strength_preference.median().unstack().to_dict(),
               "caveats": ["Only four development images and one fixed noise draw", "Association does not identify independent causal factors",
                           "First-order infinitesimal preferences do not specify finite optimal weights", "Clean-reference sensitivities are diagnostic targets, not test-time observations"]}
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print("LAMBDA_FACTOR_EXPLORATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
