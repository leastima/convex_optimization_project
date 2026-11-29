"""Oracle regional lambda scans on development images; no fitted adaptive rule.

Each independent case varies one 64x64 feature-weight region, fixes the
surrounding weights to one, and reconstructs a 128x128 context. Score its
central 48x48 pixels. The label is a conditional grid optimum, not a jointly
optimal spatial field. Ground truth is used only for diagnostic scoring.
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
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
import torch

from compare_newton_cg import FrozenObjective, synchronize
from experiment_spatial_weights import SpatialObjective, solve
from explore_lambda_factors import FEATURES, guide_features
from iteration_sweep import ROOT


def batched_solve(objective, noisy, start, target=4e-6, maximum=2200):
    """Independent AdaGD step size and stopping test for each batch member."""
    x = start.clone()
    b = len(x)
    alpha = x.new_full((b, 1, 1, 1), 1e-5)
    theta = x.new_full(alpha.shape, float("inf"))
    prev_x = prev_g = None
    active = torch.ones_like(alpha, dtype=torch.bool)
    steps = torch.zeros(b, dtype=torch.long, device=x.device)
    norms = lambda z: z.flatten(1).norm(dim=1).reshape(b, 1, 1, 1)
    with torch.no_grad():
        for iteration in range(maximum+1):
            g = objective.gradient(x, noisy)
            active &= norms(g) > target*math.sqrt(x[0].numel())
            if not active.any().item() or iteration == maximum:
                break
            if prev_x is not None:
                local = .5*norms(x-prev_x)/(1e-10+norms(g-prev_g))
                nxt = torch.minimum(local, torch.sqrt(1+theta)*alpha)
                theta = torch.where(active, nxt/(alpha+1e-10), theta)
                alpha = torch.where(active, nxt, alpha)
                active &= alpha > 0
            prev_x, prev_g = x, g
            x = torch.where(active, x-alpha*g, x)
            steps += active.flatten().long()
    if not torch.isfinite(x).all():
        raise RuntimeError("Nonfinite batch iterate")
    return x.detach(), steps.cpu().tolist()


def weighted_cg(accelerator, weights, slopes, gradient):
    """Independent inexact Newton systems, accelerated in float32."""
    g = gradient.to(device=accelerator.device, dtype=torch.float32)
    a = weights.to(g)
    s = slopes.to(g)
    norm2 = lambda t: t.square().flatten(1).sum(1).reshape(-1, 1, 1, 1)
    residual = -g.clone()
    direction = residual.clone()
    solution = torch.zeros_like(g)
    squared = norm2(residual)
    initial = squared.clone()
    active = squared > 1e-24
    for _ in range(180):
        if not active.any().item():
            break
        product = direction+accelerator.lmbd*accelerator.mu*accelerator.adjoint(a*s*accelerator.forward(direction))
        denominator = (direction*product).flatten(1).sum(1).reshape(-1, 1, 1, 1)
        if (denominator[active] <= 0).any():
            raise RuntimeError("Nonpositive weighted Hessian CG curvature")
        alpha = torch.where(active, squared/denominator.clamp(min=1e-30), 0.)
        solution = solution+alpha*direction
        residual = residual-alpha*product
        nxt = norm2(residual)
        active &= nxt > .03**2*initial
        direction = torch.where(active, residual+nxt/squared.clamp(min=1e-30)*direction, 0.)
        squared = nxt
    return solution.cpu().double()


def values(base, x, noisy, weights):
    _, _, potential = base.spline(base.mu*base.forward(x), potential=True)
    return .5*(x-noisy).square().flatten(1).sum(1)+base.lmbd/base.mu*(weights*potential).flatten(1).sum(1)


def verify_and_refine(base, x, noisy, weights, accelerator):
    x, noisy, weights = [t.detach().cpu().double() for t in (x, noisy, weights)]
    objective = SpatialObjective(base, weights)
    with torch.no_grad():
        rms = objective.gradient(x, noisy).square().flatten(1).mean(1).sqrt()
    if rms.max() > 8e-6:
        # CPU float64 gradients/values control accuracy. GPU CG only proposes
        # a direction; independent double-precision Armijo tests accept it.
        with torch.no_grad():
            for _ in range(16):
                gradient = objective.gradient(x, noisy)
                rms = gradient.square().flatten(1).mean(1).sqrt()
                active = rms > 5e-7
                if not active.any():
                    break
                _, slopes, _ = base.spline(base.mu*base.forward(x), curvature=True)
                direction = weighted_cg(accelerator, weights, slopes, gradient)
                direction[~active] = 0
                directional = (gradient*direction).flatten(1).sum(1)
                if (directional[active] >= 0).any():
                    raise RuntimeError("Newton refinement is not a descent direction")
                before = values(base, x, noisy, weights)
                step = torch.ones(len(x), dtype=x.dtype)
                accepted = ~active
                for _ in range(24):
                    trial = x+step[:, None, None, None]*direction
                    after = values(base, trial, noisy, weights)
                    okay = after <= before+1e-4*step*directional+1e-14
                    accepted |= okay
                    if accepted.all():
                        break
                    step[~accepted] *= .5
                if not accepted.all():
                    break
                x = x+step[:, None, None, None]*direction
            rms = objective.gradient(x, noisy).square().flatten(1).mean(1).sqrt()
    for index in torch.where(rms > 8e-6)[0].tolist():
        variable = x[index:index+1].clone().requires_grad_(True)
        local = SpatialObjective(base, weights[index:index+1])
        opt = torch.optim.LBFGS([variable], max_iter=400, max_eval=600,
                              tolerance_grad=1e-10, tolerance_change=1e-14,
                              history_size=15, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            value = local.value_tensor(variable, noisy[index:index+1])
            value.backward()
            return value
        opt.step(closure)
        x[index:index+1] = variable.detach()
    with torch.no_grad():
        g = objective.gradient(x, noisy)
        rms = g.square().flatten(1).mean(1).sqrt()
    if rms.max() > 1e-5:
        raise RuntimeError(f"CPU reference residual too large: {rms.max()}")
    return x, rms.tolist(), g.flatten(1).norm(dim=1).tolist()


def crop(t, cy, cx, side):
    radius = side//2
    return t[..., cy-radius:cy+radius, cx-radius:cx+radius]


def inputs(names, seed):
    generator = torch.Generator().manual_seed(seed)
    result = []
    for path in sorted((ROOT/"official/training/data/images/BSD/Set12").glob("*.png")):
        a = np.asarray(Image.open(path))
        if a.ndim == 3:
            a = a[..., 0]
        clean = torch.from_numpy(np.float32(a/255.))[None, None]
        noisy = clean+25/255*torch.randn(clean.shape, generator=generator)
        if path.name in names:
            result.append((path.name, clean, noisy))
    if len(result) != len(names):
        raise RuntimeError("Requested development images missing")
    return result


def scan_case(snapshot, clean, noisy, guide, centers, args, context=128):
    base = FrozenObjective(snapshot, args.device, torch.float32)
    cpu = FrozenObjective(snapshot, "cpu", torch.float64)
    y = torch.cat([crop(noisy, cy, cx, context) for cy, cx in centers]).to(args.device)
    truth = torch.cat([crop(clean, cy, cx, 48) for cy, cx in centers]).double()
    start = torch.cat([crop(guide, cy, cx, context) for cy, cx in centers]).float().to(args.device)
    lo, hi = context//2-32, context//2+32
    score_lo, score_hi = context//2-24, context//2+24
    rows, uniform = [], None
    # Warm starts use adjacent strengths; no clean information enters solving.
    order = sorted(args.multipliers, key=lambda v: (v < 1, v if v >= 1 else -v))
    for multiplier in order:
        began = time.perf_counter()
        weights = torch.ones_like(y)
        weights[..., lo:hi, lo:hi] = multiplier
        solution, steps = batched_solve(SpatialObjective(base, weights), y, start,
                                        target=7e-6*max(1., multiplier/2), maximum=1300)
        verified, residuals, distance_bounds = verify_and_refine(cpu, solution, y, weights, base)
        scores = verified[..., score_lo:score_hi, score_lo:score_hi]
        errors = (scores-truth).flatten(1).norm(dim=1)
        mse = errors.square()/truth[0].numel()
        for index, (cy, cx) in enumerate(centers):
            # Since F is 1-strongly convex, ||x-x*|| <= ||grad F||.
            # Restricting this norm bound gives conservative score-MSE bounds.
            distance = distance_bounds[index]
            rows.append({"cy": cy, "cx": cx, "multiplier": multiplier,
                         "lambda_region": multiplier*cpu.lmbd, "mse": mse[index].item(),
                         "mse_lower": max(0., errors[index].item()-distance)**2/truth[0].numel(),
                         "mse_upper": (errors[index].item()+distance)**2/truth[0].numel(),
                         "gradient_rms": residuals[index], "iterations": steps[index],
                         "batch_seconds": time.perf_counter()-began, "context": context})
        start = verified.float().to(args.device)
        if multiplier == 1:
            uniform = verified
        print(json.dumps({"context": context, "multiplier": multiplier,
                          "max_rms": max(residuals), "seconds": time.perf_counter()-began}), flush=True)
        # Keep completed candidate scores even if a later candidate fails.
        pd.DataFrame(rows).to_csv(args.output/"latest_case_partial.csv", index=False)
    return rows, uniform


def select_labels(scans, features):
    keys = ["image", "seed", "cy", "cx", "context"]
    labels = []
    for identity, group in scans.groupby(keys):
        group = group.sort_values("multiplier")
        best = group.loc[group.mse.idxmin()]
        # Not a statistical confidence interval: near-optimal grid choices plus
        # conservative numerical uncertainty, allowing disconnected choices.
        possible = group[group.mse_lower <= group.mse_upper.min()*10**(.01/10)]
        baseline = group[group.multiplier == 1].iloc[0]
        labels.append({**dict(zip(keys, identity)), "best_multiplier": best.multiplier,
                       "best_lambda": best.lambda_region, "best_mse": best.mse,
                       "near_min_lambda": possible.lambda_region.min(),
                       "near_max_lambda": possible.lambda_region.max(),
                       "near_grid_choices": len(possible),
                       "boundary": best.multiplier in (group.multiplier.min(), group.multiplier.max()),
                       "oracle_gain_db": 10*math.log10(baseline.mse/best.mse)})
    return pd.DataFrame(labels).merge(features, on=["image", "seed", "cy", "cx"], validate="many_to_one")


def rank_correlation(x, y):
    x, y = pd.Series(x).rank(), pd.Series(y).rank()
    return float(x.corr(y)) if x.std() > 0 and y.std() > 0 else float("nan")


def plots(output, labels, lmbd):
    primary = labels[labels.context == 128]
    colors = dict(zip(sorted(primary.image.unique()), ["#2678b2", "#dd7c28", "#2f985c", "#955ba5"]))
    markers = dict(zip(sorted(primary.seed.unique()), ["o", "s", "D"]))
    handles = [Line2D([], [], color=color, marker="o", ls="", label=f"Image {name[:2]}") for name, color in colors.items()]
    handles += [Line2D([], [], color="gray", marker=marker, ls="", label=f"Noise seed {seed}") for seed, marker in markers.items()]
    correlations = []
    for feature, title in FEATURES.items():
        for (image_name, seed), g in primary.groupby(["image", "seed"]):
            correlations.append({"feature": feature, "image": image_name, "seed": seed,
                                 "spearman": rank_correlation(g[feature], g.best_lambda)})
    corr = pd.DataFrame(correlations)
    corr.to_csv(output/"within_case_correlations.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def panel(ax, feature, title):
        ax.errorbar(primary[feature], primary.best_lambda,
                    yerr=np.stack([primary.best_lambda-primary.near_min_lambda,
                                   primary.near_max_lambda-primary.best_lambda]).clip(min=0),
                    fmt="none", ecolor="0.7", alpha=.28, lw=.7, zorder=1)
        for (image_name, seed), g in primary.groupby(["image", "seed"]):
            ax.scatter(g[feature], g.best_lambda, c=colors[image_name], marker=markers[seed],
                       s=26, alpha=.75, edgecolors="white", linewidths=.3, zorder=2)
            bound = g[g.boundary]
            ax.scatter(bound[feature], bound.best_lambda, facecolors="none", edgecolors="black", s=70, lw=.8)
        ax.axhline(lmbd, color="gray", lw=.8, ls="--")
        low = primary.near_min_lambda.min()
        high = primary.near_max_lambda.max()
        span = max(high-low, .25*lmbd)
        visible_min, visible_max = max(0., low-.12*span), high+.12*span
        ticks = np.array([0, .25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 8])*lmbd
        ticks = ticks[(ticks >= visible_min) & (ticks <= visible_max)]
        ax.set_yticks(ticks, [f"{v:.2f}" for v in ticks])
        ax.set_ylim(visible_min, visible_max)
        ax.set(xlabel=title.replace(" (oracle diagnostic)", "")+" (regional mean)", ylabel="Best regional lambda on grid")
        values = corr[corr.feature == feature].spearman.dropna()
        total_cases = len(corr[corr.feature == feature])
        ax.set_title(f"{title}\nMedian within-image/noise rho = {values.median():+.2f}\n({len(values)}/{total_cases} cases have varying optima)", fontsize=10)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.locator_params(axis="x", nbins=5)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for ax, (feature, title) in zip(axes.flat, FEATURES.items()):
        panel(ax, feature, title)
        single, one = plt.subplots(figsize=(8, 6.2))
        panel(one, feature, title)
        single.legend(handles=handles, loc="lower center", ncol=3, fontsize=8)
        single.text(.5, .12, "Gray spans: near-optimal grid choices, not confidence intervals; black rings: search boundaries",
                    ha="center", fontsize=7)
        single.tight_layout(rect=(0, .14, 1, 1))
        single.savefig(output/f"scatter_{feature}.png", dpi=160)
        single.savefig(output/f"scatter_{feature}.pdf")
        plt.close(single)
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9)
    fig.suptitle("Conditional regional grid optima: surrounding weights fixed; clean-reference diagnostic only\n"
                 "Gray spans: within 0.01 dB + numerical bound (not confidence intervals); circles: grid boundaries", fontsize=11)
    fig.tight_layout(rect=(0, .055, 1, .925))
    fig.savefig(output/"all_factor_scatter.png", dpi=165)
    fig.savefig(output/"all_factor_scatter.pdf")
    plt.close(fig)
    return corr


def analyze(output):
    protocol = json.loads((output/"protocol.json").read_text())
    scans = pd.read_csv(output/"scans.csv")
    features = pd.read_csv(output/"features.csv")
    observable = [name for name in FEATURES if name != "guide_error_oracle"]
    matrices = [g[observable].corr(method="spearman") for _, g in features.groupby(["image", "seed"])]
    intercorrelations = sum(matrices)/len(matrices)
    intercorrelations.to_csv(output/"feature_intercorrelations.csv")
    labels = select_labels(scans, features)
    labels.to_csv(output/"regional_optima.csv", index=False)
    correlations = plots(output, labels, protocol["lambda"])
    p = labels[labels.context == 128]
    case_variation = p.groupby(["image", "seed"]).best_multiplier.nunique()
    paired = p.pivot(index=["image", "cy", "cx"], columns="seed", values="best_multiplier")
    seeds = paired.columns.tolist()
    context_checks = labels[labels.context != 128].merge(p, on=["image", "seed", "cy", "cx"], suffixes=("_large", "_main"))
    context_checks.to_csv(output/"context_checks.csv", index=False)
    summary = {**protocol, "completed": True, "regional_labels": len(p), "grid_solves": len(scans),
               "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "max_cpu_gradient_rms": scans.gradient_rms.max(),
               "boundary_labels": int(p.boundary.sum()),
               "constant_grid_optimum_cases": [{"image": name, "seed": int(seed)} for (name, seed), count in case_variation.items() if count == 1],
               "median_near_optimal_grid_choices": float(p.near_grid_choices.median()),
               "median_within_image_noise_correlations": correlations.groupby("feature").spearman.median().to_dict(),
               "per_case_correlations": correlations.astype(object).where(correlations.notna(), None).to_dict(orient="records"),
               "noise_repeat_spearman": rank_correlation(paired[seeds[0]], paired[seeds[1]]) if len(seeds) > 1 else None,
               "noise_repeat_exact_grid_agreement": float((paired[seeds[0]] == paired[seeds[1]]).mean()) if len(seeds) > 1 else None,
               "context_checks": context_checks.to_dict(orient="records"),
               "caveats": ["Conditional one-region grid optimum, not jointly optimal spatial weights",
                           "Cropped context; limited larger-context checks", "Four development images, two noises; regions not independent images",
                           "Correlated features; associations do not establish stage-one fitting defect",
                           "Oracle labels use ground truth; guide-error feature unavailable at inference",
                           "Gray spans are near-optimal grid alternatives, not statistical confidence intervals"]}
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({"completed": True, "labels": len(p), "correlations": summary["median_within_image_noise_correlations"],
                      "boundary_labels": summary["boundary_labels"], "repeat_rho": summary["noise_repeat_spearman"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--images", nargs="+", default=["01.png", "05.png", "09.png", "12.png"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[12345, 54321])
    parser.add_argument("--multipliers", nargs="+", type=float, default=[0, .0625, .125, .25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 8])
    parser.add_argument("--snapshot", type=Path, default=ROOT/"results/reconstruction_mechanism_verification/frozen_operator.pt")
    parser.add_argument("--output", type=Path, default=ROOT/"results/regional_lambda_scatter")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.analyze_only:
        analyze(args.output)
        return
    if 1 not in args.multipliers or min(args.multipliers) < 0:
        parser.error("Need nonnegative multipliers including 1")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/"protocol.json").exists():
        raise RuntimeError("Refusing to overwrite existing experiment")
    torch.set_num_threads(4)
    snapshot = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    protocol = {"images": args.images, "seeds": args.seeds, "sigma": 25, "mu": snapshot["mu"],
                "lambda": snapshot["lambda"], "multipliers": sorted(args.multipliers),
                "context": 128, "weight_region": 64, "score_region": 48, "centers": "3x3 regular grid, crop fully inside image",
                "definition": "Conditional regional MSE minimizer on prespecified grid; other region weights fixed to one",
                "guide": "Full-image uniform restoration after exactly 200 updates; no clean pixels used",
                "dataset": "Four Set12 development images; no BSD68 reads", "near_optimal_db": .01,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    all_scans, all_features = [], []
    for seed in args.seeds:
        for name, clean, noisy in inputs(args.images, seed):
            began = time.perf_counter()
            base = FrozenObjective(snapshot, args.device, torch.float32)
            y = noisy.to(args.device)
            with torch.no_grad():
                _, pilot, _ = solve(SpatialObjective(base, torch.ones_like(y)), y, y, 8e-6, 2200, True)
            if pilot is None:
                raise RuntimeError("Missing uniform 200-update guide")
            guide = pilot.cpu().double()
            fields = guide_features(guide, clean.double())
            cpu = FrozenObjective(snapshot, "cpu", torch.float64)
            with torch.no_grad():
                _, slopes, _ = cpu.spline(cpu.mu*cpu.forward(guide), curvature=True)
                fields["zero_slope_fraction"] = (slopes == 0).double().mean(1, keepdim=True)
            ys = np.linspace(64, clean.shape[-2]-64, 3).round().astype(int)
            xs = np.linspace(64, clean.shape[-1]-64, 3).round().astype(int)
            centers = [(int(cy), int(cx)) for cy in ys for cx in xs]
            identity = {"image": name, "seed": seed}
            for cy, cx in centers:
                all_features.append({**identity, "cy": cy, "cx": cx,
                                     **{k: crop(v, cy, cx, 48).mean().item() for k, v in fields.items()}})
            print(json.dumps({"starting": identity}), flush=True)
            rows, _ = scan_case(snapshot, clean, noisy, guide, centers, args)
            all_scans.extend([{**identity, **r} for r in rows])
            # Same central region, larger surrounding context, for each image
            # on the first noise; directly checks whether the grid optimum moves.
            if seed == args.seeds[0]:
                center = centers[4]
                check, _ = scan_case(snapshot, clean, noisy, guide, [center], args, context=160)
                all_scans.extend([{**identity, **r} for r in check])
            pd.DataFrame(all_scans).to_csv(args.output/"scans.csv", index=False)
            pd.DataFrame(all_features).to_csv(args.output/"features.csv", index=False)
            print(json.dumps({"finished": identity, "seconds": time.perf_counter()-began}), flush=True)
    analyze(args.output)


if __name__ == "__main__":
    main()
