"""Pilot fixed spatial regularization: clean oracle vs observable pilot guide.

Select nonzero weight strength on Set12, freeze choices before scoring the
first 12 lexicographic BSD68 images. Also select a uniform lambda control.
All weights are nonnegative, normalized to mean one, and frozen per solve.
No model retraining or test-set parameter selection is performed.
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
import torch
import torch.nn.functional as functional

from compare_newton_cg import FrozenObjective, synchronize
from iteration_sweep import ROOT, StableObjective, load_inputs


class SpatialObjective:
    def __init__(self, base, weights, lambda_multiplier=1.):
        self.base = base
        self.weights = weights.detach().clone()
        self.lmbd, self.mu = base.lmbd*lambda_multiplier, base.mu
        assert self.weights.min().item() >= 0
        assert not self.weights.requires_grad

    def gradient(self, x, noisy):
        response = self.base.mu*self.base.forward(x)
        activation, _, _ = self.base.spline(response)
        return x-noisy+self.lmbd*self.base.adjoint(self.weights*activation)

    def regularizer(self, scaled_x):
        _, _, potential = self.base.spline(self.base.forward(scaled_x), potential=True)
        return (self.weights*potential).sum()

    def value_tensor(self, x, noisy):
        return .5*(x-noisy).square().sum()+self.lmbd/self.mu*self.regularizer(self.mu*x)


def make_weights(guide, rho):
    # Same deterministic rule for both oracle and observable guides.
    grid = torch.arange(-3, 4, device=guide.device, dtype=guide.dtype)
    gaussian = torch.exp(-.5*grid.square())
    gaussian /= gaussian.sum()
    smooth = functional.conv2d(functional.pad(guide, (3, 3, 0, 0), mode="reflect"), gaussian[None, None, None, :])
    smooth = functional.conv2d(functional.pad(smooth, (0, 0, 3, 3), mode="reflect"), gaussian[None, None, :, None])
    sobel = guide.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None]/8
    padded = functional.pad(smooth, (1, 1, 1, 1), mode="reflect")
    gx = functional.conv2d(padded, sobel)
    gy = functional.conv2d(padded, sobel.transpose(-1, -2))
    strength = (gx.square()+gy.square()).sqrt()
    # Quantile is measured on CPU for identical backend-independent definition.
    scale = float(np.quantile(strength.detach().cpu().double().numpy(), .9))
    edge = (strength/max(scale, 1e-12)).clamp(0, 1)
    raw = 1-rho*edge
    weights = (raw/raw.mean()).detach()
    return weights, {"weight_min": weights.min().item(), "weight_max": weights.max().item(),
                     "weight_mean": weights.mean().item(), "weight_std": weights.std().item(),
                     "guide_edge_q90": scale}


def solve(objective, noisy, start, target, max_iter, capture_200=False):
    x = start.detach().clone()
    previous_x, previous_gradient = None, None
    alpha, theta = 1e-5, float("inf")
    pilot = None
    reason = "iteration_limit"
    synchronize(str(noisy.device))
    began = time.perf_counter()
    for iteration in range(max_iter+1):
        gradient = objective.gradient(x, noisy)
        residual = gradient.norm().item()/math.sqrt(x.numel())
        if iteration == 200:
            pilot = x.detach().clone()
        can_stop = not capture_200 or iteration >= 200
        if residual <= target and can_stop:
            reason = "accuracy_reached"
            break
        if iteration == max_iter:
            break
        if previous_x is not None:
            local = ((x-previous_x).norm()/(1e-10+(gradient-previous_gradient).norm())).item()/2
            next_alpha = min(local, math.sqrt(1+theta)*alpha)
            theta = next_alpha/(alpha+1e-10)
            alpha = next_alpha
        previous_x, previous_gradient = x, gradient
        x = x-alpha*gradient
        if alpha == 0:
            reason = "zero_step"
            if capture_200 and pilot is None:
                pilot = x.detach().clone()
            break
    synchronize(str(noisy.device))
    if not torch.isfinite(x).all():
        raise RuntimeError("Nonfinite reconstruction")
    return x.detach(), pilot, {"iterations": iteration, "solver_gradient_rms": residual,
                              "solver_reason": reason, "solve_seconds": time.perf_counter()-began}


def verify_math(snapshot):
    # Independent scalar-potential differentiation checks placement of weights
    # before the adjoint, including the lambda/mu chain-rule factors.
    base = FrozenObjective(snapshot, "cpu", torch.float64)
    generator = torch.Generator().manual_seed(20261129)
    x = .3+.1*torch.randn((1, 1, 24, 24), generator=generator, dtype=torch.float64)
    noisy = x+.1*torch.randn(x.shape, generator=generator, dtype=torch.float64)
    weights = .5+torch.rand(x.shape, generator=generator, dtype=torch.float64)
    objective = SpatialObjective(base, weights)
    variable = x.clone().requires_grad_(True)
    value = objective.value_tensor(variable, noisy)
    automatic, = torch.autograd.grad(value, variable)
    explicit = objective.gradient(x, noisy)
    relative = ((automatic-explicit).norm()/automatic.norm()).item()
    assert relative < 1e-10, relative
    uniform = SpatialObjective(base, torch.ones_like(x))
    assert torch.equal(uniform.gradient(x, noisy), base.gradient(x, noisy))
    assert abs(uniform.value_tensor(x, noisy).item()-base.value(x, noisy)) < 1e-10
    y = x+.1*torch.randn(x.shape, generator=generator, dtype=torch.float64)
    for fraction in [.2, .5, .8]:
        gap = (objective.value_tensor(fraction*x+(1-fraction)*y, noisy)
               -fraction*objective.value_tensor(x, noisy)-(1-fraction)*objective.value_tensor(y, noisy)).item()
        assert gap <= 1e-9, gap
    return {"weighted_gradient_relative_error": relative, "ones_matches_uniform": True,
            "sampled_convexity_checks": True}


def score_and_verify(base_cpu, solution, noisy, clean, weights, multiplier, metadata):
    x, y, truth, a = [item.detach().cpu().double() for item in [solution, noisy, clean, weights]]
    objective = SpatialObjective(base_cpu, a, multiplier)
    with torch.no_grad():
        gradient_rms = objective.gradient(x, y).norm().item()/math.sqrt(x.numel())
        psnr = -10*math.log10((x-truth).square().mean().item())
    metadata = {**metadata, "float64_gradient_rms": gradient_rms, "psnr_db": psnr}
    if gradient_rms > 1e-5:
        # Rare numerical failure: refine the same objective, without truth.
        variable = x.clone().requires_grad_(True)
        optimizer = torch.optim.LBFGS([variable], max_iter=60, tolerance_grad=1e-9,
                                      tolerance_change=1e-13, line_search_fn="strong_wolfe")
        def closure():
            optimizer.zero_grad()
            value = objective.value_tensor(variable, y)
            value.backward()
            return value
        optimizer.step(closure)
        x = variable.detach()
        with torch.no_grad():
            gradient_rms = objective.gradient(x, y).norm().item()/math.sqrt(x.numel())
            psnr = -10*math.log10((x-truth).square().mean().item())
        metadata.update({"cpu_refinement": True, "float64_gradient_rms": gradient_rms, "psnr_db": psnr})
    else:
        metadata["cpu_refinement"] = False
    if gradient_rms > 1e-5:
        raise RuntimeError(f"Accuracy target not met: {gradient_rms}")
    metadata["accuracy_verified"] = True
    return metadata, x


def evaluate_image(base, base_cpu, clean_cpu, noisy_cpu, candidates, args, save=None):
    clean, noisy = clean_cpu.to(args.device), noisy_cpu.to(args.device)
    weights_one = torch.ones_like(noisy)
    base_objective = SpatialObjective(base, weights_one)
    with torch.no_grad():
        solution, pilot, timing = solve(base_objective, noisy, noisy, args.target, args.max_iter, True)
    if pilot is None:
        raise RuntimeError("Uniform run did not produce the prespecified 200-step guide")
    baseline, baseline_solution = score_and_verify(base_cpu, solution, noisy, clean, weights_one, 1., timing)
    baseline["uniform_200_psnr_db"] = -10*math.log10((pilot.cpu().double()-clean_cpu.double()).square().mean().item())
    records = [{"method": "uniform_original", "rho": 0., "lambda_multiplier": 1., **baseline}]
    warm = baseline_solution.float().to(args.device)
    if save is not None:
        save.update({"clean": clean_cpu.numpy(), "noisy": noisy_cpu.numpy(),
                     "uniform_original": baseline_solution.numpy(), "pilot": pilot.cpu().numpy()})
    for method, rho, multiplier in candidates:
        if method == "uniform_lambda":
            if multiplier == 1.:
                records.append({"method": method, "rho": 0., "lambda_multiplier": 1., **baseline})
                continue
            weights, weight_info = weights_one, {}
        else:
            # Only the oracle arm sees clean pixels when constructing weights.
            guide = clean_cpu if method == "oracle_clean" else pilot.cpu()
            weights_cpu, weight_info = make_weights(guide.double(), rho)
            weights = weights_cpu.float().to(args.device)
            if abs(weights.mean().item()-1.) > 1e-5:
                raise RuntimeError("Weight normalization failed")
        objective = SpatialObjective(base, weights, multiplier)
        with torch.no_grad():
            result, _, timing = solve(objective, noisy, warm, args.target, args.max_iter)
        metrics, verified_solution = score_and_verify(base_cpu, result, noisy, clean, weights, multiplier, timing)
        records.append({"method": method, "rho": rho, "lambda_multiplier": multiplier,
                        **weight_info, **metrics})
        if save is not None:
            save[method] = verified_solution.numpy()
            if method != "uniform_lambda":
                save[f"weights_{method}"] = weights.cpu().numpy()
    return records


def plot_results(output, frame):
    table = frame.pivot(index="image", columns="method", values="psnr_db").sort_index()
    table["uniform_200"] = frame[frame.method == "uniform_original"].set_index("image").uniform_200_psnr_db
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(11, 4.5))
    positions = np.arange(len(table))
    styles = [("oracle_clean", -.3, "#b27840", "Clean guide (oracle)"),
              ("pilot_denoised", -.1, "#3178a8", "200-step denoised guide"),
              ("uniform_lambda", .1, "#828282", "Validation-tuned uniform lambda"),
              ("uniform_200", .3, "#b7b7b7", "Uniform stopped at 200 (guide)")]
    for method, offset, color, label in styles:
        ax.bar(positions+offset, table[method]-table.uniform_original, width=.19, color=color, label=label)
    ax.axhline(0, color="black", lw=.8)
    ax.set(xticks=positions, xticklabels=[name.replace("test", "").replace(".png", "") for name in table.index],
           xlabel="BSD68 image (prespecified lexicographic subset)", ylabel="PSNR change vs original uniform (dB)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output/"test_psnr_changes.png", dpi=170)
    plt.close(fig)
    a = np.load(output/"example_test001.npz")
    weights = [a["weights_oracle_clean"].squeeze(), a["weights_pilot_denoised"].squeeze()]
    low, high = min(x.min() for x in weights), max(x.max() for x in weights)
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for ax, key, title in zip(axes[0], ["clean", "pilot"], ["Clean guide (oracle only)", "Observable 200-step guide"]):
        ax.imshow(a[key].squeeze(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
    for ax, value, title in zip(axes[1], weights, ["Fixed weights from clean", "Fixed weights from pilot"]):
        shown = ax.imshow(value, cmap="viridis", vmin=low, vmax=high)
        ax.set_title(title)
        fig.colorbar(shown, ax=ax, shrink=.65)
    for ax in axes.flat:
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output/"fixed_weight_maps.png", dpi=160)
    plt.close(fig)


def analyze_existing(output):
    """Paired image summaries; resampling does not cover noise/model variation."""
    metadata = json.loads((output/"summary.json").read_text())
    source = output/"source_at_run.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == metadata["source_sha256"]
    frame = pd.read_csv(output/"test_scores.csv")
    validation = pd.read_csv(output/"validation_scores.csv")
    assert frame.accuracy_verified.all() and validation.accuracy_verified.all()
    weighted = frame[frame.method.isin(["oracle_clean", "pilot_denoised"])]
    assert weighted.weight_min.min() > 0 and (weighted.weight_mean-1).abs().max() < 1e-5
    table = frame.pivot(index="image", columns="method", values="psnr_db").sort_index()
    table["uniform_200"] = frame[frame.method == "uniform_original"].set_index("image").uniform_200_psnr_db
    table.to_csv(output/"paired_test_scores.csv")
    generator = np.random.default_rng(20261129)
    indices = generator.integers(0, len(table), size=(10000, len(table)))
    comparisons = []
    for method in ["oracle_clean", "pilot_denoised"]:
        for baseline in ["uniform_original", "uniform_200"]:
            changes = (table[method]-table[baseline]).to_numpy()
            interval = np.quantile(changes[indices].mean(axis=1), [.025, .975]).tolist()
            comparisons.append({"method": method, "baseline": baseline,
                                "mean_gain_db": float(changes.mean()), "median_gain_db": float(np.median(changes)),
                                "image_bootstrap_95pct_ci_db": interval,
                                "improving_images": int((changes > 0).sum()), "declining_images": int((changes < 0).sum()),
                                "minimum_gain_db": float(changes.min()), "maximum_gain_db": float(changes.max()),
                                "worst_image": table.index[int(changes.argmin())]})
    from inspect_prior_conflict import masks
    torch.set_num_threads(4)
    cache = np.load(output/"example_test001.npz")
    clean = torch.from_numpy(cache["clean"]).double()
    _, low, high, _ = masks(clean, 6)
    regions = []
    for method, key in [("uniform_original", "uniform_original"), ("uniform_200", "pilot"),
                        ("oracle_clean", "oracle_clean"), ("pilot_denoised", "pilot_denoised")]:
        squared = (torch.from_numpy(cache[key]).double()-clean).square()
        regions.append({"method": method, "whole_image_mse": squared.mean().item(),
                        "high_gradient_region_mse": squared[high].mean().item(),
                        "low_gradient_region_mse": squared[low].mean().item()})
    result = {"test_images": list(table.index), "test_count": len(table), "paired_comparisons": comparisons,
              "scope": "Image bootstrap conditional on the fixed model, fixed noise and validation-selected parameters; not uncertainty across noise realizations or training runs",
              "example_region_scope": "Prespecified test001 only; clean Sobel top/bottom 20 percent, excluding six-pixel border",
              "example_regions": regions,
              "all_validation_and_test_reference_accuracy_checks_pass": True,
              "maximum_float64_gradient_rms": float(max(frame.float64_gradient_rms.max(), validation.float64_gradient_rms.max())),
              "cpu_refinement_count": int(frame.cpu_refinement.sum()+validation.cpu_refinement.sum()),
              "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/"paired_statistics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"paired_analysis": comparisons}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--snapshot", type=Path, default=ROOT/"results/reconstruction_mechanism_verification/frozen_operator.pt")
    parser.add_argument("--test-limit", type=int, default=12)
    parser.add_argument("--rhos", nargs="+", type=float, default=[.25, .5])
    parser.add_argument("--lambda-multipliers", nargs="+", type=float, default=[.8, 1., 1.25])
    parser.add_argument("--target", type=float, default=9e-6)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=ROOT/"results/spatial_weights_pilot")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.analyze_only:
        analyze_existing(args.output)
        return
    if not 1 <= args.test_limit <= 68 or not all(0 < rho < 1 for rho in args.rhos) or min(args.lambda_multipliers) <= 0:
        parser.error("Require 1..68 test images, 0<rho<1 and positive lambda multipliers")
    if args.max_iter < 200 or not 0 < args.target < 1e-5:
        parser.error("Require max-iter >= 200 and target < 1e-5")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/"protocol.json").exists():
        raise RuntimeError("Refusing to overwrite existing experiment")
    torch.set_num_threads(4)
    model, inputs = load_inputs("cpu")
    if args.snapshot.exists():
        snapshot = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    else:
        frozen = StableObjective(model, 11.31370849898476, 16.)
        snapshot = {"layers": frozen.layers, "coefficients": frozen.coeff, "grid": frozen.delta,
                    "lambda": frozen.lmbd, "mu": frozen.mu}
    checks = verify_math(snapshot)
    base, base_cpu = FrozenObjective(snapshot, args.device, torch.float32), FrozenObjective(snapshot, "cpu", torch.float64)
    validation = sorted([row for row in inputs if row[0] == "validation"], key=lambda row: row[1])
    test = sorted([row for row in inputs if row[0] == "test"], key=lambda row: row[1])[:args.test_limit]
    protocol = {"model": "Official Sigma_25_t_10", "lambda": base.lmbd, "mu": base.mu,
                "device": args.device, "solver_dtype": "float32", "reference_dtype": "CPU float64",
                "validation_images": [row[1] for row in validation], "test_images": [row[1] for row in test],
                "rho_candidates": args.rhos, "lambda_control_multipliers": args.lambda_multipliers,
                "weight_rule": "Gaussian sigma=1 (radius 3), Sobel magnitude, divide by guide's q90, clip to [0,1]; a=(1-rho*edge)/mean(1-rho*edge)",
                "guide_generation": "Uniform original objective, precisely 200 AdaGD updates; guide frozen before weighted solves",
                "weight_placement": "Multiply each channel/location potential, equivalently activation before W transpose",
                "selection": "Select best NONZERO rho for each guide on Set12; original uniform remains a separate control even if all nonzero candidates lose",
                "test_policy": "Freeze all choices before test scoring; first lexicographic images, not selected using earlier PSNR changes",
                "solver": "AdaGD; baseline from noisy input; other objectives warm-start from baseline converged point; shared 9e-6 solver target and 1e-5 float64 verification",
                "additional_control": "Report uniform 200-update guide PSNR separately; it is not a converged solution",
                "max_iter": args.max_iter, "solver_target": args.target,
                "oracle_scope": "Clean guide is diagnostic only, not an implementable denoiser or a proven upper bound",
                "math_checks": checks, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scope": "Fixed model, one fixed noise realization, small prespecified test subset; no training or mu tuning"}
    (args.output/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    candidates = [("uniform_lambda", 0., m) for m in args.lambda_multipliers if m != 1.]
    candidates += [(kind, rho, 1.) for kind in ["oracle_clean", "pilot_denoised"] for rho in args.rhos]
    validation_records = []
    for _, name, clean, noisy in validation:
        began = time.perf_counter()
        rows = evaluate_image(base, base_cpu, clean, noisy, candidates, args)
        validation_records.extend([{"image": name, **row} for row in rows])
        pd.DataFrame(validation_records).to_csv(args.output/"validation_scores.csv", index=False)
        print(json.dumps({"phase": "validation", "image": name, "completed": len(validation_records)//(len(candidates)+1),
                          "seconds": time.perf_counter()-began,
                          "scores": [{"method": row["method"], "rho": row["rho"], "lambda_multiplier": row["lambda_multiplier"], "psnr": row["psnr_db"]} for row in rows]}), flush=True)
    frame = pd.DataFrame(validation_records)
    aggregate = frame.groupby(["method", "rho", "lambda_multiplier"]).psnr_db.mean().reset_index()
    aggregate.to_csv(args.output/"validation_means.csv", index=False)
    selected = {}
    original_mean = aggregate.loc[aggregate.method == "uniform_original", "psnr_db"].iloc[0]
    uniform_rows = aggregate[aggregate.method.isin(["uniform_original", "uniform_lambda"])]
    uniform = uniform_rows.loc[uniform_rows.psnr_db.idxmax()]
    selected["uniform_lambda"] = {"rho": 0., "lambda_multiplier": float(uniform.lambda_multiplier), "validation_psnr_db": float(uniform.psnr_db)}
    for method in ["oracle_clean", "pilot_denoised"]:
        subset = aggregate[aggregate.method == method]
        row = subset.loc[subset.psnr_db.idxmax()]
        selected[method] = {"rho": float(row.rho), "lambda_multiplier": 1., "validation_psnr_db": float(row.psnr_db),
                            "validation_beats_original_uniform": bool(row.psnr_db > original_mean)}
    (args.output/"validation_choice.json").write_text(json.dumps(selected, indent=2)+"\n")
    print(json.dumps({"choices_frozen_before_test": selected}), flush=True)
    test_candidates = [(method, values["rho"], values["lambda_multiplier"]) for method, values in selected.items()]
    test_records = []
    for _, name, clean, noisy in test:
        example = {} if name == "test001.png" else None
        rows = evaluate_image(base, base_cpu, clean, noisy, test_candidates, args, example)
        test_records.extend([{"image": name, **row} for row in rows])
        pd.DataFrame(test_records).to_csv(args.output/"test_scores.csv", index=False)
        if example is not None:
            np.savez_compressed(args.output/"example_test001.npz", **example)
        print(json.dumps({"phase": "test", "image": name, "completed": len(test_records)//4,
                          "scores": [{"method": row["method"], "psnr": row["psnr_db"]} for row in rows]}), flush=True)
    test_frame = pd.DataFrame(test_records)
    table = test_frame.pivot(index="image", columns="method", values="psnr_db")
    table["uniform_200"] = test_frame[test_frame.method == "uniform_original"].set_index("image").uniform_200_psnr_db
    means = table.mean().to_dict()
    differences = {method: float(value-means["uniform_original"]) for method, value in means.items()}
    counts = {method: int((table[method] > table.uniform_original).sum()) for method in means}
    summary = {**protocol, "completed": True, "validation_choice": selected,
               "test_mean_psnr_db": means, "gain_over_original_uniform_db": differences,
               "test_improving_image_count": counts,
               "all_reference_accuracy_checks_pass": bool(test_frame.accuracy_verified.all())}
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    plot_results(args.output, test_frame)
    analyze_existing(args.output)
    print(json.dumps({"SPATIAL_WEIGHTS_COMPLETE": means, "gains": differences, "improving_counts": counts}), flush=True)


if __name__ == "__main__":
    main()
