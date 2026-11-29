"""Inspect prior sensitivity and reconstruction-error directions with fixed CRR.

All BSD68 images are used for the initial clean/noisy diagnostic. Saved full
trajectories cover three previously selected declining cases, with test066
as a previously selected improving endpoint control. These are diagnostics,
not a representative sample of trajectory behavior. Clean images are used
only for analysis, not for solver updates or model/parameter selection.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

from compare_newton_cg import FrozenObjective
from iteration_sweep import ROOT, StableObjective, load_inputs


def dot(a, b):
    return (a*b).sum().item()


def cosine(a, b):
    denominator = a.norm().item()*b.norm().item()
    return dot(a, b)/denominator if denominator > 1e-25 else float("nan")


def rms(a):
    return a.square().mean().sqrt().item()


def masks(clean, border):
    kernel = clean.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None]/8
    gx = functional.conv2d(clean, kernel, padding=1)
    gy = functional.conv2d(clean, kernel.transpose(-1, -2), padding=1)
    strength = (gx.square()+gy.square()).sqrt()
    valid = torch.ones_like(clean, dtype=torch.bool)
    if border:
        valid[..., :border, :] = False
        valid[..., -border:, :] = False
        valid[..., :, :border] = False
        valid[..., :, -border:] = False
    indexes = valid.flatten().nonzero().flatten()
    ordered = indexes[torch.argsort(strength.flatten()[indexes], stable=True)]
    count = len(ordered)//5
    low, high = torch.zeros_like(valid), torch.zeros_like(valid)
    low.flatten()[ordered[:count]] = True
    high.flatten()[ordered[-count:]] = True
    return valid, low, high, strength


def roughness_and_gradient(x):
    """T(x)=1/2 sum of squared horizontal and vertical finite differences."""
    dx, dy = x[..., :, 1:]-x[..., :, :-1], x[..., 1:, :]-x[..., :-1, :]
    gradient = torch.zeros_like(x)
    gradient[..., :, 1:] += dx
    gradient[..., :, :-1] -= dx
    gradient[..., 1:, :] += dy
    gradient[..., :-1, :] -= dy
    return .5*(dx.square().sum()+dy.square().sum()).item(), gradient


def interior(x, border):
    return x[..., border:-border, border:-border] if border else x


def initial_diagnostic(objective, clean, noisy, border):
    noise = noisy-clean
    total_clean, f_clean, _, _ = objective.gradient(clean, noisy, state=True)
    clean_force = total_clean-(clean-noisy)
    noisy_force, f_noisy, _, _ = objective.gradient(noisy, noisy, state=True)
    response = noisy_force-clean_force
    valid, low, high, strength = masks(clean, border)
    crop, force_crop = interior(clean, border), interior(clean_force, border)
    structure_energy, structure_gradient = roughness_and_gradient(crop)
    alpha = 1e-3
    moved_energy, _ = roughness_and_gradient(crop-alpha*force_crop)
    derivative = -dot(structure_gradient, force_crop)
    # The quadratic finite-difference energy provides an exact finite-step check.
    force_energy, _ = roughness_and_gradient(force_crop)
    predicted_change = alpha*derivative+alpha**2*force_energy
    assert abs((moved_energy-structure_energy)-predicted_change) < 1e-9*max(1., structure_energy)
    pixels = clean.numel()
    row = {
        "cos_prior_noisy_vs_noise": cosine(noisy_force, noise),
        "cos_noise_response_vs_noise": cosine(response, noise),
        "cos_clean_prior_vs_noise": cosine(clean_force, noise),
        "noise_rms": rms(noise), "prior_noisy_rms": rms(noisy_force),
        "prior_clean_rms": rms(clean_force), "noise_response_rms": rms(response),
        "clean_to_noisy_force_norm_ratio": clean_force.norm().item()/noisy_force.norm().item(),
        "prior_clean_high_gradient_region_rms": rms(clean_force[high]),
        "prior_clean_low_gradient_region_rms": rms(clean_force[low]),
        "high_to_low_clean_force_rms_ratio": rms(clean_force[high])/max(rms(clean_force[low]), 1e-30),
        "border_fraction_of_clean_force_energy": clean_force[~valid].square().sum().item()/clean_force.square().sum().item(),
        "clean_structure_energy": structure_energy,
        "clean_structure_directional_derivative": derivative,
        "cos_clean_force_vs_structure_gradient_interior": cosine(force_crop, structure_gradient),
        "relative_clean_structure_change_at_alpha_1e3": (moved_energy-structure_energy)/max(structure_energy, 1e-30),
        "initial_mse_directional_derivative": -2*dot(noise, noisy_force)/pixels,
        "initial_mse_derivative_clean_force_part": -2*dot(noise, clean_force)/pixels,
        "initial_mse_derivative_noise_response_part": -2*dot(noise, response)/pixels,
        "weighted_regularizer_clean_per_pixel": (f_clean-.5*noise.square().sum().item())/pixels,
        "weighted_regularizer_noisy_per_pixel": f_noisy/pixels,
        "monotonicity_inner_product_response_noise_per_pixel": dot(response, noise)/pixels,
    }
    return row, {"clean": clean, "noisy": noisy, "noise": noise,
                 "clean_force": clean_force, "noisy_force": noisy_force, "response": response,
                 "valid": valid, "low": low, "high": high, "strength": strength}


def trajectory_point(objective, x, clean, noisy, budget):
    gradient, value, _, _ = objective.gradient(x, noisy, state=True)
    data_force = x-noisy
    prior_force = gradient-data_force
    error = x-clean
    pixels = x.numel()
    mse = error.square().mean().item()
    total = -2*dot(error, gradient)/pixels
    data = -2*dot(error, data_force)/pixels
    prior = -2*dot(error, prior_force)/pixels
    assert abs(total-data-prior) < 1e-14
    return {"budget": budget, "psnr_db": -10*math.log10(mse), "mse": mse,
            "objective": value, "data_fidelity": .5*data_force.square().sum().item(),
            "weighted_regularizer": value-.5*data_force.square().sum().item(),
            "gradient_rms": rms(gradient), "data_force_rms": rms(data_force),
            "prior_force_rms": rms(prior_force),
            "cos_total_gradient_vs_error": cosine(gradient, error),
            "cos_data_vs_prior": cosine(data_force, prior_force),
            "mse_directional_derivative_total": total,
            "mse_directional_derivative_data_part": data,
            "mse_directional_derivative_prior_part": prior,
            "gradient_rms_above_1e5": rms(gradient) > 1e-5}


def trajectory_diagnostic(objective, cache_path, expected_clean, expected_noisy, border):
    arrays = np.load(cache_path)
    clean, noisy = [torch.from_numpy(arrays[key]).double() for key in ["clean", "noisy"]]
    assert torch.equal(clean, expected_clean) and torch.equal(noisy, expected_noisy)
    budgets = sorted(int(key[2:]) for key in arrays.files if key.startswith("k_"))
    rows = []
    for budget in budgets:
        x = torch.from_numpy(arrays[f"k_{budget}"]).double()
        rows.append(trajectory_point(objective, x, clean, noisy, budget))
    first = torch.from_numpy(arrays["k_200"]).double()
    last = torch.from_numpy(arrays["k_2000"]).double()
    delta, error = last-first, first-clean
    valid, low, high, strength = masks(clean, border)
    mse_change_map = (last-clean).square()-(first-clean).square()
    rough_first, _ = roughness_and_gradient(interior(first, border))
    rough_last, _ = roughness_and_gradient(interior(last, border))
    a = next(row for row in rows if row["budget"] == 200)
    b = next(row for row in rows if row["budget"] == 2000)
    endpoint = {"psnr_200": a["psnr_db"], "psnr_2000": b["psnr_db"],
                "psnr_change": b["psnr_db"]-a["psnr_db"],
                "objective_change": b["objective"]-a["objective"],
                "data_fidelity_change": b["data_fidelity"]-a["data_fidelity"],
                "weighted_regularizer_change": b["weighted_regularizer"]-a["weighted_regularizer"],
                "cos_data_vs_prior_at_200": a["cos_data_vs_prior"],
                "cos_total_gradient_vs_error_at_200": a["cos_total_gradient_vs_error"],
                "mse_directional_derivative_at_200": a["mse_directional_derivative_total"],
                "mse_derivative_data_part_at_200": a["mse_directional_derivative_data_part"],
                "mse_derivative_prior_part_at_200": a["mse_directional_derivative_prior_part"],
                "late_mse_change": mse_change_map.mean().item(),
                "late_mse_linear_term": 2*dot(error, delta)/error.numel(),
                "late_mse_quadratic_term": delta.square().mean().item(),
                "late_mse_change_high_gradient_region": mse_change_map[high].mean().item(),
                "late_mse_change_low_gradient_region": mse_change_map[low].mean().item(),
                "late_relative_roughness_change_interior": (rough_last-rough_first)/rough_first,
                "first_saved_conflict_budget_above_1e5": next((row["budget"] for row in rows if
                    row["gradient_rms_above_1e5"] and row["mse_directional_derivative_total"] > 0), None)}
    assert abs(endpoint["late_mse_change"]-endpoint["late_mse_linear_term"]-endpoint["late_mse_quadratic_term"]) < 1e-15
    return rows, endpoint, {"x200": first, "x2000": last, "late_change": delta,
                            "late_mse_change_map": mse_change_map}


def figures(output, initial, trajectory, maps):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].hist(initial.cos_prior_noisy_vs_noise, bins=16, color="#3178a8", edgecolor="white")
    axes[0].set(xlabel="cos(prior gradient at y, true noise)", ylabel="Images", title="Initial direction: all 68 images")
    lo, hi = initial.prior_clean_low_gradient_region_rms, initial.prior_clean_high_gradient_region_rms
    axes[1].scatter(lo, hi, s=23, alpha=.7)
    bottom, top = min(lo.min(), hi.min())*.7, max(lo.max(), hi.max())*1.3
    axes[1].plot([bottom, top], [bottom, top], "--", color="gray")
    axes[1].set(xscale="log", yscale="log", xlabel="Prior-gradient RMS in low-gradient regions",
                ylabel="RMS in high-gradient regions", title="Prior acts on clean-image structure too")
    axes[2].hist(initial.cos_clean_force_vs_structure_gradient_interior, bins=16, color="#b47842", edgecolor="white")
    axes[2].axvline(0, color="gray", ls="--")
    axes[2].set(xlabel="cos(prior gradient at clean, roughness gradient)", ylabel="Images", title="Positive = prior step reduces clean roughness")
    fig.tight_layout()
    fig.savefig(output/"initial_prior_diagnostic.png", dpi=170)
    plt.close(fig)

    cases = ["test001.png", "test023.png", "test068.png"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for col, name in enumerate(cases):
        rows = trajectory[trajectory.image == name].sort_values("budget")
        axes[0, col].plot(rows.budget, rows.psnr_db, "o-", ms=3, color="#3178a8")
        axes[0, col].set(title=name, ylabel="PSNR (dB)", xscale="symlog", xlim=(1, 2000))
        reliable = rows[rows.gradient_rms_above_1e5]
        axes[1, col].plot(reliable.budget, reliable.cos_total_gradient_vs_error, "o-", ms=3, label="Total gradient vs true error")
        axes[1, col].plot(rows.budget, rows.cos_data_vs_prior, "--", color="#b47842", label="Data gradient vs prior gradient")
        axes[1, col].axhline(0, color="gray", lw=.8)
        axes[1, col].set(xscale="symlog", xlim=(1, 2000), ylim=(-1.05, 1.05),
                         xlabel="Saved iteration budget", ylabel="Cosine")
        for row in range(2):
            axes[row, col].axvline(200, color="gray", lw=.8, ls=":")
    axes[1, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Three previously selected declining cases; negative blue cosine means downhill F raises true error", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(output/"trajectory_conflict.png", dpi=170)
    plt.close(fig)

    name = "test023.png"
    m = maps[name]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.3))
    clean, noisy = m["clean"].squeeze().numpy(), m["noisy"].squeeze().numpy()
    for ax, value, title in zip(axes[0], [clean, noisy, m["x200"].squeeze().numpy(), m["x2000"].squeeze().numpy()],
                                ["Clean", "Noisy", "Reconstruction at 200", "Reconstruction at 2000"]):
        ax.imshow(value, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
    for ax, key, title in zip(axes[1], ["noise", "noisy_force", "clean_force", "late_mse_change_map"],
                              ["True noise", "Prior gradient at noisy", "Prior gradient at clean", "Late squared-error change"]):
        array = m[key].squeeze().numpy()
        scale = np.quantile(np.abs(array), .99)
        shown = ax.imshow(array, cmap="RdBu_r", vmin=-scale, vmax=scale)
        ax.set_title(title, fontsize=10)
        fig.colorbar(shown, ax=ax, shrink=.65, format="%.1e")
    for ax in axes.flat:
        ax.set_axis_off()
    fig.suptitle("test023 diagnostic maps; lower panels have individual color scales; red in last panel = larger error", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(output/"structure_diagnostic_test023.png", dpi=170)
    plt.close(fig)
    focused_figure(output, trajectory, pd.read_csv(output/"endpoint_comparison.csv"))


def focused_figure(output, trajectory, endpoints):
    """A late-iteration view so the small PSNR change is visible."""
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    rows = trajectory[(trajectory.image == "test023.png") & (trajectory.budget >= 50)].sort_values("budget")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    axes[0, 0].plot(rows.budget, rows.psnr_db, "o-", ms=4, color="#3178a8")
    axes[0, 0].set(xscale="log", xlabel="Iteration budget", ylabel="PSNR (dB)",
                   title="test023: reconstruction quality")
    late = rows[rows.budget >= 200]
    reference = rows.loc[rows.budget == 200, "objective"].iloc[0]
    axes[0, 1].plot(late.budget, late.objective-reference, "o-", color="#3178a8", ms=4)
    axes[0, 1].set(xscale="log", xlabel="Iteration budget", ylabel="F(x_k) - F(x_200)",
                   title="Same image: objective keeps falling")
    reliable = rows[rows.gradient_rms_above_1e5]
    axes[1, 0].plot(reliable.budget, reliable.cos_total_gradient_vs_error, "o-", color="#3178a8")
    axes[1, 0].axhline(0, color="gray", ls="--")
    axes[1, 0].set(xscale="log", xlabel="Iteration budget", ylabel="cos(total gradient, true error)",
                   title="Negative: downhill F increases true error")
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.axvline(200, color="gray", ls=":", lw=1)
    positions = np.arange(len(endpoints))
    axes[1, 1].bar(positions-.18, endpoints.late_mse_change_high_gradient_region*1e5,
                   width=.36, color="#ba6547", label="High-gradient region")
    axes[1, 1].bar(positions+.18, endpoints.late_mse_change_low_gradient_region*1e5,
                   width=.36, color="#3178a8", label="Low-gradient region")
    axes[1, 1].axhline(0, color="gray", lw=.8)
    axes[1, 1].set(xticks=positions, xticklabels=endpoints.image.str.replace("test", "").str.replace(".png", "", regex=False),
                   xlabel="Image (066 is the improving control)", ylabel="MSE change, 200 to 2000 (x 1e-5)",
                   title="Late error change by region")
    axes[1, 1].legend(fontsize=9)
    fig.suptitle("Fixed model and parameters; selected diagnostic cases; regions defined from clean-image gradients", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(output/"focused_conflict.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT/"results/reconstruction_mechanism_verification/frozen_operator.pt")
    parser.add_argument("--frames", type=Path, default=ROOT/"results/iteration_sweep_bsd68_set12")
    parser.add_argument("--positive-frames", type=Path, default=ROOT/"results/reconstruction_mechanism_verification/frames_test066.npz")
    parser.add_argument("--border", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT/"results/prior_conflict_diagnostic")
    args = parser.parse_args()
    if args.border < 0:
        parser.error("Border must be nonnegative")
    for name in ["test001", "test023", "test068"]:
        if not (args.frames/f"frames_{name}.npz").exists():
            parser.error("Run iteration_sweep.py first; saved diagnostic frames are required")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/"protocol.json").exists():
        raise RuntimeError("Refusing to overwrite existing diagnostics")
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    model, inputs = load_inputs("cpu")
    if args.snapshot.exists():
        snapshot = torch.load(args.snapshot, map_location="cpu", weights_only=False)
        snapshot_source = str(args.snapshot)
    else:
        stable = StableObjective(model, 11.31370849898476, 16.)
        snapshot = {"layers": stable.layers, "coefficients": stable.coeff, "grid": stable.delta,
                    "lambda": stable.lmbd, "mu": stable.mu}
        snapshot_source = "Fresh CPU effective operator"
    objective = FrozenObjective(snapshot, "cpu", torch.float64)
    protocol = {"model": "Official Sigma_25_t_10", "lambda": objective.lmbd, "mu": objective.mu,
                "snapshot": snapshot_source, "dtype": "CPU float64", "noise": "Original fixed CPU-noise realization",
                "initial_scope": "All 68 BSD68 images; clean/noisy paired diagnostics",
                "trajectory_cases": ["test001.png", "test023.png", "test068.png"],
                "positive_endpoint_control": "test066.png: previously selected largest improving case, not representative",
                "region_definition": "Top/bottom 20 percent clean Sobel magnitudes among interior pixels; exact ranks, not semantic segmentation",
                "excluded_border_pixels": args.border,
                "roughness": "Half sum of squared neighboring-pixel differences, evaluated inside excluded border",
                "ground_truth": "Diagnostic scoring, masks and directions only; no solver or model changes",
                "caveats": ["Nonzero prior gradient at clean is not itself evidence of a defective prior",
                            "Opposing data/prior gradients are expected at an optimum",
                            "Positive monotonicity response-noise inner product follows from convexity, not noise discrimination alone",
                            "Direction angles are not interpreted once gradient RMS is below 1e-5",
                            "Fixed-noise evidence; trajectory cases selected using earlier results"],
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    rows, selected, lookup = [], {}, {}
    for split, name, clean, noisy in inputs:
        if split != "test":
            continue
        clean, noisy = clean.double(), noisy.double()
        lookup[name] = (clean, noisy)
        row, maps = initial_diagnostic(objective, clean, noisy, args.border)
        rows.append({"image": name, **row})
        if name in protocol["trajectory_cases"]+["test066.png"]:
            selected[name] = maps
        if len(rows) % 8 == 0:
            print(json.dumps({"initial_images_completed": len(rows)}), flush=True)
    initial = pd.DataFrame(rows)
    initial.to_csv(args.output/"initial_all68.csv", index=False)
    trajectory_rows, endpoints = [], []
    cases = [(name, args.frames/f"frames_{Path(name).stem}.npz") for name in protocol["trajectory_cases"]]
    if args.positive_frames.exists():
        cases.append(("test066.png", args.positive_frames))
    for name, path in cases:
        points, endpoint, maps = trajectory_diagnostic(objective, path, *lookup[name], args.border)
        trajectory_rows.extend([{"image": name, **row} for row in points])
        endpoints.append({"image": name, **endpoint})
        selected[name].update(maps)
        print(json.dumps({"trajectory_completed": name, **endpoint}), flush=True)
    trajectory = pd.DataFrame(trajectory_rows)
    trajectory.to_csv(args.output/"trajectory_directions.csv", index=False)
    pd.DataFrame(endpoints).to_csv(args.output/"endpoint_comparison.csv", index=False)
    figures(args.output, initial, trajectory, selected)
    summary = {**protocol, "completed": True,
               "initial_prior_noise_cosine_mean": initial.cos_prior_noisy_vs_noise.mean(),
               "initial_prior_noise_cosine_min": initial.cos_prior_noisy_vs_noise.min(),
               "initial_prior_noise_cosine_max": initial.cos_prior_noisy_vs_noise.max(),
               "initial_downhill_prior_reduces_true_mse_count": int((initial.initial_mse_directional_derivative < 0).sum()),
               "clean_prior_step_reduces_interior_roughness_count": int((initial.clean_structure_directional_derivative < 0).sum()),
               "median_clean_force_high_low_region_rms_ratio": initial.high_to_low_clean_force_rms_ratio.median(),
               "median_clean_to_noisy_force_norm_ratio": initial.clean_to_noisy_force_norm_ratio.median(),
               "median_border_fraction_of_clean_force_energy": initial.border_fraction_of_clean_force_energy.median(),
               "endpoints": endpoints}
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print("PRIOR_CONFLICT_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
