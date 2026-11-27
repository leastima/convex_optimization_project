"""Summarize the full fixed-objective iteration experiment without oracle tuning."""
import argparse
import json
import os
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bootstrap_mean(values):
    values = np.asarray(values)
    rng = np.random.default_rng(20261126)
    resampled = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(resampled, [.025, .975])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/iteration_sweep_bsd68_set12")
    args = parser.parse_args()
    OUT = args.input
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert manifest["completed"] and manifest["image_count"] == 80
    protocol = json.loads((OUT / "analysis_protocol.json").read_text())
    statuses = pd.DataFrame(json.loads((OUT / "image_status.json").read_text()))
    frame = pd.read_csv(OUT / "checkpoints.csv")
    budgets = manifest["budgets"]
    # Non-grid stall snapshots are retained in the raw file, excluded from grid summaries.
    grid = frame[frame.budget.isin(budgets)].copy()
    assert not grid.duplicated(["split", "filename", "budget"]).any()
    assert grid[grid.split == "test"].filename.nunique() == 68
    assert grid[grid.split == "validation"].filename.nunique() == 12
    assert len(grid) == 80*len(budgets)
    assert np.isfinite(grid[["psnr_db", "mse", "objective", "relative_gradient_norm"]]).all().all()
    sizes = {}
    for split, folder in [("test", "Set68"), ("validation", "Set12")]:
        for file in (ROOT / "official/training/data/images/BSD" / folder).glob("*.png"):
            w, h = Image.open(file).size
            sizes[(split, file.name)] = w*h
    grid["pixels"] = [sizes[(r.split, r.filename)] for r in grid.itertuples()]
    test = grid[grid.split == "test"]
    validation = grid[grid.split == "validation"]
    means = grid.groupby(["split", "budget"]).agg(psnr_db=("psnr_db", "mean"),
                                                    mse=("mse", "mean"),
                                                    relative_gradient_norm=("relative_gradient_norm", "mean"),
                                                    mean_wall_with_diagnostics=("elapsed_with_diagnostics_seconds", "mean")).reset_index()
    means.to_csv(OUT / "mean_by_budget.csv", index=False)
    candidates = means[(means.split == "validation") & (means.budget > 0)]
    selected = int(candidates.loc[candidates.psnr_db.idxmax()].budget)
    frozen_choice = json.loads((OUT / "validation_stopping_choice.json").read_text())
    assert selected == frozen_choice["chosen_budget"]
    psnr = test.pivot(index="filename", columns="budget", values="psnr_db")
    energy = test.pivot(index="filename", columns="budget", values="objective")
    residual = test.pivot(index="filename", columns="budget", values="relative_gradient_norm")
    pixel_count = np.array([sizes[("test", name)] for name in psnr.index])
    final = max(budgets)
    delta_psnr = psnr[final]-psnr[200]
    delta_energy = (energy[final]-energy[200])/pixel_count
    threshold = protocol["energy_drop_threshold_per_pixel"]
    decreased_energy = delta_energy < -threshold
    # Peak performance per test image is explicitly an oracle diagnostic.
    oracle_peak = psnr.max(axis=1)
    oracle_budget = psnr.idxmax(axis=1)
    chosen_delta = psnr[selected]-psnr[final]
    paired = pd.DataFrame({"psnr_200": psnr[200], "psnr_final": psnr[final],
                           "psnr_change_final_minus_200": delta_psnr,
                           "objective_change_per_pixel": delta_energy,
                           "objective_decreased": decreased_energy,
                           "gradient_norm_200": residual[200], "gradient_norm_final": residual[final],
                           "oracle_peak_psnr": oracle_peak, "oracle_peak_budget": oracle_budget,
                           "oracle_peak_minus_final_db": oracle_peak-psnr[final],
                           "validation_chosen_budget": selected, "validation_chosen_psnr": psnr[selected],
                           "validation_chosen_minus_final_db": chosen_delta})
    paired.to_csv(OUT / "paired_image_results.csv")
    threshold_counts = {}
    for cutoff in protocol["additional_thresholds_db"]:
        threshold_counts[str(cutoff)] = {
            "psnr_decreased_count": int((delta_psnr < -cutoff).sum()),
            "psnr_increased_count": int((delta_psnr > cutoff).sum()),
            "objective_decreased_and_psnr_decreased_count": int((decreased_energy & (delta_psnr < -cutoff)).sum()),
            "oracle_peak_exceeds_final_count": int(((oracle_peak-psnr[final]) > cutoff).sum()),
        }
    primary = protocol["primary_psnr_effect_threshold_db"]
    summary = {
        "scope": protocol["scope"], "images": 68, "validation_images": 12,
        "budgets": budgets, "mean_psnr_by_budget": {str(int(k)): float(v) for k, v in psnr.mean().items()},
        "primary_comparison": {"from_budget": 200, "to_budget": final,
                               "mean_psnr_change_db": float(delta_psnr.mean()),
                               "median_psnr_change_db": float(delta_psnr.median()),
                               "mean_change_bootstrap_95pct_ci_db": bootstrap_mean(delta_psnr),
                               "min_change_db": float(delta_psnr.min()), "max_change_db": float(delta_psnr.max()),
                               "mean_mse_ratio_final_over_200": float(np.mean(10**(-delta_psnr/10))),
                               "objective_decreased_count": int(decreased_energy.sum()),
                               "objective_increased_count": int((delta_energy > threshold).sum()),
                               "objective_near_unchanged_count": int((abs(delta_energy) <= threshold).sum()),
                               "median_objective_change_per_pixel": float(np.median(delta_energy)),
                               "threshold_counts": threshold_counts,
                               "primary_decline_threshold_db": primary},
        "validation_selected_stopping": {"budget": selected,
                                         "test_mean_psnr_db": float(psnr[selected].mean()),
                                         "test_mean_gain_over_final_db": float(chosen_delta.mean()),
                                         "test_mean_gain_over_200_db": float((psnr[selected]-psnr[200]).mean()),
                                         "gradient_evaluation_reduction_vs_200_fraction": float(1-(selected+1)/201),
                                         "gain_over_final_bootstrap_95pct_ci_db": bootstrap_mean(chosen_delta),
                                         "test_images_better_than_final_by_001_db": int((chosen_delta > .01).sum()),
                                         "solver_gradient_evaluations": selected+1,
                                         "mean_final_solver_gradient_evaluations": float(statuses[statuses.split=="test"].actual_loops.mean()+1),
                                         "gradient_evaluation_reduction_fraction": float(1-(selected+1)/(statuses[statuses.split=="test"].actual_loops.mean()+1))},
        "oracle_diagnostic": {"mean_per_image_peak_minus_final_db": float((oracle_peak-psnr[final]).mean()),
                              "median_peak_budget": float(oracle_budget.median()),
                              "note": protocol["per_image_best"]},
        "numerical_diagnostics": {"zero_step_stall_test_count": int(statuses[(statuses.split=="test")].zero_step_at.notna().sum()),
                                  "median_actual_test_loops": float(statuses[statuses.split=="test"].actual_loops.median()),
                                  "mean_gradient_norm_200": float(residual[200].mean()),
                                  "mean_gradient_norm_final": float(residual[final].mean()),
                                  "max_gradient_norm_final": float(residual[final].max()),
                                  "note": protocol["numerical_stall"]},
        "limits": [protocol["scope"], protocol["parameter_caveat"],
                   "Bootstrap resamples images at this fixed noise realization; it does not quantify variation across noise draws.",
                   "Wall times include diagnostic energy computations and are not pure solver speed benchmarks."],
        "elapsed_seconds": manifest["elapsed_seconds"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    nonzero = [k for k in budgets if k > 0]
    zoom = [k for k in budgets if k >= 50]
    axes[0].plot(zoom, psnr[zoom].mean(), marker="o", color="#2563eb", markersize=3)
    axes[0].axvline(200, color="gray", linestyle="--", linewidth=1, label="Original cap: 200")
    axes[0].axvline(selected, color="#059669", linestyle=":", linewidth=1, label="Validation-selected")
    axes[0].set(xscale="log", xlabel="AdaGD loop budget (50 onward)", ylabel="Mean BSD68 PSNR (dB)", title="Recovery quality (zoomed)")
    axes[0].legend(fontsize=7)
    gap = energy.sub(energy[final], axis=0).div(pixel_count, axis=0)
    axes[1].plot(nonzero, gap[nonzero].mean(), marker="o", color="#059669", markersize=3)
    axes[1].set(xscale="log", xlabel="AdaGD loop budget", ylabel="Mean (F_k - F_final) / pixel", title="Optimization objective")
    axes[1].set_yscale("symlog", linthresh=1e-9)
    axes[1].set_ylim(-1e-9, max(float(gap[nonzero].mean().max())*1.3, 1e-8))
    axes[2].hist(delta_psnr, bins=16, color="#64748b", edgecolor="white")
    axes[2].axvline(0, color="black", linewidth=1)
    axes[2].axvline(-.01, color="#dc2626", linestyle="--", linewidth=1)
    axes[2].set(xlabel=f"PSNR({final}) - PSNR(200), dB", ylabel="Image count", title="Paired change on 68 images")
    for ax in axes:
        ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(OUT / "overview.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4))
    axes[0].scatter(delta_energy, delta_psnr, c=np.where(delta_psnr < -.01, "#dc2626", "#2563eb"), s=23, alpha=.8)
    axes[0].axhline(0, color="gray", linewidth=.7)
    axes[0].axvline(0, color="gray", linewidth=.7)
    axes[0].set_xscale("symlog", linthresh=1e-8)
    axes[0].set(xlabel=f"Objective change / pixel (200 to {final})", ylabel="PSNR change (dB)", title="Does a lower objective give higher PSNR?")
    for name in psnr.index:
        axes[1].plot(zoom, psnr.loc[name, zoom]-psnr.loc[name, final], color="gray", alpha=.15, linewidth=.7)
    axes[1].plot(zoom, psnr[zoom].mean()-psnr[final].mean(), color="#2563eb", linewidth=2, label="Mean")
    axes[1].axhline(0, color="black", linewidth=.7)
    axes[1].set(xscale="log", xlabel="AdaGD loop budget (50 onward)", ylabel="PSNR(k) - PSNR(final), dB", title="Individual image trajectories")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "individual_changes.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
