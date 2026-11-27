"""Describe three training repeats, with fixed test inputs and no test tuning."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {42: ("Scratch_Sigma_25_t_1", "scratch_sigma25_t1_bsd68"),
        43: ("Scratch_Sigma_25_t_1_seed43", "scratch_sigma25_t1_seed43_bsd68"),
        44: ("Scratch_Sigma_25_t_1_seed44", "scratch_sigma25_t1_seed44_bsd68")}


def main():
    out = ROOT / "results/training_seed_variance"
    out.mkdir(parents=True, exist_ok=True)
    records, frames = [], {}
    reference_noise = None
    for seed, (name, evaluation) in RUNS.items():
        run = ROOT / "scratch_models" / name
        result = ROOT / "results" / evaluation
        manifest = json.loads((run / "run_manifest.json").read_text())
        summary = json.loads((result / "summary.json").read_text())
        scores = pd.read_csv(result / "per_image.csv").set_index("filename").sort_index()
        assert manifest["completed"] and manifest["seed"] == seed and not manifest["pretrained_weights_loaded"]
        assert manifest["final_checkpoint_sha256"] == summary["checkpoint_sha256"]
        assert len(scores) == scores.index.nunique() == summary["count"] == 68
        noise = np.load(result / "first_image_arrays.npz")["noisy"]
        if reference_noise is None:
            reference_noise = noise
        else:
            assert np.array_equal(reference_noise, noise)
        if frames:
            previous = next(iter(frames.values()))
            assert scores.index.equals(previous.index)
            assert max(abs(scores.noisy_psnr_db-previous.noisy_psnr_db)) < 1e-6
        steps = pd.read_csv(run / "training_steps.csv")
        assert len(steps) == 20482
        records.append({"seed": seed, "psnr_db": summary["mean_psnr_db"], "ssim": summary["mean_ssim"],
                        "last_100_batch_data_loss": steps.loss.tail(100).mean(),
                        "final_mu": steps.mu.iloc[-1], "training_seconds": manifest["elapsed_seconds"],
                        "checkpoint_sha256": summary["checkpoint_sha256"]})
        frames[seed] = scores
    table = pd.DataFrame(records)
    table.to_csv(out / "seed_results.csv", index=False)
    values = table.psnr_db.values
    per_image = pd.DataFrame({str(seed): frame.psnr_db for seed, frame in frames.items()})
    per_image["mean_psnr_db"] = per_image.mean(axis=1)
    per_image["sample_std_db"] = per_image[[str(seed) for seed in RUNS]].std(axis=1, ddof=1)
    per_image.to_csv(out / "per_image_seed_variation.csv")
    info = {"training_seeds": list(RUNS), "configuration": "sigma25, t1, full dataset, original Adam and epoch indices0..10",
            "per_seed": records, "mean_psnr_db": float(values.mean()),
            "sample_standard_deviation_db": float(values.std(ddof=1)),
            "sample_variance_db_squared": float(values.var(ddof=1)),
            "range_db": float(np.ptp(values)), "min_psnr_db": float(values.min()), "max_psnr_db": float(values.max()),
            "same_test_input_checks_passed": True,
            "scope": "Joint training randomness: initialization, order, training noise. It does not isolate initialization alone.",
            "limitations": ["Three seeds are a pilot estimate, not a precise population variance estimate.",
                            "One sigma25 test-noise realization; test noise is held fixed across models.",
                            "Seeds43/44 trained concurrently; their wall times are not optimizer speed benchmarks.",
                            "Author weights are a reference, not a fourth same-environment training seed."]}
    (out / "summary.json").write_text(json.dumps(info, indent=2)+"\n")
    probe = pd.read_csv(out / "fixed_probe_epochs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    colors = {42: "#2563eb", 43: "#059669", 44: "#d97706"}
    for seed in RUNS:
        data = probe[probe.seed == seed]
        axes[0].plot(data.passes, data.fixed_probe_total_loss, marker="o", markersize=3, color=colors[seed], label=f"Seed {seed}")
        axes[1].plot(data.passes, data.fixed_validation_psnr_db, marker="o", markersize=3, color=colors[seed])
        axes[2].scatter(seed, table.loc[table.seed == seed, "psnr_db"], color=colors[seed], s=45)
    axes[0].set(xlabel="Training passes", ylabel="Fixed-probe loss", title="Same 512 training probes")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Training passes", ylabel="PSNR (dB)", title="Fixed Set12 noise; test calibration")
    axes[2].axhline(values.mean(), linestyle="--", color="gray", linewidth=1)
    axes[2].set(xlabel="Training seed", ylabel="BSD68 PSNR (dB)", title=f"Final test: sample SD = {values.std(ddof=1):.4f} dB", xticks=[42, 43, 44])
    for ax in axes:
        ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(out / "seed_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    dynamics = pd.read_csv(ROOT / "scratch_models/Scratch_Sigma_25_t_1_seed43/parameter_dynamics.csv")
    for group, data in dynamics.groupby("parameter_group"):
        if group == "lambda":
            continue  # Upstream t1 does not depend on lambda.
        early = data[data.step < 20]
        axes[0].plot(early.step, early.gradient_norm, marker="o", markersize=3, label=group)
        valid = data[(data.step > 0) & data.relative_update_norm.notna()]
        axes[1].plot(valid.step, valid.relative_update_norm, linewidth=1, label=group)
    axes[0].set_yscale("symlog", linthresh=1e-3)
    axes[0].set(xlabel="Training update", ylabel="Raw parameter-group gradient norm", title="Zero spline initialization: gradient onset")
    axes[1].set(xscale="log", yscale="log", xlabel="Training update", ylabel="Update norm / parameter norm", title="Relative parameter updates (seed43)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(out / "parameter_dynamics.png", dpi=160)
    plt.close(fig)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
