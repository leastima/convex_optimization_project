"""Compare paired full training runs with 2 versus 20 power iterations.

Test both final checkpoints using reproduce_denoising.py before calling this
script. Image bootstrap intervals do not quantify training-seed uncertainty.
"""
import argparse
import hashlib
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


def training_curve(steps, count, name):
    data = steps.assign(total_loss=steps.loss + .002 * 25 * steps.tv2,
                        L_at_floor=steps.lipschitz <= .1 + 1e-7)
    curve = data.groupby("epoch").agg(data_loss=("loss", "mean"),
                                      total_loss=("total_loss", "mean"),
                                      mean_training_L=("lipschitz", "mean"),
                                      fraction_L_at_floor=("L_at_floor", "mean")).reset_index()
    return curve.assign(training_power_iterations=count, run_name=name)


def run_record(count, name, steps, evaluation, manifest, scores):
    total_loss = steps.loss + .002 * 25 * steps.tv2
    at_floor = steps.lipschitz <= .1 + 1e-7
    return {"training_power_iterations": count, "run_name": name,
            "mean_bsd68_psnr_db": float(scores.psnr_db.mean()),
            "mean_bsd68_ssim": float(scores.ssim.mean()),
            "test_calibrated_L": evaluation["lipschitz_bound"],
            "last_logged_training_L": float(steps.lipschitz.iloc[-1]),
            "last_100_batch_data_loss": float(steps.loss.tail(100).mean()),
            "last_100_batch_total_loss": float(total_loss.tail(100).mean()),
            "fraction_training_L_at_floor": float(at_floor.mean()),
            "last_epoch_fraction_L_at_floor": float(at_floor[steps.epoch == steps.epoch.max()].mean()),
            "last_logged_mu": float(steps.mu.iloc[-1]),
            "training_wall_seconds": manifest["elapsed_seconds"],
            "checkpoint_sha256": manifest["final_checkpoint_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "results/lipschitz_training_comparison_seed43")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Write the predefined protocol before training; do not analyze scores.")
    args = parser.parse_args()
    out = args.input
    if args.prepare_only:
        out.mkdir(parents=True, exist_ok=True)
        template = Path(__file__).with_name("lipschitz_training_protocol.json").read_text()
        destination = out / "protocol.json"
        if destination.exists() and json.loads(destination.read_text()) != json.loads(template):
            raise RuntimeError("An existing experiment has a different protocol")
        destination.write_text(template)
        print(f"Prepared protocol: {destination}")
        return
    protocol = json.loads((out / "protocol.json").read_text())
    counts = protocol["training_power_iterations"]
    assert counts == [2, 20]
    manifests, evaluations, frames, curves, records, configs = {}, {}, {}, {}, [], []
    reference_noise = None
    for count in counts:
        directory = ROOT / "scratch_models" / protocol["runs"][str(count)]
        manifest = json.loads((directory / "run_manifest.json").read_text())
        evaluation = json.loads((out / f"eval_pi{count}/summary.json").read_text())
        scores = pd.read_csv(out / f"eval_pi{count}/per_image.csv").set_index("filename").sort_index()
        steps = pd.read_csv(directory / "training_steps.csv")
        config = json.loads((directory / "config.json").read_text())
        assert manifest["completed"] and manifest["seed"] == protocol["seed"]
        assert manifest["training_lipschitz_power_iterations"] == count
        assert not manifest["pretrained_weights_loaded"] and manifest["smoke_batches"] is None
        assert manifest["epoch_indices"] == protocol["epochs"]
        assert len(steps) == protocol["expected_total_batches"]
        assert steps.groupby("epoch").size().eq(protocol["expected_batches_per_epoch"]).all()
        assert evaluation["count"] == len(scores) == scores.index.nunique() == 68
        assert evaluation["noise_device"] == "cpu" and evaluation["seed_torch"] == 0
        assert evaluation["weights_source"] == "local_training"
        assert evaluation["model"] == "Sigma_25_t_1" and evaluation["mode"] == "tsteps"
        checkpoint = directory / "checkpoints/checkpoint_10.pth"
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == manifest["final_checkpoint_sha256"] == evaluation["checkpoint_sha256"]
        noise = np.load(out / f"eval_pi{count}/first_image_arrays.npz")["noisy"]
        if reference_noise is None:
            reference_noise = noise
        else:
            assert np.array_equal(reference_noise, noise)
        config.pop("exp_name")
        config["training_options"].pop("lipschitz_power_iterations")
        configs.append(config)
        curve = training_curve(steps, count, protocol["runs"][str(count)])
        records.append(run_record(count, protocol["runs"][str(count)], steps, evaluation, manifest, scores))
        manifests[count], evaluations[count], frames[count], curves[count] = manifest, evaluation, scores, curve
    assert configs[0] == configs[1], "An additional training configuration changed"
    for key in ["initial_model_and_power_vector_sha256", "training_patch_manifest_sha256",
                "training_script_sha256", "epoch_first_noisy_batch_sha256", "device", "torch", "official_commit"]:
        assert manifests[2][key] == manifests[20][key], key
    assert set(manifests[2]["epoch_first_noisy_batch_sha256"]) == {str(i) for i in protocol["epochs"]}
    assert frames[2].index.equals(frames[20].index)
    assert (frames[2].noisy_psnr_db-frames[20].noisy_psnr_db).abs().max() < 1e-6
    paired = pd.DataFrame({"pi2_psnr_db": frames[2].psnr_db,
                           "pi20_psnr_db": frames[20].psnr_db})
    paired["difference_pi20_minus_pi2_db"] = paired.pi20_psnr_db-paired.pi2_psnr_db
    delta = paired.difference_pi20_minus_pi2_db.to_numpy()
    rng = np.random.default_rng(20261127)
    means = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
    summary = {"protocol": protocol, "pairing_checks_passed": True, "per_run": records,
               "mean_psnr_difference_pi20_minus_pi2_db": float(delta.mean()),
               "median_psnr_difference_db": float(np.median(delta)),
               "image_bootstrap_95pct_ci_db": np.quantile(means, [.025, .975]).tolist(),
               "images_improved": int((delta > 0).sum()),
               "images_declined": int((delta < 0).sum()),
               "min_per_image_difference_db": float(delta.min()),
               "max_per_image_difference_db": float(delta.max()),
               "limitations": ["One paired training seed; image bootstrap is conditional on these two trained models and one fixed test-noise realization.",
                               "Training normalization changes the differentiable finite-step predictor, not just optimizer convergence speed.",
                               "Both variants retain the original 0.1 floor and 20x20 training grid; 20 iterations is not a certified true Lipschitz constant.",
                               "Concurrent training wall times are descriptive, not controlled speed benchmarks."]}
    diagnostic = out / "mps_repeatability_diagnostic.json"
    if diagnostic.exists():
        summary["short_mps_repeatability_diagnostic"] = json.loads(diagnostic.read_text())
        summary["limitations"].append(
            "Same-seed eight-batch MPS repetitions were not bitwise identical. This single full-training pair does not isolate its final-score numerical variability.")
    control = protocol.get("repeat_control")
    if control and (out / control["evaluation_directory"] / "summary.json").exists():
        directory = ROOT / "scratch_models" / control["run_name"]
        result = out / control["evaluation_directory"]
        manifest = json.loads((directory / "run_manifest.json").read_text())
        evaluation = json.loads((result / "summary.json").read_text())
        scores = pd.read_csv(result / "per_image.csv").set_index("filename").sort_index()
        steps = pd.read_csv(directory / "training_steps.csv")
        assert manifest["completed"] and manifest["training_lipschitz_power_iterations"] == 2
        assert len(steps) == protocol["expected_total_batches"]
        assert steps.groupby("epoch").size().eq(protocol["expected_batches_per_epoch"]).all()
        config = json.loads((directory / "config.json").read_text())
        config.pop("exp_name")
        config["training_options"].pop("lipschitz_power_iterations")
        assert config == configs[0]
        for key in ["seed", "epoch_indices", "initial_model_and_power_vector_sha256",
                    "training_patch_manifest_sha256", "training_script_sha256",
                    "epoch_first_noisy_batch_sha256", "device", "torch", "official_commit"]:
            assert manifest[key] == manifests[2][key], key
        assert hashlib.sha256((directory / "checkpoints/checkpoint_10.pth").read_bytes()).hexdigest() == manifest["final_checkpoint_sha256"] == evaluation["checkpoint_sha256"]
        assert evaluation["count"] == len(scores) == scores.index.nunique() == 68
        assert evaluation["noise_device"] == "cpu" and evaluation["seed_torch"] == 0
        assert evaluation["weights_source"] == "local_training" and evaluation["mode"] == "tsteps"
        assert evaluation["model"] == "Sigma_25_t_1"
        assert frames[2].index.equals(scores.index)
        assert (frames[2].noisy_psnr_db-scores.noisy_psnr_db).abs().max() < 1e-6
        assert np.array_equal(reference_noise, np.load(result / "first_image_arrays.npz")["noisy"])
        paired["pi2_repeat_psnr_db"] = scores.psnr_db
        paired["pi2_repeat_minus_pi2_db"] = scores.psnr_db-frames[2].psnr_db
        paired["pi20_minus_pi2_repeat_db"] = frames[20].psnr_db-scores.psnr_db
        records.append(run_record(2, control["run_name"], steps, evaluation, manifest, scores))
        curves["repeat"] = training_curve(steps, 2, control["run_name"])
        summary["same_count_repeat_control"] = {
            "pairing_checks_passed": True, "mean_bsd68_psnr_db": float(scores.psnr_db.mean()),
            "mean_repeat_minus_original_pi2_db": float(paired.pi2_repeat_minus_pi2_db.mean()),
            "mean_pi20_minus_repeat_pi2_db": float(paired.pi20_minus_pi2_repeat_db.mean()),
            "checkpoint_sha256": manifest["final_checkpoint_sha256"],
            "training_wall_seconds": manifest["elapsed_seconds"],
            "note": "One independent same-seed PI2 repeat diagnoses numerical/run variability; it is not a precise population-variance estimate."}
    probes_path = out / "fixed_probe_epochs.csv"
    if probes_path.exists():
        probes = pd.read_csv(probes_path)
        assert len(probes) == len(counts) * len(protocol["epochs"])
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
        final_validation = []
        for count, color in [(2, "#2563eb"), (20, "#d97706")]:
            name = protocol["runs"][str(count)]
            data = probes[probes.run_name == name].sort_values("epoch_index")
            assert data.epoch_index.tolist() == protocol["epochs"]
            assert data.seed.eq(protocol["seed"]).all()
            axes[0].plot(data.passes, data.fixed_probe_total_loss, marker="o", color=color, label=f"PI={count}")
            axes[1].plot(data.passes, data.fixed_validation_psnr_db, marker="o", color=color, label=f"PI={count}")
            final_validation.append({"training_power_iterations": count,
                                     "final_set12_fixed_noise_psnr_db": float(data.fixed_validation_psnr_db.iloc[-1]),
                                     "final_probe_saved_training_L": float(data.saved_training_L.iloc[-1]),
                                     "final_probe_calibrated_test_L": float(data.calibrated_test_L.iloc[-1])})
        axes[0].set(xlabel="Training passes", ylabel="Fixed-probe objective", title="Same 512 training probes; saved L")
        axes[1].set(xlabel="Training passes", ylabel="Mean Set12 PSNR (dB)", title="Fixed noise; common test calibration")
        for ax in axes:
            ax.grid(alpha=.15)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / "fixed_validation_curves.png", dpi=160)
        plt.close(fig)
        summary["fixed_validation_final"] = final_validation
    pd.DataFrame(records).to_csv(out / "run_comparison.csv", index=False)
    paired.to_csv(out / "paired_per_image.csv")
    pd.concat(curves.values()).to_csv(out / "training_by_epoch.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for key, color, label in [(2, "#2563eb", "PI=2 (A)"), (20, "#d97706", "PI=20"),
                              ("repeat", "#059669", "PI=2 (B)")]:
        if key not in curves:
            continue
        data = curves[key]
        axes[0].plot(data.epoch+1, data.total_loss, marker="o", color=color, label=label)
        axes[1].plot(data.epoch+1, data.fraction_L_at_floor, marker="o", color=color, label=label)
    axes[0].set(xlabel="Training passes", ylabel="Mean minibatch objective", title="Original training objective")
    axes[0].legend()
    axes[1].set(xlabel="Training passes", ylabel="Fraction of batches", ylim=(-.03, 1.03), title="Training L clipped to 0.1")
    values = [record["mean_bsd68_psnr_db"] for record in records]
    labels = ["PI2 (A)", "PI20", "PI2 (B)"][:len(values)]
    axes[2].scatter(range(len(values)), values, c=["#2563eb", "#d97706", "#059669"][:len(values)], s=60)
    for i, value in enumerate(values):
        axes[2].annotate(f"{value:.5f}", (i, value), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    axes[2].set(xticks=range(len(values)), xticklabels=labels, xlim=(-.4, len(values)-.6),
                ylim=(min(values)-.025, max(values)+.03), ylabel="Mean PSNR (dB)",
                title=f"Final BSD68; same seed{protocol['seed']}")
    for ax in axes:
        ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
