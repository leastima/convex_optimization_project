"""Replay a grid-checked gradient-accuracy stopping policy on fixed trajectories.

Choose tolerance using Set12 only, then score BSD68. This uses recorded float32
gradients and is not a rigorous interval-arithmetic certificate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_sweep import ROOT, load_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="Model setup device; all policy evaluation is table replay.")
    parser.add_argument("--input", type=Path, default=ROOT / "results/iteration_sweep_bsd68_set12")
    parser.add_argument("--output", type=Path, default=ROOT / "results/accuracy_stopping_replay")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        raise RuntimeError("Refusing to overwrite completed policy evaluation")
    manifest = json.loads((args.input / "manifest.json").read_text())
    assert manifest["completed"] and manifest["image_count"] == 80
    assert 2000 in manifest["budgets"], "This comparison requires the complete 2000-budget trace"
    assert manifest["lambda"] == 11.31370849898476 and manifest["mu"] == 16.
    frame = pd.read_csv(args.input / "checkpoints.csv")
    frame = frame[frame.budget.isin(manifest["budgets"]) & (frame.budget > 0)].copy()
    _, inputs = load_inputs(args.device)
    norms = {(split, name): noisy.double().square().sum().item()/noisy.numel()
             for split, name, _, noisy in inputs}
    # rel_gradient=||g||/||y||; F is 1-strongly convex, so the objective
    # suboptimality per pixel is bounded by ||g||^2/(2*N), in exact arithmetic.
    frame["gap_bound_per_pixel"] = [.5*r.relative_gradient_norm**2*norms[(r.split, r.filename)]
                                    for r in frame.itertuples()]
    epsilons = sorted([coefficient*10.**power for power in range(-12, -2) for coefficient in [1., 3.]])
    def select(split, epsilon):
        rows = []
        for name, image in frame[frame.split == split].groupby("filename"):
            image = image.sort_values("budget")
            hit = image[image.gap_bound_per_pixel <= epsilon]
            row = (hit.iloc[0] if len(hit) else image.iloc[-1]).to_dict()
            row["threshold_reached"] = bool(len(hit))
            rows.append(row)
        return pd.DataFrame(rows).set_index("filename").sort_index()
    validation = [{"epsilon_per_pixel": epsilon,
                   "mean_validation_psnr_db": float(select("validation", epsilon).psnr_db.mean())}
                  for epsilon in epsilons]
    table = pd.DataFrame(validation)
    best = table.loc[table.mean_validation_psnr_db.idxmax()]
    epsilon = float(best.epsilon_per_pixel)
    choice = {"epsilon_per_pixel": epsilon, "mean_validation_psnr_db": float(best.mean_validation_psnr_db),
              "chosen_on": "Set12 only", "test_scores_used_for_selection": False,
              "checking_grid": [k for k in manifest["budgets"] if k > 0]}
    # Persist validation-only choice before reading test outcomes for this policy.
    table.to_csv(args.output / "validation_candidates.csv", index=False)
    (args.output / "validation_choice.json").write_text(json.dumps(choice, indent=2)+"\n")
    test = select("test", epsilon)
    statuses = pd.DataFrame(json.loads((args.input / "image_status.json").read_text()))
    loops = statuses[statuses.split == "test"].set_index("filename").actual_loops
    test["solver_gradient_calls"] = np.minimum(test.budget, loops.loc[test.index])+1
    checking_grid = np.asarray(choice["checking_grid"])
    test["additional_grid_gradient_checks"] = [int((checking_grid <= k).sum()) for k in test.budget]
    test["naive_total_gradient_calls"] = test.solver_gradient_calls+test.additional_grid_gradient_checks
    reference = frame[(frame.split == "test") & (frame.budget == 2000)].set_index("filename").sort_index()
    original = frame[(frame.split == "test") & (frame.budget == 200)].set_index("filename").sort_index()
    fixed = frame[(frame.split == "test") & (frame.budget == 150)].set_index("filename").sort_index()
    test["gain_over_200_db"] = test.psnr_db-original.psnr_db
    test["gain_over_long_budget_db"] = test.psnr_db-reference.psnr_db
    test["gain_over_fixed_150_db"] = test.psnr_db-fixed.psnr_db
    test.to_csv(args.output / "test_per_image.csv")
    summary = {"validation_choice": choice, "test_count": len(test),
               "mean_test_psnr_db": float(test.psnr_db.mean()),
               "mean_gain_over_200_db": float(test.gain_over_200_db.mean()),
               "mean_gain_over_long_budget_db": float(test.gain_over_long_budget_db.mean()),
               "mean_gain_over_fixed_150_db": float(test.gain_over_fixed_150_db.mean()),
               "mean_solver_gradient_calls": float(test.solver_gradient_calls.mean()),
               "mean_additional_grid_gradient_checks": float(test.additional_grid_gradient_checks.mean()),
               "mean_naive_total_gradient_calls": float(test.naive_total_gradient_calls.mean()),
               "median_stop_budget": float(test.budget.median()),
               "images_threshold_not_reached": int((~test.threshold_reached).sum()),
               "scope": "Replay of one fixed-noise Set12/BSD68 trace, using only the preregistered checking grid. Not every-iteration monitoring or a multiple-noise validation.",
               "cost": "Solver gradient calls only; extra checks at grid points and wall time have not been benchmarked.",
               "numerics": "Bounds use recorded float32 gradients, with a float64 normalization factor; interpret as an accuracy proxy, not a rigorous numerical certificate."}
    rng = np.random.default_rng(20261127)
    for column in ["gain_over_200_db", "gain_over_long_budget_db", "gain_over_fixed_150_db"]:
        values = test[column].to_numpy()
        means = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
        summary[column+"_image_bootstrap_95pct_ci"] = np.quantile(means, [.025, .975]).tolist()
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
