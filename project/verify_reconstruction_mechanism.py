"""Check reconstruction-error reasoning with a frozen CPU float64 objective.

Uses saved trajectories for three images plus one prespecified improving case.
Ground truth is diagnostic only. Reference solves and line searches never use it.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from iteration_sweep import ROOT, StableObjective, load_inputs, utils


def value_and_grad(objective, x, noisy):
    variable = x.detach().requires_grad_(True)
    value = .5*(variable-noisy).square().sum() + objective.lmbd/objective.mu * objective.regularizer(objective.mu*variable)
    gradient, = torch.autograd.grad(value, variable)
    return value.item(), gradient.detach()


def metrics(objective, x, noisy, clean):
    value, gradient = value_and_grad(objective, x, noisy)
    error = x-clean
    rms = gradient.norm().item()/np.sqrt(x.numel())
    rmse = error.square().mean().sqrt().item()
    # Strong convexity m=1 gives ||x-x*|| <= ||grad F(x)||.
    # Reverse triangle inequality then bounds the optimizer's true RMSE.
    return {"objective": value, "psnr_db": -20*np.log10(rmse),
            "gradient_rms": rms, "gap_upper_bound_per_pixel": .5*rms*rms,
            "optimizer_psnr_lower_bound_db": -20*np.log10(rmse+rms),
            "optimizer_psnr_upper_bound_db": -20*np.log10(max(rmse-rms, 1e-30)),
            "gradient_dot_error": (gradient*error).sum().item(),
            "error_directional_derivative_along_negative_gradient": -(gradient*error).sum().item()}


def reference_solve(objective, start, noisy, max_iter):
    variable = start.detach().clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([variable], lr=1., max_iter=max_iter, max_eval=max_iter*2,
                                  tolerance_grad=1e-10, tolerance_change=1e-14,
                                  history_size=20, line_search_fn="strong_wolfe")
    calls = 0
    def closure():
        nonlocal calls
        optimizer.zero_grad()
        value = .5*(variable-noisy).square().sum() + objective.lmbd/objective.mu * objective.regularizer(objective.mu*variable)
        value.backward()
        calls += 1
        return value
    optimizer.step(closure)
    return variable.detach(), calls


def backtracking_gd(objective, start, noisy, clean, max_iter):
    x = start.clone()
    step = .01
    rows = []
    for k in range(max_iter):
        value, gradient = value_and_grad(objective, x, noisy)
        alpha = min(step*1.5, .01)
        for trial in range(40):
            candidate = x-alpha*gradient
            trial_value = objective(candidate, noisy)
            if trial_value <= value-1e-4*alpha*gradient.square().sum().item()+1e-12:
                break
            alpha *= .5
        else:
            raise RuntimeError("Backtracking failed")
        x = candidate.detach()
        step = alpha
        if k in [0, 4, 19, 49, 99, max_iter-1]:
            rows.append({"gd_steps_after_saved_200": k+1, "step_size": alpha,
                         **metrics(objective, x, noisy, clean)})
    return x, rows


def write_summary(output, protocol, records):
    comparisons = []
    for name in protocol["cases"]:
        old = next(r for r in records if r["image"] == name and r["point"] == "saved_200")
        ref = next(r for r in records if r["image"] == name and r["point"] == "float64_reference")
        comparisons.append({"image": name, "psnr_200_db": old["psnr_db"],
                            "reference_psnr_db": ref["psnr_db"],
                            "reference_minus_200_db": ref["psnr_db"]-old["psnr_db"],
                            "reference_gradient_rms": ref["gradient_rms"],
                            "optimizer_psnr_interval_width_db": ref["optimizer_psnr_upper_bound_db"]-ref["optimizer_psnr_lower_bound_db"]})
    protocol["per_image_results"] = comparisons
    pd.DataFrame(comparisons).to_csv(output / "reference_comparison.csv", index=False)
    (output / "summary.json").write_text(json.dumps(protocol, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-device", default="cpu")
    parser.add_argument("--frames", type=Path, default=ROOT / "results/iteration_sweep_bsd68_set12")
    parser.add_argument("--output", type=Path, default=ROOT / "results/reconstruction_mechanism_verification")
    parser.add_argument("--reference-max-iter", type=int, default=100)
    parser.add_argument("--gd-steps", type=int, default=150)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        raise RuntimeError("Refusing to overwrite completed verification")
    torch.set_num_threads(4)
    started = time.perf_counter()
    model, inputs = load_inputs(args.snapshot_device)
    objective = StableObjective(model, 11.31370849898476, 16.)
    lookup = {name: (clean.double(), noisy.double()) for split, name, clean, noisy in inputs if split == "test"}
    snapshot = {"layers": objective.layers, "coefficients": objective.coeff,
                "grid": objective.delta, "lambda": objective.lmbd, "mu": objective.mu}
    torch.save(snapshot, args.output / "frozen_operator.pt")
    protocol = {"model": "official Sigma_25_t_10", "lambda": objective.lmbd, "mu": objective.mu,
                "snapshot_device": args.snapshot_device, "optimization_device_dtype": "CPU float64",
                "cases": ["test023.png", "test001.png", "test068.png", "test066.png"],
                "case_selection": "Three previously cached examples plus the largest increasing-PSNR case from the existing sweep; diagnostic selection, not a representative sample.",
                "reference": "L-BFGS strong-Wolfe, initialized at saved long-iteration point; certify achieved accuracy using strong convexity, not iteration count.",
                "ground_truth": "Scoring, alignment, and error decomposition only; never used by the solver or line search.",
                "operator_note": "Freeze effective float32 convolution weights and constrained coefficients before conversion to float64.",
                "numerical_note": "Bounds use exact-arithmetic theory with float64 gradients; not interval-arithmetic certificates.",
                "reference_max_iter": args.reference_max_iter, "gd_steps": args.gd_steps}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    records, local_steps, decompositions = [], [], []
    for name in protocol["cases"]:
        clean, noisy = lookup[name]
        file = args.frames / f"frames_{Path(name).stem}.npz"
        if file.exists():
            cache = np.load(file)
            assert np.array_equal(cache["noisy"], noisy.float().numpy())
            x200 = torch.from_numpy(cache["k_200"].astype("float64"))
            xlong = torch.from_numpy(cache["k_2000"].astype("float64"))
        else:
            # The improving case was not one of the originally saved frames.
            y = noisy.float().to(args.snapshot_device)
            with torch.no_grad():
                a, _ = utils.AdaGD(y, model, lmbd=objective.lmbd, mu=objective.mu, max_iter=200, tol=0.)
                b, _ = utils.AdaGD(y, model, lmbd=objective.lmbd, mu=objective.mu, max_iter=2000, tol=0.)
            x200, xlong = a.cpu().double(), b.cpu().double()
            np.savez_compressed(args.output / f"frames_{Path(name).stem}.npz",
                                clean=clean.numpy(), noisy=noisy.numpy(), k_200=x200.numpy(), k_2000=xlong.numpy())
        # Verify the same potential, adjoint and gradient before optimizing.
        value, g = value_and_grad(objective, x200, noisy)
        manual = x200-noisy+objective.lmbd*objective.gradient(objective.mu*x200)
        relative = (g-manual).norm().item()/max(g.norm().item(), 1e-30)
        assert relative < 1e-8, relative
        direction = torch.linspace(-1, 1, x200.numel()).reshape_as(x200).double()
        direction /= direction.norm()
        fd = (objective(x200+1e-4*direction, noisy)-objective(x200-1e-4*direction, noisy))/(2e-4)
        assert abs(fd-(g*direction).sum().item()) < 1e-5
        before = metrics(objective, x200, noisy, clean)
        for alpha in [1e-4, 1e-3, 3e-3]:
            m = metrics(objective, x200-alpha*g, noisy, clean)
            local_steps.append({"image": name, "alpha": alpha,
                                "objective_change": m["objective"]-before["objective"],
                                "psnr_change_db": m["psnr_db"]-before["psnr_db"]})
        reference, calls = reference_solve(objective, xlong, noisy, args.reference_max_iter)
        for label, x in [("saved_200", x200), ("saved_2000_budget", xlong), ("float64_reference", reference)]:
            records.append({"image": name, "point": label, **metrics(objective, x, noisy, clean)})
        a, b = x200-reference, reference-clean
        decompositions.append({"image": name,
            "optimization_error_squared": a.square().sum().item(),
            "reference_estimation_error_squared": b.square().sum().item(),
            "cross_term": 2*(a*b).sum().item(),
            "early_reconstruction_error_squared": (x200-clean).square().sum().item(),
            "reference_closure_calls": calls})
        if name == "test023.png":
            gd, gd_rows = backtracking_gd(objective, x200, noisy, clean, args.gd_steps)
            pd.DataFrame(gd_rows).to_csv(args.output / "backtracking_gd_trace.csv", index=False)
            records.append({"image": name, "point": "backtracking_gd_from_200", **metrics(objective, gd, noisy, clean)})
            # Independent reference start tests agreement, without using truth.
            other, count = reference_solve(objective, x200, noisy, args.reference_max_iter)
            records.append({"image": name, "point": "float64_reference_from_200", **metrics(objective, other, noisy, clean)})
            protocol["two_start_reference_rms_distance"] = (other-reference).norm().item()/np.sqrt(reference.numel())
        pd.DataFrame(records).to_csv(args.output / "points.csv", index=False)
        pd.DataFrame(local_steps).to_csv(args.output / "local_step_checks.csv", index=False)
        pd.DataFrame(decompositions).to_csv(args.output / "error_decomposition.csv", index=False)
        ref = records[-1] if name != "test023.png" else next(r for r in records if r["image"]==name and r["point"]=="float64_reference")
        print(json.dumps({"image": name, "psnr200": before["psnr_db"], "reference_psnr": ref["psnr_db"],
                          "reference_gradient_rms": ref["gradient_rms"], "reference_calls": calls,
                          "elapsed_seconds": time.perf_counter()-started}), flush=True)
    protocol["completed"] = True
    protocol["elapsed_seconds"] = time.perf_counter()-started
    write_summary(args.output, protocol, records)
    print("VERIFICATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
