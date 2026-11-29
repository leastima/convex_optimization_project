"""Paired development pilot: gradient loss vs gradient-conditioned convex R.

Fixed lambda/mu, shared checkpoint/data/noise/budget. Full Set12 uses one
prespecified noise; four prespecified diagnostic images repeat a second noise.
All restoration results are fully solved and checked in CPU float64.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".mplconfig"))
sys.path.insert(0, str(ROOT/"official"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models.utils import build_model
from compare_newton_cg import synchronize
from experiment_spatial_weights import solve, make_weights
from scan_regional_lambda import batched_solve, inputs
from probe_gradient_aware_training import spatial_gradient
from structure_aware_crr import PotentialBank, FixedBankObjective, edge_and_gates, guide_gradient, scale_projection, verify_structure


def load_original(device):
    directory = ROOT/"official/trained_models/Sigma_25_t_10"
    checkpoint = torch.load(directory/"checkpoints/checkpoint_10.pth", map_location="cpu", weights_only=False)
    config = json.loads((directory/"config.json").read_text())
    model, _ = build_model(copy.deepcopy(config))
    model.load_state_dict(checkpoint["state_dict"])
    model.u = checkpoint["u"].detach().clone()
    return model.to(device), config


def train_seed(original, snapshot, args, seed):
    directory = args.output/f"seed{seed}"
    directory.mkdir(exist_ok=True)
    models = {"ordinary": PotentialBank(original), "gradient_loss": PotentialBank(original),
              "conditional": PotentialBank(original, banks=3)}
    models = {name: model.to(args.device).train() for name, model in models.items()}
    optimizers = {name: torch.optim.Adam([
        {"params": model.conv_layer.parameters(), "lr": 2e-5},
        {"params": model.activations.parameters(), "lr": 1e-6}]) for name, model in models.items()}
    patches = np.load(ROOT/"training_data/bsd400_patches_40_stride10.npy", mmap_mode="r")
    indexes = np.random.default_rng(seed).choice(len(patches), args.steps*args.batch_size, replace=False)
    generator = torch.Generator().manual_seed(seed+1)
    frozen = FixedBankObjective(snapshot, args.device, torch.float32)
    rows = []
    before = time.perf_counter()
    for step in range(args.steps):
        began = time.perf_counter()
        indexes_batch = indexes[step*args.batch_size:(step+1)*args.batch_size]
        clean = torch.from_numpy(np.array(patches[indexes_batch], copy=True)).to(args.device)
        noisy = clean+25/255*torch.randn(clean.shape, generator=generator).to(args.device)
        with torch.no_grad():
            guide, _ = batched_solve(frozen, noisy, noisy, target=0., maximum=200)
        _, gates_cpu, _ = edge_and_gates(guide, args.gate_scale)
        gates = gates_cpu.to(device=args.device, dtype=torch.float32)
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad()
            output = model.reconstruct(noisy, gates if name == "conditional" else None, steps=args.horizon)
            data_loss = F.l1_loss(output, clean)
            gradient_loss = F.l1_loss(spatial_gradient(output)[..., 3:-3, 3:-3],
                                      spatial_gradient(clean)[..., 3:-3, 3:-3])
            tv2 = model.tv2()
            loss = data_loss+(args.beta*gradient_loss if name == "gradient_loss" else 0.)+.05/1600*tv2
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {seed}/{name}/{step}")
            loss.backward()
            gradient_norm = sum(p.grad.square().sum() for p in model.parameters() if p.grad is not None).sqrt().item()
            if not math.isfinite(gradient_norm):
                raise RuntimeError("Nonfinite parameter gradient")
            optimizer.step()
            rows.append({"seed": seed, "step": step, "arm": name, "l1": data_loss.item(),
                         "gradient_fidelity": gradient_loss.item(), "tv2": tv2.item(),
                         "loss": loss.item(), "parameter_gradient_norm": gradient_norm})
        if step % 32 == 0 or step+1 == args.steps:
            pd.DataFrame(rows).to_csv(directory/"training_trace.csv", index=False)
            print(json.dumps({"training_seed": seed, "completed_steps": step+1,
                              "seconds": time.perf_counter()-before,
                              "last_losses": {row["arm"]: row["l1"] for row in rows[-3:]}}), flush=True)
    snapshots, checks = {}, {}
    for name, model in models.items():
        snapshots[name] = model.snapshot()
        checks[name] = verify_structure(snapshots[name])
        torch.save(snapshots[name], directory/f"{name}_frozen.pt")
        torch.save({"state_dict": model.cpu().state_dict(), "u": model.u.cpu(),
                    "banks": len(model.activations), "lambda": model.lmbd, "mu": model.mu}, directory/f"{name}_trainable.pt")
    projected, scalars, fit = scale_projection(snapshots["conditional"])
    snapshots["conditional_scale_only"] = projected
    torch.save({"snapshot": projected, "scalars": scalars}, directory/"conditional_scale_only.pt")
    (directory/"training_summary.json").write_text(json.dumps({"seed": seed, "steps": args.steps,
        "seconds": time.perf_counter()-before, "math_checks": checks,
        "index_hash": hashlib.sha256(indexes.tobytes()).hexdigest(), "scale_projection": fit}, indent=2)+"\n")
    return snapshots, scalars


def solve_verified(snapshot, noisy, start, args, gates=None, spatial=None, multiplier=1., capture=False):
    device_objective = FixedBankObjective(snapshot, args.device, torch.float32, gates, spatial, multiplier)
    y = noisy.float().to(args.device)
    with torch.no_grad():
        result, guide, timing = solve(device_objective, y, start.float().to(args.device),
                                      6e-6, 2200, capture)
    x, yd = result.cpu().double(), noisy.cpu().double()
    objective = FixedBankObjective(snapshot, "cpu", torch.float64, gates, spatial, multiplier)
    with torch.no_grad():
        residual = objective.gradient(x, yd).norm().item()/math.sqrt(x.numel())
    refined = False
    if residual > 1e-5:
        variable = x.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([variable], max_iter=160, max_eval=250, tolerance_grad=1e-10,
                              tolerance_change=1e-14, history_size=20, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            value = objective.value_tensor(variable, yd)
            value.backward()
            return value
        opt.step(closure)
        x = variable.detach()
        with torch.no_grad():
            residual = objective.gradient(x, yd).norm().item()/math.sqrt(x.numel())
        refined = True
    if residual > 1e-5:
        raise RuntimeError(f"Restoration precision failed: {residual}")
    return x, guide.cpu().double() if guide is not None else None, {
        **timing, "float64_gradient_rms": residual, "cpu_refined": refined}


def calibrate_gate_scale(snapshot, args):
    patches = np.load(ROOT/"training_data/bsd400_patches_40_stride10.npy", mmap_mode="r")
    indexes = np.random.default_rng(901).choice(len(patches), 32, replace=False)
    clean = torch.from_numpy(np.array(patches[indexes], copy=True))
    noisy = clean+25/255*torch.randn(clean.shape, generator=torch.Generator().manual_seed(902))
    objective = FixedBankObjective(snapshot, args.device, torch.float32)
    with torch.no_grad():
        guide, _ = batched_solve(objective, noisy.to(args.device), noisy.to(args.device), target=0., maximum=200)
    magnitude = guide_gradient(guide)[..., 6:-6, 6:-6]
    scale = float(np.quantile(magnitude.numpy(), .9))
    assert scale > 1e-8
    print(json.dumps({"training_calibrated_gradient_scale": scale}), flush=True)
    return scale, {"training_patch_count": 32, "selection_seed": 901, "noise_seed": 902,
                   "patch_indices_hash": hashlib.sha256(indexes.tobytes()).hexdigest(),
                   "quantile": .9, "excluded_border": 6, "scale": scale}


def score(x, clean, edge):
    squared = (x-clean.double()).square()
    valid = torch.ones_like(squared, dtype=torch.bool)
    valid[..., :6, :] = valid[..., -6:, :] = False
    valid[..., :, :6] = valid[..., :, -6:] = False
    lo, hi = torch.quantile(edge[valid], edge.new_tensor([.2, .8]))
    low, high = valid & (edge <= lo), valid & (edge >= hi)
    return {"psnr_db": -10*math.log10(squared.mean().item()), "mse": squared.mean().item(),
            "low_gradient_mse": squared[low].mean().item(), "high_gradient_mse": squared[high].mean().item()}


def append_score(rows, args, identity, method, model_seed, x, clean, edge, timing):
    row = {**identity, "method": method, "model_seed": model_seed, **score(x, clean, edge), **timing}
    rows.append(row)
    pd.DataFrame(rows).to_csv(args.output/"scores.csv", index=False)
    print(json.dumps({"evaluation": identity, "method": method, "model_seed": model_seed,
                      "psnr_db": row["psnr_db"], "rms": row["float64_gradient_rms"]}), flush=True)


def analyze(args, protocol):
    frame = pd.read_csv(args.output/"scores.csv")
    primary = frame[frame.noise_seed == 12345]
    per_seed = primary.groupby(["method", "model_seed"], as_index=False).psnr_db.mean()
    per_image = primary.groupby(["image", "method"], as_index=False)[["psnr_db", "mse", "high_gradient_mse", "low_gradient_mse"]].mean()
    means = per_image.groupby("method").mean(numeric_only=True)
    means.to_csv(args.output/"primary_method_means.csv")
    per_seed.to_csv(args.output/"primary_seed_means.csv", index=False)
    table = per_image.pivot(index="image", columns="method", values="psnr_db")
    table.to_csv(args.output/"primary_paired_images.csv")
    comparisons = []
    for method, baseline in [("gradient_loss", "ordinary"), ("conditional", "ordinary"),
                             ("gradient_loss", "original_uniform"), ("conditional", "original_uniform"),
                             ("gradient_loss", "original_spatial"), ("conditional", "original_spatial"),
                             ("conditional", "conditional_scale_only"),
                             ("gradient_loss_spatial", "gradient_loss"), ("conditional_spatial", "conditional")]:
        delta = table[method]-table[baseline]
        comparisons.append({"method": method, "baseline": baseline, "mean_delta_db": delta.mean(),
                            "improved_images": int((delta > 0).sum()), "worst_delta_db": delta.min(),
                            "worst_image": delta.idxmin()})
    labels = {"original_uniform": "原模型", "original_spatial": "原模型＋旧空间权重", "ordinary": "普通继续训练",
              "gradient_loss": "梯度保真训练", "conditional": "梯度条件化 R", "conditional_scale_only": "条件化 R：仅强弱变化",
              "ordinary_spatial": "普通训练＋旧空间权重", "gradient_loss_spatial": "梯度训练＋旧空间权重",
              "conditional_spatial": "条件化 R＋旧空间权重"}
    shown = [m for m in labels if m in means.index]
    plt.rcParams.update({"font.family": "Arial Unicode MS", "font.size": 10, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 6))
    values = means.loc[shown, "psnr_db"]-means.loc["original_uniform", "psnr_db"]
    ax.barh(range(len(shown)), values, color=["#999999", "#328C63", "#999999", "#2879B5", "#C0713A", "#B99C80", "#999999", "#2879B5", "#C0713A"][:len(shown)])
    ax.set(yticks=range(len(shown)), yticklabels=[labels[m] for m in shown],
           xlabel="相对原模型收敛结果的平均 PSNR 变化（dB）", title="一阶段改进试验：Set12，固定全局 λ、μ")
    ax.axvline(0, color="black", lw=.8)
    ax.set_xlim(min(float(values.min())-.22, -.12), max(float(values.max())+.15, .15))
    ax.invert_yaxis()
    for i, value in enumerate(values):
        ax.text(value, i, f" {value:+.3f}", va="center", ha="left" if value >= 0 else "right")
    fig.tight_layout()
    fig.savefig(args.output/"primary_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    summary = {**protocol, "completed": True, "primary_means": means.to_dict(orient="index"),
               "per_training_seed_means": per_seed.to_dict(orient="records"), "paired_comparisons": comparisons,
               "maximum_float64_gradient_rms": frame.float64_gradient_rms.max(),
               "cpu_refinement_count": int(frame.cpu_refined.sum()),
               "scoring_records": len(frame), "scope": "Development pilot, no new-image generalization claim; two paired continuation training seeds",
               "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if (args.output/"evaluation_resume_protocol.json").exists():
        summary["evaluation_resume"] = json.loads((args.output/"evaluation_resume_protocol.json").read_text())
    (args.output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
    print(means.psnr_db.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--beta", type=float, default=1.)
    parser.add_argument("--seeds", nargs="+", type=int, default=[713, 714])
    parser.add_argument("--output", type=Path, default=ROOT/"results/stage1_structure_comparison")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--train-only", action="store_true",
                        help="Save all paired models, then evaluate with resume_structure_evaluation.py")
    args = parser.parse_args()
    if args.analyze_only:
        analyze(args, json.loads((args.output/"protocol.json").read_text()))
        return
    torch.set_num_threads(4)
    torch.manual_seed(491)
    original, _ = load_original(args.device)
    snapshot = PotentialBank(original).to(args.device).snapshot()
    checks = verify_structure(snapshot)
    test_guide = torch.rand((1, 1, 24, 24), generator=torch.Generator().manual_seed(7))
    _, _, weights = edge_and_gates(test_guide)
    old, _ = make_weights(test_guide.double(), .5)
    checks["old_weight_rule_max_error"] = (weights-old).abs().max().item()
    assert checks["old_weight_rule_max_error"] < 1e-12
    full = torch.rand((1, 1, 64, 64), generator=torch.Generator().manual_seed(71))
    _, full_gates, _ = edge_and_gates(full, .05)
    _, crop_gates, _ = edge_and_gates(full[..., 12:52, 12:52], .05)
    checks["fixed_scale_crop_gate_max_error"] = (full_gates[..., 18:46, 18:46]-crop_gates[..., 6:-6, 6:-6]).abs().max().item()
    assert checks["fixed_scale_crop_gate_max_error"] < 1e-12
    # Check trainable bank forward, not only the frozen representation.
    x = .3+.1*torch.randn((2, 1, 20, 20), generator=torch.Generator().manual_seed(8))
    _, pi, _ = edge_and_gates(x)
    a = PotentialBank(original).to(args.device)
    b = PotentialBank(original, banks=3).to(args.device)
    x = x.to(args.device)
    one, three = a(x), b(x, pi.to(x))
    checks["initial_trainable_bank_relative_error"] = ((one-three).norm()/one.norm()).item()
    assert checks["initial_trainable_bank_relative_error"] < 1e-5
    loss = b.reconstruct(x, pi.to(x), steps=4).square().mean()+b.tv2()*1e-5
    loss.backward()
    assert all(activation.coefficients_vect.grad is not None and activation.coefficients_vect.grad.norm() > 0 for activation in b.activations)
    if args.check_only:
        print(json.dumps({"checks": checks, "conditional_backward_finite": all(torch.isfinite(p.grad).all().item() for p in b.parameters() if p.grad is not None)}), flush=True)
        return
    del a, b, x, one, three, loss
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/"protocol.json").exists():
        raise RuntimeError("Refusing to overwrite a run")
    args.gate_scale, gate_calibration = calibrate_gate_scale(snapshot, args)
    names = sorted(path.name for path in (ROOT/"official/training/data/images/BSD/Set12").glob("*.png"))
    cases = [(12345, name, clean, noisy) for name, clean, noisy in inputs(names, 12345)]
    repeated = ["01.png", "05.png", "09.png", "12.png"]
    cases += [(54321, name, clean, noisy) for name, clean, noisy in inputs(repeated, 54321)]
    protocol = {"purpose": "Compare both requested stage-one changes in a paired development pilot",
                "lambda": snapshot["lambda"], "mu": snapshot["mu"], "sigma": 25,
                "training_seeds": args.seeds, "training_steps_per_arm": args.steps, "batch_size": args.batch_size,
                "horizon": args.horizon, "training_solver": "Strongly-convex accelerated gradient, numerical slope-weighted bound with 10 warm power iterations and 10% margin",
                "learning_rates": {"convolution": 2e-5, "splines": 1e-6}, "gradient_loss_beta": args.beta,
                "trainable_parameters": "Convolution filters and monotone spline coefficients; lambda/mu are fixed constants",
                "conditional": "Three convex potential banks, shared filters; triangular gates of absolute guide gradient divided by one training-calibrated scale; average-bank TV2",
                "gate_calibration": gate_calibration,
                "initialization": "Same author t10 checkpoint; all conditional banks identical initially",
                "guide": "Original frozen uniform model, independent per-image AdaGD, 200 updates; no clean pixels",
                "old_spatial_rule": "Unchanged rho0.5 mean-one rule; observation guide fixed across all methods",
                "primary_images": names, "primary_noise_seed": 12345, "noise_repeat_images": repeated,
                "noise_repeat_seed": 54321, "data_status": "Set12 development only; no BSD68 or new-image testing",
                "uniform_scale_controls": [.8, 1., 1.25],
                "conditional_scalar_control": "Least-squares nonnegative bank scalars on spline knots with learned shared filters and a common mean potential; diagnostic, not optimally trained scale-only model",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "module_sha256": hashlib.sha256((ROOT/"project/structure_aware_crr.py").read_bytes()).hexdigest(),
                "original_checkpoint_sha256": hashlib.sha256((ROOT/"official/trained_models/Sigma_25_t_10/checkpoints/checkpoint_10.pth").read_bytes()).hexdigest(),
                "math_checks": checks}
    (args.output/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    (args.output/"module_at_run.py").write_bytes((ROOT/"project/structure_aware_crr.py").read_bytes())
    torch.save(snapshot, args.output/"original_frozen.pt")
    trained = {seed: train_seed(original, snapshot, args, seed) for seed in args.seeds}
    if args.train_only:
        print(json.dumps({"training_complete": True, "output": str(args.output)}), flush=True)
        return
    rows = []
    for noise_seed, name, clean, noisy in cases:
        identity = {"image": name, "noise_seed": noise_seed}
        original_x, guide, timing = solve_verified(snapshot, noisy, noisy, args, capture=True)
        if guide is None:
            raise RuntimeError("No 200-update guide")
        edge, gates, weights = edge_and_gates(guide, args.gate_scale)
        append_score(rows, args, identity, "original_uniform", -1, original_x, clean, edge, timing)
        for multiplier in [.8, 1.25]:
            x, _, timing = solve_verified(snapshot, noisy, original_x, args, multiplier=multiplier)
            append_score(rows, args, identity, f"original_scale_{multiplier:g}", -1, x, clean, edge, timing)
        x, _, timing = solve_verified(snapshot, noisy, original_x, args, spatial=weights)
        append_score(rows, args, identity, "original_spatial", -1, x, clean, edge, timing)
        for seed, (snapshots, scalars) in trained.items():
            for method in ["ordinary", "gradient_loss", "conditional"]:
                pi = gates if method == "conditional" else None
                x, _, timing = solve_verified(snapshots[method], noisy, original_x, args, gates=pi)
                append_score(rows, args, identity, method, seed, x, clean, edge, timing)
                weighted, _, timing = solve_verified(snapshots[method], noisy, x, args, gates=pi, spatial=weights)
                append_score(rows, args, identity, method+"_spatial", seed, weighted, clean, edge, timing)
            scale_field = (gates*scalars[None, :, None, None]).sum(1, keepdim=True)
            x, _, timing = solve_verified(snapshots["conditional_scale_only"], noisy, original_x, args, spatial=scale_field)
            append_score(rows, args, identity, "conditional_scale_only", seed, x, clean, edge, timing)
        print(json.dumps({"completed_case": identity, "score_records": len(rows)}), flush=True)
    analyze(args, protocol)


if __name__ == "__main__":
    main()
