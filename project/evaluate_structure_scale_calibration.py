"""Separate training-force amplitude calibration from structure-learning gains.

Positive scale constants are fitted on BSD400 by analyze_stage1_forces.py,
never by Set12 PSNR. Divide each learned potential by its constant and keep
the same global lambda/mu. This does not change conditional gates or shapes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".mplconfig"))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from compare_stage1_structure import score, inputs
from structure_solver import solve_fast_verified as solve_verified
from structure_aware_crr import edge_and_gates, FixedBankObjective

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"results/stage1_structure_comparison")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output = args.run/"scale_calibrated"
    args.output.mkdir(exist_ok=True)
    if (args.output/"summary.json").exists():
        raise RuntimeError("Refusing to overwrite scale-calibration results")
    torch.set_num_threads(4)
    protocol = json.loads((args.run/"protocol.json").read_text())
    diagnostics = json.loads((args.run/"force_shape_diagnostics.json").read_text())
    expected = {(seed, method) for seed in protocol["training_seeds"] for method in ["ordinary", "gradient_loss", "conditional"]}
    assert {(row["seed"], row["method"]) for row in diagnostics["global_force_fits"]} == expected
    original = torch.load(args.run/"original_frozen.pt", map_location="cpu", weights_only=False)
    calibrated, scale_only_scalars = {}, {}
    for record in diagnostics["global_force_fits"]:
        key = record["seed"], record["method"]
        snapshot = torch.load(args.run/f"seed{key[0]}"/f"{key[1]}_frozen.pt", map_location="cpu", weights_only=False)
        scalar = record["original_R_scalar"]
        assert scalar > 0
        calibrated[key] = {**snapshot, "banks": [c/scalar for c in snapshot["banks"]]}
        if key[1] == "conditional":
            projected = torch.load(args.run/f"seed{key[0]}"/"conditional_scale_only.pt", map_location="cpu", weights_only=False)
            calibrated[(key[0], "conditional_scale_only")] = {
                **projected["snapshot"], "banks": [c/scalar for c in projected["snapshot"]["banks"]]}
            scale_only_scalars[key[0]] = projected["scalars"]
    plan = {"model_normalization": "Divide learned potentials by a single positive force-fit scalar from BSD400; same scalar also applied to conditional scale-only projection",
            "global_lambda": original["lambda"], "global_mu": original["mu"],
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "solver_sha256": hashlib.sha256((ROOT/"project/structure_solver.py").read_bytes()).hexdigest(),
            "primary_images": protocol["primary_images"], "noise_seed": 12345,
            "force_diagnostics_sha256": hashlib.sha256((args.run/"force_shape_diagnostics.json").read_bytes()).hexdigest()}
    (args.output/"protocol.json").write_text(json.dumps(plan, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    rows = []
    diagnostic_images = {"01.png", "05.png", "09.png", "12.png"}
    for name, clean, noisy in inputs(protocol["primary_images"], 12345):
        cache = args.run/"cache"/f"noise12345_{Path(name).stem}.pt"
        if cache.exists():
            cached = torch.load(cache, map_location="cpu", weights_only=False)
            warm, guide = cached["original_x"], cached["guide"]
            with torch.no_grad():
                residual = FixedBankObjective(original, "cpu", torch.float64).gradient(warm, noisy.double()).square().mean().sqrt().item()
            assert residual < 1e-5
            timing = {"iterations": 0, "solve_seconds": 0., "float64_gradient_rms": residual,
                      "cpu_refined": False, "cached_original": True}
        else:
            warm, guide, timing = solve_verified(original, noisy, noisy, args, capture=True)
        edge, gates, spatial = edge_and_gates(guide, protocol["gate_calibration"]["scale"])
        rows.append({"image": name, "seed": -1, "method": "original_uniform", **score(warm, clean, edge), **timing})
        warm_by_method = {}
        for (seed, method), snapshot in calibrated.items():
            pi = gates if method == "conditional" else None
            scalar_field = (gates*scale_only_scalars[seed][None, :, None, None]).sum(1, keepdim=True) if method == "conditional_scale_only" else None
            result, _, timing = solve_verified(snapshot, noisy, warm_by_method.get(method, warm), args, gates=pi, spatial=scalar_field)
            warm_by_method[method] = result
            rows.append({"image": name, "seed": seed, "method": method,
                         **score(result, clean, edge), **timing})
            if name in diagnostic_images and method in {"gradient_loss", "conditional"}:
                weighted, _, t = solve_verified(snapshot, noisy, result, args, gates=pi, spatial=spatial)
                rows.append({"image": name, "seed": seed, "method": method+"_spatial",
                             **score(weighted, clean, edge), **t})
        pd.DataFrame(rows).to_csv(args.output/"scores.csv", index=False)
        print(json.dumps({"calibrated_case": name, "rows": len(rows)}), flush=True)
    frame = pd.DataFrame(rows)
    primary = frame[~frame.method.str.endswith("_spatial")]
    image_means = primary.groupby(["method", "image"], as_index=False).psnr_db.mean()
    means = image_means.groupby("method").psnr_db.mean()
    seed_means = primary.groupby(["method", "seed"], as_index=False).psnr_db.mean()
    table = image_means.pivot(index="image", columns="method", values="psnr_db")
    raw = pd.read_csv(args.run/"scores.csv")
    raw = raw[raw.noise_seed == 12345].groupby(["image", "method"], as_index=False).psnr_db.mean()
    raw_table = raw.pivot(index="image", columns="method", values="psnr_db")
    comparisons = []
    for method, baseline in [("gradient_loss", "ordinary"), ("conditional", "ordinary"),
                             ("gradient_loss", "original_uniform"), ("conditional", "original_uniform")]:
        delta = table[method]-table[baseline]
        comparisons.append({"method": method, "baseline": baseline, "mean_delta_db": delta.mean(),
                            "improved_images": int((delta > 0).sum()), "worst_delta_db": delta.min()})
    delta = table.conditional-table.conditional_scale_only
    comparisons.append({"method": "conditional", "baseline": "conditional_scale_only", "mean_delta_db": delta.mean(),
                        "improved_images": int((delta > 0).sum()), "worst_delta_db": delta.min()})
    for method in ["ordinary", "gradient_loss", "conditional"]:
        delta = table[method]-raw_table.original_spatial
        comparisons.append({"method": method, "baseline": "original_spatial", "mean_delta_db": delta.mean(),
                            "improved_images": int((delta > 0).sum()), "worst_delta_db": delta.min()})
    plt.rcParams.update({"font.family": "Arial Unicode MS", "font.size": 11, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    methods = ["ordinary", "gradient_loss", "conditional"]
    titles = ["普通继续训练", "增加梯度保真损失", "梯度条件化 R"]
    raw_means = raw_table[methods].mean()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for i, method in enumerate(methods):
        x0, x1 = raw_means[method], means[method]
        ax.plot([x0, x1], [i, i], color="#BBBBBB", lw=2, zorder=1)
        ax.scatter(x0, i, color="#999999", s=65, zorder=3)
        ax.scatter(x1, i, color="#2879B5", s=75, zorder=3)
        ax.annotate(f"{x0:.3f}", (x0, i), xytext=(0, 10), textcoords="offset points", ha="center", color="#666666")
        ax.annotate(f"{x1:.3f}", (x1, i), xytext=(0, -19), textcoords="offset points", ha="center", color="#2879B5")
    base = raw_table.original_uniform.mean()
    old_spatial = raw_table.original_spatial.mean()
    ax.axvline(base, color="#555555", ls="--", lw=1)
    ax.axvline(old_spatial, color="#2F925A", ls="--", lw=1.3)
    ax.set(yticks=range(3), yticklabels=titles, xlabel="Set12 平均 PSNR（dB，越高越好）",
           title="固定全局 λ：直接微调结果与训练尺度校准结果")
    ax.set_ylim(-.6, 2.6)
    ax.invert_yaxis()
    handles = [Line2D([], [], marker="o", color="#999999", ls="", label="未经尺度校准"),
               Line2D([], [], marker="o", color="#2879B5", ls="", label="R 尺度校准后"),
               Line2D([], [], color="#555555", ls="--", label=f"原模型 {base:.3f}"),
               Line2D([], [], color="#2F925A", ls="--", label=f"原模型＋旧空间权重 {old_spatial:.3f}")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(args.output/"raw_and_calibrated.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    summary = {"completed": True, "scope": "Set12 development, noise12345, two trained replicas; positive amplitude normalization fitted only on BSD400 force probes",
               "lambda": original["lambda"], "mu": original["mu"], "records": len(frame),
               "mean_psnr_db": means.to_dict(), "per_training_seed_means": seed_means.to_dict(orient="records"),
               "paired_comparisons": comparisons, "maximum_gradient_rms": frame.float64_gradient_rms.max(),
               "calibration": diagnostics["global_force_fits"],
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "force_diagnostics_sha256": hashlib.sha256((args.run/"force_shape_diagnostics.json").read_bytes()).hexdigest(),
               "solver_sha256": plan["solver_sha256"],
               "limitations": ["Normalization and lambda are algebraically exchangeable; this is explicit model-scale alignment, not evidence of an identifiable true R",
                               "Force matching uses a finite training probe, not a proof of equal prior strength everywhere",
                               "Old-weight combinations after calibration are checked on four diagnostic images only"]}
    image_means.to_csv(args.output/"image_means.csv", index=False)
    seed_means.to_csv(args.output/"seed_means.csv", index=False)
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
