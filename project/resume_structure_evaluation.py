"""Resume immutable trained models with accelerated, double-verified solves.

Keep whole completed image/noise cases. Preserve any interrupted partial
case in an audit file and recompute it; never redo stage-one training.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from compare_stage1_structure import append_score, analyze, inputs
from structure_aware_crr import edge_and_gates
from structure_solver import solve_fast_verified

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/stage1_structure_comparison")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    p = args.output
    protocol = json.loads((p/"protocol.json").read_text())
    existing = (pd.read_csv(p/"scores.csv") if (p/"scores.csv").exists()
                else pd.DataFrame(columns=["noise_seed", "image"]))
    expected = 4+7*len(protocol["training_seeds"])
    counts = existing.groupby(["noise_seed", "image"]).size()
    completed = set(counts[counts == expected].index)
    existing.to_csv(p/"scores_before_accelerated_resume.csv", index=False)
    keep = [(row.noise_seed, row.image) in completed for row in existing.itertuples()]
    rows = existing[keep].to_dict(orient="records")
    existing.loc[keep].to_csv(p/"scores.csv", index=False)
    original = torch.load(p/"original_frozen.pt", map_location="cpu", weights_only=False)
    trained = {}
    for seed in protocol["training_seeds"]:
        d = p/f"seed{seed}"
        snapshots = {name: torch.load(d/f"{name}_frozen.pt", map_location="cpu", weights_only=False)
                     for name in ["ordinary", "gradient_loss", "conditional"]}
        projected = torch.load(d/"conditional_scale_only.pt", map_location="cpu", weights_only=False)
        snapshots["conditional_scale_only"] = projected["snapshot"]
        trained[seed] = snapshots, projected["scalars"]
    audit = {"completed_cases_retained": len(completed), "retained_records": len(rows),
             "partial_records_recomputed": len(existing)-len(rows),
             "training_unchanged": True, "target_function_unchanged": True,
             "same_final_cpu_float64_gradient_rms_requirement": 1e-5,
             "reason": "Accelerate remaining large-image evaluation without changing mathematical objectives or accuracy",
             "warm_starts": "Previous trained replica of the same method, or ordinary-trained solution; accuracy-checked for each distinct objective",
             "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "solver_sha256": hashlib.sha256((ROOT/"project/structure_solver.py").read_bytes()).hexdigest()}
    (p/"evaluation_resume_protocol.json").write_text(json.dumps(audit, indent=2)+"\n")
    (p/"evaluation_driver_at_resume.py").write_bytes(Path(__file__).read_bytes())
    (p/"solver_at_resume.py").write_bytes((ROOT/"project/structure_solver.py").read_bytes())
    (p/"cache").mkdir(exist_ok=True)
    cases = [(12345, n, c, y) for n, c, y in inputs(protocol["primary_images"], 12345)]
    cases += [(54321, n, c, y) for n, c, y in inputs(protocol["noise_repeat_images"], 54321)]
    for noise_seed, name, clean, noisy in cases:
        if (noise_seed, name) in completed:
            continue
        identity = {"image": name, "noise_seed": noise_seed}
        x0, guide, timing = solve_fast_verified(original, noisy, noisy, args, capture=True)
        edge, gates, spatial = edge_and_gates(guide, protocol["gate_calibration"]["scale"])
        torch.save({"original_x": x0, "guide": guide}, p/"cache"/f"noise{noise_seed}_{Path(name).stem}.pt")
        append_score(rows, args, identity, "original_uniform", -1, x0, clean, edge, timing)
        for m in [.8, 1.25]:
            x, _, timing = solve_fast_verified(original, noisy, x0, args, multiplier=m)
            append_score(rows, args, identity, f"original_scale_{m:g}", -1, x, clean, edge, timing)
        x, _, timing = solve_fast_verified(original, noisy, x0, args, spatial=spatial)
        append_score(rows, args, identity, "original_spatial", -1, x, clean, edge, timing)
        warm = {}
        for seed, (snapshots, scalars) in trained.items():
            for method in ["ordinary", "gradient_loss", "conditional"]:
                pi = gates if method == "conditional" else None
                start = warm.get(method, warm.get("ordinary", x0))
                x, _, timing = solve_fast_verified(snapshots[method], noisy, start, args, gates=pi)
                warm[method] = x
                append_score(rows, args, identity, method, seed, x, clean, edge, timing)
                z, _, timing = solve_fast_verified(snapshots[method], noisy, warm.get(method+"_spatial", x),
                                                   args, gates=pi, spatial=spatial)
                warm[method+"_spatial"] = z
                append_score(rows, args, identity, method+"_spatial", seed, z, clean, edge, timing)
            field = (gates*scalars[None, :, None, None]).sum(1, keepdim=True)
            x, _, timing = solve_fast_verified(snapshots["conditional_scale_only"], noisy,
                                               warm.get("conditional_scale_only", warm["conditional"]), args, spatial=field)
            warm["conditional_scale_only"] = x
            append_score(rows, args, identity, "conditional_scale_only", seed, x, clean, edge, timing)
        print(json.dumps({"completed_case": identity, "records": len(rows), "accelerated_resume": True}), flush=True)
    analyze(args, protocol)
    summary = json.loads((p/"summary.json").read_text())
    summary["evaluation_resume"] = audit
    (p/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
