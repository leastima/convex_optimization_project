"""Training-data diagnostics of global rescaling and conditional bank shapes.

Fits only scalar projections of already-trained models. No image quality
selection or test labels enter these diagnostics.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from structure_aware_crr import FixedBankObjective, edge_and_gates
from scan_regional_lambda import batched_solve

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"results/stage1_structure_comparison")
    parser.add_argument("--seeds", nargs="+", type=int, default=[713, 714])
    args = parser.parse_args()
    torch.set_num_threads(4)
    snapshot = torch.load(args.run/"original_frozen.pt", map_location="cpu", weights_only=False)
    original = FixedBankObjective(snapshot, "cpu", torch.float64)
    source = np.load(ROOT/"training_data/bsd400_patches_40_stride10.npy", mmap_mode="r")
    indexes = np.random.default_rng(904).choice(len(source), 32, replace=False)
    clean = torch.from_numpy(np.array(source[indexes], copy=True)).double()
    noisy = clean+25/255*torch.randn(clean.shape, generator=torch.Generator().manual_seed(905), dtype=clean.dtype)
    probe = torch.cat([clean, noisy])
    crop = lambda x: x[..., 6:-6, 6:-6].flatten()
    with torch.no_grad():
        reference = crop(original.gradient(probe, probe))
        guide_objective = FixedBankObjective(snapshot, "cpu", torch.float32)
        guide, _ = batched_solve(guide_objective, noisy.float(), noisy.float(), target=0., maximum=200)
    protocol = json.loads((args.run/"protocol.json").read_text())
    _, pi, _ = edge_and_gates(guide, protocol["gate_calibration"]["scale"])
    pi = torch.cat([pi, pi])
    fits, shapes = [], []
    for seed in args.seeds:
        directory = args.run/f"seed{seed}"
        for method in ["ordinary", "gradient_loss", "conditional"]:
            snap = torch.load(directory/f"{method}_frozen.pt", map_location="cpu", weights_only=False)
            with torch.no_grad():
                force = crop(FixedBankObjective(snap, "cpu", torch.float64,
                                                gates=pi if method == "conditional" else None).gradient(probe, probe))
                scalar = ((force*reference).sum()/reference.square().sum()).clamp(min=0)
                residual = (force-scalar*reference).norm()/force.norm()
                cosine = (force*reference).sum()/(force.norm()*reference.norm())
            fits.append({"seed": seed, "method": method, "original_R_scalar": scalar.item(),
                         "relative_force_residual": residual.item(), "force_cosine": cosine.item()})
        snap = torch.load(directory/"conditional_frozen.pt", map_location="cpu", weights_only=False)
        coefficients = torch.stack(snap["banks"]).double()
        template = coefficients.mean(0)
        global_scales = (coefficients*template).flatten(1).sum(1)/template.square().sum().clamp(min=1e-20)
        channel_scales = (coefficients*template).sum(-1)/template.square().sum(-1).clamp(min=1e-20)
        global_residual = (coefficients-global_scales[:, None, None]*template).norm()/coefficients.norm()
        shape_residual = (coefficients-channel_scales[..., None]*template).norm()/coefficients.norm()
        shapes.append({"seed": seed, "bank_global_scalars": global_scales.tolist(),
                       "global_scalar_projection_relative_residual": global_residual.item(),
                       "per_channel_scalar_projection_relative_residual": shape_residual.item(),
                       "interpretation": "The per-channel residual measures departures from rescaling one common spline shape on its knots; not a quality or necessity guarantee"})
    result = {"scope": "BSD400 training-data function diagnostics; no test labels or new training",
              "probe_patches": 32, "probe_inputs": ["clean", "noisy"], "excluded_border": 6,
              "probe_index_hash": hashlib.sha256(indexes.tobytes()).hexdigest(),
              "global_force_fits": fits, "conditional_shape_diagnostics": shapes,
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.run/"force_shape_diagnostics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
