"""Hold weights/noise fixed and isolate training/test Lipschitz normalization."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
sys.path.insert(0, str(ROOT / "official"))
import numpy as np
import pandas as pd
import torch
from PIL import Image
from models import utils


def main():
    policies = ["saved_training_L", "next_warm_2_iterations", "next_warm_200_iterations",
                "precise_20_grid", "precise_400_grid"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, nargs="+", default=[2, 10])
    parser.add_argument("--normalizations", nargs="+", choices=policies, default=policies)
    parser.add_argument("--model-dir", type=Path,
                        default=ROOT / "scratch_models/Scratch_Sigma_25_t_1_seed43")
    parser.add_argument("--output", type=Path, default=ROOT / "results/training_seed_variance")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    directory = args.model_dir.resolve()
    seed = json.loads((directory / "run_manifest.json").read_text())["seed"]
    config = json.loads((directory / "config.json").read_text())
    if config["training_options"]["t_steps"] != 1:
        raise ValueError("This normalization audit is defined for t=1 checkpoints")
    generator = torch.Generator(device="cpu").manual_seed(6789)
    torch.randn((512, 1, 40, 40), generator=generator)  # Match fixed-probe RNG consumption.
    validation = []
    for path in sorted((ROOT / "official/training/data/images/BSD/Set12").glob("*.png")):
        array = np.asarray(Image.open(path))
        if array.ndim == 3:
            array = array[:, :, 0]
        clean = torch.from_numpy(np.float32(array/255.))[None, None]
        noisy = clean + 25/255*torch.randn(clean.shape, generator=generator)
        validation.append((clean, noisy))
    rows = []
    with torch.no_grad():
        for epoch in args.epochs:
            for policy in args.normalizations:
                torch.manual_seed(0)
                model, _ = utils.build_model(config)
                state = torch.load(directory / f"checkpoints/checkpoint_{epoch}.pth", map_location=args.device)
                model.to(args.device)
                model.load_state_dict(state["state_dict"])
                model.eval()
                if policy.startswith("next_warm_"):
                    model.u = state["u"].clone()
                    iterations = 200 if policy == "next_warm_200_iterations" else 2
                    model.L.data = model.precise_lipschitz_bound(n_iter=iterations).clamp(min=.1)
                elif policy.startswith("precise"):
                    model.initializeEigen(size=20 if policy == "precise_20_grid" else 400)
                    model.L.data = model.precise_lipschitz_bound(n_iter=200)
                scores = []
                for clean, noisy in validation:
                    result = utils.tStepDenoiser(model, noisy.to(args.device), t_steps=1).cpu().double()
                    scores.append(-10*np.log10(((result-clean.double())**2).mean().item()))
                rows.append({"seed": seed, "epoch_index": epoch, "normalization": policy,
                             "L": model.L.item(), "fixed_validation_psnr_db": float(np.mean(scores))})
                print(json.dumps(rows[-1]), flush=True)
    pd.DataFrame(rows).to_csv(out / "normalization_audit.csv", index=False)
    info = {"held_fixed": "checkpoint weights, mu, data, CPU validation noise seed6789 after probe consumption",
            "varied": "only normalization L used in the finite-step denoiser",
            "scope": "Diagnostic, not a proposed performance improvement; smaller estimated L is not automatically safe.",
            "rows": rows}
    (out / "normalization_audit.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    main()
