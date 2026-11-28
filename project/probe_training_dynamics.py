"""Compare saved checkpoints on identical train probes and validation noise.

The train probe is a diagnostic subset, not the full empirical risk. It uses
each checkpoint's saved normalization L, just as upstream evaluation does.
Validation uses the accurate test-time Lipschitz calibration, consistently
across checkpoints. Ground-truth test data is not used in this script.
"""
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

RUNS = {42: "Scratch_Sigma_25_t_1", 43: "Scratch_Sigma_25_t_1_seed43", 44: "Scratch_Sigma_25_t_1_seed44"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--names", nargs="+", default=None,
                        help="Optional run names, one per seed; allows comparing two runs with the same seed.")
    parser.add_argument("--epochs", type=int, nargs="+", default=list(range(11)))
    parser.add_argument("--output", type=Path, default=ROOT / "results/training_seed_variance")
    args = parser.parse_args()
    names = args.names if args.names is not None else [RUNS[seed] for seed in args.seeds]
    if len(names) != len(args.seeds):
        parser.error("--names must contain one run name per --seeds entry")
    torch.set_num_threads(4)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    source = np.load(ROOT / "training_data/bsd400_patches_40_stride10.npy", mmap_mode="r")
    rng = np.random.default_rng(123456)
    indexes = rng.choice(len(source), 512, replace=False)
    clean_probe = torch.from_numpy(source[indexes].copy())
    generator = torch.Generator(device="cpu").manual_seed(6789)
    noisy_probe = clean_probe + 25/255*torch.randn(clean_probe.shape, generator=generator)
    validation = []
    for path in sorted((ROOT / "official/training/data/images/BSD/Set12").glob("*.png")):
        image = np.asarray(Image.open(path))
        if image.ndim == 3:
            image = image[:, :, 0]
        clean = torch.from_numpy(np.float32(image/255.))[None, None]
        noisy = clean + 25/255*torch.randn(clean.shape, generator=generator)
        validation.append((clean, noisy))
    rows = []
    with torch.no_grad():
        for seed, name in zip(args.seeds, names):
            directory = ROOT / "scratch_models" / name
            manifest = json.loads((directory / "run_manifest.json").read_text())
            assert manifest["completed"] and manifest["seed"] == seed
            for epoch in args.epochs:
                torch.manual_seed(0)
                config = json.loads((directory / "config.json").read_text())
                assert config["training_options"]["t_steps"] == 1
                model, _ = utils.build_model(config)
                state = torch.load(directory / f"checkpoints/checkpoint_{epoch}.pth", map_location=args.device)
                model.to(args.device)
                model.load_state_dict(state["state_dict"])
                model.eval()
                saved_L = model.L.item()
                losses = []
                for begin in range(0, 512, 128):
                    clean = clean_probe[begin:begin+128].to(args.device)
                    noisy = noisy_probe[begin:begin+128].to(args.device)
                    restored = utils.tStepDenoiser(model, noisy, t_steps=1)
                    losses.append((restored-clean).abs().sum().item()/128)
                tv2 = model.TV2().item()
                model.initializeEigen(size=400)
                model.L.data = model.precise_lipschitz_bound(n_iter=200)
                calibrated_L = model.L.item()
                scores = []
                for clean, noisy in validation:
                    restored = utils.tStepDenoiser(model, noisy.to(args.device), t_steps=1).cpu().double()
                    mse = ((restored-clean.double())**2).mean().item()
                    scores.append(-10*np.log10(mse))
                row = {"seed": seed, "run_name": name,
                       "training_power_iterations": manifest.get("training_lipschitz_power_iterations", 2),
                       "epoch_index": epoch, "passes": epoch+1,
                       "fixed_probe_data_loss": float(np.mean(losses)),
                       "spline_penalty": .002*25*tv2,
                       "fixed_probe_total_loss": float(np.mean(losses))+.002*25*tv2,
                       "fixed_validation_psnr_db": float(np.mean(scores)),
                       "saved_training_L": saved_L, "calibrated_test_L": calibrated_L,
                       "mu": model.mu_transformed.item()}
                rows.append(row)
                pd.DataFrame(rows).to_csv(output / "fixed_probe_epochs.csv", index=False)
                print(json.dumps(row), flush=True)
    metadata = {"train_probe_size": 512, "train_index_seed": 123456, "noise_seed": 6789,
                "train_normalization": "Saved checkpoint L; diagnostic subset objective, not full training risk",
                "validation_normalization": "400x400, 200 power iterations; no clipping",
                "validation_noise": "Fixed across epochs and seeds, generated on CPU",
                "test_set_used": False}
    (output / "fixed_probe_protocol.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    main()
