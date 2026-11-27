"""Evaluate the upstream CRR-NN routines, preserving the official RNG sequence.

Run each mode in a fresh process. The original repository remains unmodified,
except for generated HDF5 data. PNG output clipping is for display only.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "official"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
sys.path.insert(0, str(OFFICIAL))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from torchmetrics import StructuralSimilarityIndexMeasure
from torchmetrics.functional import peak_signal_noise_ratio as psnr

from models import utils
from training.data import dataset


def synchronize(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tsteps", "proximal"], default="tsteps")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sigma", type=int, default=25)
    parser.add_argument("--t", type=int, default=10)
    parser.add_argument("--limit", type=int, default=68)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--noise-device", choices=["same", "cpu"], default="same",
                        help="Use cpu to retain the CPU noise realization on another backend.")
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="Evaluate a locally trained model directory instead of upstream weights.")
    parser.add_argument("--checkpoint-epoch", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    random.seed(42)

    # Match upstream H5PY's lexicographic key order and Python seed-42 shuffle.
    test_set = dataset.H5PY(str(OFFICIAL / "training/data/preprocessed/BSD/test.h5"))
    limit = min(args.limit, len(test_set))
    loader = DataLoader(Subset(test_set, range(limit)), batch_size=1, shuffle=False)
    names = sorted((OFFICIAL / "training/data/images/BSD/Set68").glob("*.png"))
    model_name = f"Sigma_{args.sigma}_t_{args.t}"
    model_dir = (args.model_dir.resolve() if args.model_dir else OFFICIAL / f"trained_models/{model_name}")
    checkpoint = model_dir / f"checkpoints/checkpoint_{args.checkpoint_epoch}.pth"
    start = time.perf_counter()
    if args.model_dir is None:
        model = utils.load_model(model_name, device=args.device, epoch=args.checkpoint_epoch)
    else:
        config = json.loads((model_dir / "config.json").read_text())
        assert config["training_options"]["t_steps"] == args.t
        model, _ = utils.build_model(config)
        state = torch.load(checkpoint, map_location=args.device)
        model.to(args.device)
        model.load_state_dict(state["state_dict"])
        print(f"Loaded locally trained weights: {checkpoint}", flush=True)
    model.eval()
    lmbd = mu = None
    if args.mode == "proximal":
        # Match test_proximal_denoisers.py, including pruning and validation choice.
        model.activation.cache_constraint()
        model.prune(prune_filters=True, collapse_filters=False, change_splines_to_clip=False)
        val_path = OFFICIAL / f"denoising/validation_scores/validation_scores_sigma_val_{args.sigma}_{model_name.lower()}.csv"
        val = pd.read_csv(val_path)
        best = val.loc[val["psnr"].idxmax()]
        lmbd, mu = float(best["p1"]), float(best["p2"])
    model.initializeEigen(size=400)
    with torch.no_grad():
        bound = model.precise_lipschitz_bound(n_iter=200 if args.mode == "tsteps" else 100)
        model.L.data = bound
    synchronize(args.device)
    setup_seconds = time.perf_counter() - start
    print(f"SETUP {setup_seconds:.2f}s; L={bound.item():.8f}; lambda={lmbd}; mu={mu}", flush=True)
    ssim = StructuralSimilarityIndexMeasure().to(args.device)
    rows, previews = [], []
    with (args.output / "per_image.csv").open("w", newline="") as handle:
        columns = ["index", "h5_key", "filename", "noisy_psnr_db", "psnr_db", "ssim", "inference_seconds", "solver_returned_index", "relative_stationarity_residual"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        with torch.no_grad():
            for idx, image in enumerate(loader):
                image = image.to(args.device)
                noise_device = args.device if args.noise_device == "same" else "cpu"
                noise = torch.empty(image.shape, dtype=image.dtype, device=noise_device).normal_().to(args.device)
                noisy = image + args.sigma / 255 * noise
                synchronize(args.device)
                tick = time.perf_counter()
                if args.mode == "tsteps":
                    result = utils.tStepDenoiser(model, noisy, t_steps=args.t)
                    returned_index = None
                else:
                    result, returned_index = utils.AdaGD(noisy, model, lmbd=lmbd, mu=mu,
                                                       tol=args.tol, max_iter=args.max_iter)
                synchronize(args.device)
                elapsed = time.perf_counter() - tick
                if not torch.isfinite(result).all():
                    raise RuntimeError(f"Nonfinite output for image {idx}")
                weight = model.lmbd_transformed if lmbd is None else lmbd
                scale = model.mu_transformed if mu is None else mu
                gradient = result - noisy + weight * model(scale * result)
                residual = (gradient.norm() / noisy.norm()).item()
                key = test_set.keys_list[idx]
                row = dict(index=idx, h5_key=key, filename=names[int(key)].name,
                           noisy_psnr_db=psnr(noisy, image, data_range=1).item(),
                           psnr_db=psnr(result, image, data_range=1).item(),
                           ssim=ssim(result, image).item(), inference_seconds=elapsed,
                           solver_returned_index=returned_index,
                           relative_stationarity_residual=residual)
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                if idx < 3:
                    previews.append((row, image[0, 0].cpu().numpy(), noisy[0, 0].cpu().numpy(), result[0, 0].cpu().numpy()))
                print(f"{idx+1}/{limit} {row['filename']} PSNR={row['psnr_db']:.4f} running={np.mean([r['psnr_db'] for r in rows]):.6f} time={elapsed:.2f}s", flush=True)

    ref = pd.read_csv(OFFICIAL / "denoising/test_scores/test_scores_db.csv")
    selected = ref[(ref.model_name == model_name) & (ref.denoiser_type == args.mode) & (ref.sigma_test == args.sigma) & (ref.sigma_train == args.sigma)]
    reference = float(selected.iloc[0].psnr) if len(selected) else None
    mean_psnr = float(np.mean([r["psnr_db"] for r in rows]))
    summary = dict(mode=args.mode, model=model_name, sigma_pixel=args.sigma,
                   device=args.device, count=len(rows), seed_torch=0, seed_python=42,
                   noise_device=args.device if args.noise_device == "same" else "cpu",
                   threads=args.threads, mean_psnr_db=mean_psnr,
                   mean_noisy_psnr_db=float(np.mean([r["noisy_psnr_db"] for r in rows])),
                   mean_ssim=float(np.mean([r["ssim"] for r in rows])),
                   total_inference_seconds=sum(r["inference_seconds"] for r in rows),
                   setup_seconds=setup_seconds, lipschitz_bound=bound.item(),
                   lambda_validation=lmbd, mu_validation=mu,
                   solver_max_iter=args.max_iter if args.mode == "proximal" else None,
                   solver_tol=args.tol if args.mode == "proximal" else None,
                   solver_cap_reached_count=sum(r["solver_returned_index"] == args.max_iter-1 for r in rows) if args.mode == "proximal" else None,
                   max_relative_stationarity_residual=max(r["relative_stationarity_residual"] for r in rows),
                   official_csv_reference_psnr_db=reference,
                   difference_to_official_csv_db=mean_psnr-reference if limit == 68 and reference is not None else None,
                   official_commit=subprocess.check_output(["git", "-C", str(OFFICIAL), "rev-parse", "HEAD"], text=True).strip(),
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   checkpoint_path=str(checkpoint),
                   weights_source="local_training" if args.model_dir else "official_pretrained",
                   python=sys.version, torch=torch.__version__, platform=platform.platform(),
                   metric_note="Mean per-image PSNR; data_range=1; unclipped outputs; SSIM matches installed torchmetrics. Modes use their respective upstream RNG sequences.")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(previews), 3, figsize=(10, 3.4 * len(previews)), squeeze=False)
    for ax_row, (row, clean, noisy, restored) in zip(axes, previews):
        for ax, array, title in zip(ax_row, [clean, noisy, restored],
                                   [f"Original: {row['filename']}", f"Noisy: {row['noisy_psnr_db']:.2f} dB", f"CRR-NN: {row['psnr_db']:.2f} dB"]):
            ax.imshow(array, cmap="gray", vmin=0, vmax=1)
            ax.set_title(title)
            ax.axis("off")
    fig.suptitle(f"BSD68 | sigma={args.sigma}/255 | {model_name} | {args.mode}")
    fig.tight_layout()
    fig.savefig(args.output / "comparison.png", dpi=150)
    plt.close(fig)
    np.savez_compressed(args.output / "first_image_arrays.npz", original=previews[0][1], noisy=previews[0][2], reconstruction=previews[0][3])


if __name__ == "__main__":
    main()
