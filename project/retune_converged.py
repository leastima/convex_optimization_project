"""Step 2 of the exploration: re-tune (lambda, mu) of the proximal denoiser when the

Author: Xiaozhen Gan
convex problem is actually solved to its minimum.

Differences from the official tuning (denoising/validation_proximal_denoisers.py):
  * solver: FISTA + adaptive restart (official accelerated_gd rule), stop when the
    relative update < 1e-7 (validated in step 1: max PSNR error 0.00022 dB vs. the true
    minimum), cap 3000 iterations. Official tuning stopped at tol 5e-5 (~215 its on average).
  * grid search: copy of the official coarse-to-fine tool with the mu-index bug fixed
    (project/validate_coarse_to_fine_fixed.py).
Unchanged: model Sigma_25_t_10 (pruned, as at test time), Set12 validation images,
official validation noise (torch.manual_seed(0), one 512x512 field), PSNR with
data_range=1, initial values p1_init=1, p2_init=1, p2_max=20, gamma_2_stop=1.1.
No BSD68 (test) image is used.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "project"), str(ROOT / "official")]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import pandas as pd
import torch
from torchmetrics.functional import peak_signal_noise_ratio as psnr
from torchmetrics.image import StructuralSimilarityIndexMeasure

import solver_check as sc
from validate_coarse_to_fine_fixed import ValidateCoarseToFine

SET12 = [f"{i:02d}.png" for i in range(1, 13)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tol", type=float, default=1e-7)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=ROOT / "results/explore/retune_converged")
    parser.add_argument("--score-only", type=str, nargs="+", default=None,
                        help="one or more 'lambda,mu' points: evaluate them (appended to per_point_log.csv) and exit."
                             " Used for timing and for the fine lambda scan after the coarse-to-fine search.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    sc.TOL = args.tol

    torch.manual_seed(0)
    noise = torch.zeros((1, 1, 512, 512)).normal_()
    model = sc.prepare_model(args.device)
    images = []
    for name, clean in sc.load_set12(SET12):
        h, w = clean.shape[2:]
        images.append((name, clean.to(args.device), (clean + 25 / 255 * noise[:, :, :h, :w]).to(args.device)))
    ssim = StructuralSimilarityIndexMeasure().to(args.device)
    nothing = lambda *a: None
    log_path = args.output / "per_point_log.csv"

    def score(lmbd, mu):
        started = time.perf_counter()
        psnrs, ssims, iters, capped = [], [], [], 0
        with torch.no_grad():
            for name, clean, noisy in images:
                x, k, info = sc.solve("fista_restart", model, noisy, lmbd, mu, args.max_iter, nothing)
                psnrs.append(psnr(x, clean, data_range=1).item())
                ssims.append(ssim(x, clean).item())
                iters.append(k)
                capped += info["stop_reason"] == "max_iter"
        result = (sum(psnrs) / len(psnrs), sum(ssims) / len(ssims), sum(iters) / len(iters))
        row = {"lmbd": lmbd, "mu": mu, "psnr": result[0], "ssim": result[1], "mean_iters": result[2],
               "max_iters": max(iters), "images_hit_cap": capped, "seconds": time.perf_counter() - started}
        pd.DataFrame([row]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
        print(f"  lambda={lmbd:.5g} mu={mu:.5g}: PSNR={result[0]:.4f} iters(mean/max)={result[2]:.0f}/{max(iters)} "
              f"capped={capped} time={row['seconds']:.0f}s", flush=True)
        return result

    if args.score_only:
        for point in args.score_only:
            lmbd, mu = map(float, point.split(","))
            score(lmbd, mu)
        write_best(args.output)
        return

    manifest = {"model": "official Sigma_25_t_10, pruned; L from 400x400 grid, 100 power iterations",
                "L": model.L.item(), "validation_images": SET12,
                "noise": "official validation noise: torch.manual_seed(0); (1,1,512,512) cropped; sigma=25/255",
                "solver": "FISTA + adaptive restart (transcription of official accelerated_gd, verified identical)",
                "stop": {"relative_update_tol": args.tol, "max_iter": args.max_iter,
                         "validation": "results/explore/stop_rule_check/vs_bottom.csv (max |PSNR err| 2.2e-4 dB)"},
                "grid_search": "project/validate_coarse_to_fine_fixed.py (official tool, mu index bug fixed: ind[0] -> ind[1])",
                "grid_settings": {"p1_init": 1, "p2_init": 1, "p2_max": 20, "gamma_2_stop": 1.1,
                                  "other": "official defaults (gamma1=gamma2=3, decay 0.5, grid 3x3, gamma_stop=1.05)"},
                "official_reference": {"lambda": 11.31370849898476, "mu": 16.0,
                                       "source": "official/denoising/validation_scores/validation_scores_sigma_val_25_sigma_25_t_10.csv"},
                "device": args.device, "torch": torch.__version__}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    validator = ValidateCoarseToFine(score, dir_name=str(args.output), exp_name="converged_fista_sigma25_t10",
                                     p1_init=1, p2_init=1, p2_max=20, freeze_p2=False, gamma_2_stop=1.1)
    previous = args.output / f"{validator.exp_name}.csv"
    if previous.exists():  # resume: already-scored points are skipped by the tool
        validator.scores = pd.read_csv(previous, index_col=0)
        print(f"resuming with {len(validator.scores)} scored points", flush=True)
    validator.run()
    write_best(args.output)


def write_best(output):
    """Best point over everything scored in this output directory (grid search + fine scan)."""
    log = pd.read_csv(output / "per_point_log.csv").drop_duplicates(["lmbd", "mu"], keep="last").reset_index(drop=True)
    best = log.loc[log.psnr.idxmax()]
    result = {"lambda_star": float(best.lmbd), "mu_star": float(best.mu), "validation_psnr": float(best.psnr),
              "mean_iters": float(best.mean_iters), "points_scored": int(len(log))}
    (output / "best.json").write_text(json.dumps(result, indent=2) + "\n")
    print("BEST " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
