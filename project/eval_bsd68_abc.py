"""Step 3 of the exploration: paired comparison on BSD68 (test set).

Author: Xiaozhen Gan

All groups use the identical noisy inputs (teammate's load_inputs, which reproduces the
official test noise stream) and the same pruned Sigma_25_t_10 model.

  A        official (lambda, mu) = (11.3137, 16); official AdaGD, max_iter=200, tol=1e-6
           (exactly the official test protocol; reference 28.0695 dB in the official CSV)
  B        official (lambda, mu); FISTA + restart solved to the minimum (tol 1e-7, cap 3000)
  B_adagd  official (lambda, mu); official AdaGD with no early stop, run until its step is
           exactly zero or 3000 iterations (cross-check that B really is the minimum)
  C        re-tuned (lambda*, mu*) from step 2 (results/explore/retune_converged/best.json);
           FISTA + restart solved to the minimum

(lambda*, mu*) were chosen on Set12 only; BSD68 is used here for the first time.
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

from models import utils
import solver_check as sc
from iteration_sweep import load_inputs, StableObjective

OFFICIAL_LMBD, OFFICIAL_MU = 11.31370849898476, 16.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--groups", nargs="+", default=["A", "B", "B_adagd", "C"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/explore/bsd68_abc")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    sc.TOL = 1e-7

    best = json.loads((ROOT / "results/explore/retune_converged/best.json").read_text())
    params = {"A": (OFFICIAL_LMBD, OFFICIAL_MU), "B": (OFFICIAL_LMBD, OFFICIAL_MU),
              "B_adagd": (OFFICIAL_LMBD, OFFICIAL_MU), "C": (best["lambda_star"], best["mu_star"])}

    model, inputs = load_inputs(args.device)  # official test noise stream (CPU, seed 0)
    tests = [r for r in inputs if r[0] == "test"]
    assert len(tests) == 68
    if args.limit:
        tests = tests[:args.limit]
    objectives = {g: StableObjective(model, *params[g]) for g in args.groups}
    nothing = lambda *a: None
    out_csv = args.output / "per_image.csv"
    if out_csv.exists():
        raise RuntimeError(f"Refusing to overwrite an existing run: {args.output}")

    for idx, (_, filename, clean_cpu, noisy_cpu) in enumerate(tests):
        clean, noisy = clean_cpu.to(args.device), noisy_cpu.to(args.device)
        rows = []
        for g in args.groups:
            lmbd, mu = params[g]
            sc.sync(args.device)
            tick = time.perf_counter()
            with torch.no_grad():
                if g == "A":
                    x, it = utils.AdaGD(noisy, model, lmbd=lmbd, mu=mu, max_iter=200, tol=1e-6)
                    it, stop = it + 1, "official"
                elif g == "B_adagd":
                    x, it, info = sc.solve("adagd", model, noisy, lmbd, mu, 3000, nothing, stop=False)
                    stop = info["stop_reason"]
                else:
                    x, it, info = sc.solve("fista_restart", model, noisy, lmbd, mu, 3000, nothing)
                    stop = info["stop_reason"]
            sc.sync(args.device)
            seconds = time.perf_counter() - tick
            x_cpu = x.detach().cpu()
            rows.append({"index": idx, "image": filename, "group": g, "lmbd": lmbd, "mu": mu,
                         "psnr_db": (-10 * torch.log10(((x_cpu.double() - clean_cpu.double()) ** 2).mean())).item(),
                         "objective": objectives[g](x_cpu, noisy_cpu), "iterations": it,
                         "stop_reason": stop, "seconds": seconds})
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        print(f"{idx+1}/{len(tests)} {filename} " + " ".join(
            f"{r['group']}={r['psnr_db']:.4f}({r['iterations']})" for r in rows), flush=True)

    d = pd.read_csv(out_csv)
    means = d.groupby("group").psnr_db.mean().to_dict()
    (args.output / "manifest.json").write_text(json.dumps({
        "groups": {g: {"lambda": params[g][0], "mu": params[g][1]} for g in args.groups},
        "solvers": {"A": "official utils.AdaGD max_iter=200 tol=1e-6",
                    "B": "FISTA+restart tol 1e-7 cap 3000", "C": "FISTA+restart tol 1e-7 cap 3000",
                    "B_adagd": "AdaGD transcription, no tol stop, until zero step or 3000"},
        "inputs": "project/iteration_sweep.load_inputs (official test noise stream, CPU seed 0)",
        "retuned_from": best, "image_count": int(d.image.nunique()), "mean_psnr_db": means,
        "official_csv_reference_A": 28.06952667236328, "device": args.device,
        "torch": torch.__version__}, indent=2) + "\n")
    print("MEANS " + json.dumps(means), flush=True)


if __name__ == "__main__":
    main()
