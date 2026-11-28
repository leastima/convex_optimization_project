"""Diagnostic (NOT a tuning step): is early stopping equivalent to 'solve to the minimum

Author: Xiaozhen Gan
with a smaller lambda'?

Part 1 (validation, Set12, official validation noise): official 200-step AdaGD vs. the
converged solution at the official (lambda, mu). Does early stopping also win on Set12,
where lambda was tuned at convergence?

Part 2 (diagnostic on BSD68 — test images, oracle-style, no parameter is selected from it):
converged FISTA+restart with mu=16 and lambda in a grid below the official value; compare
each to A (official 200-step AdaGD). If some smaller lambda matches A, early stopping acts
like weaker regularization; if none does, early stopping is a genuinely different estimator.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "project"), str(ROOT / "official")]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
import pandas as pd
import torch

from models import utils
import solver_check as sc
from iteration_sweep import load_inputs

DEVICE = "cpu"  # set from --device in main()
L0, M0 = 11.31370849898476, 16.0
LAMBDAS = [9.0, 9.5, 10.0, 10.5, 11.0]


def psnr(x, clean):
    return (-10 * torch.log10(((x.detach().cpu().double() - clean.double()) ** 2).mean())).item()


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None, help="first N BSD68 images in part 2 (quick check)")
    parser.add_argument("--output", type=Path, default=ROOT / "results/explore/diag_early_stop_vs_lambda")
    args = parser.parse_args()
    DEVICE, out = args.device, args.output
    if (out / "manifest.json").exists():
        raise RuntimeError(f"Refusing to overwrite an existing run: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    sc.TOL = 1e-7
    nothing = lambda *a: None

    # ---- Part 1: Set12, official validation noise
    torch.manual_seed(0)
    noise = torch.zeros((1, 1, 512, 512)).normal_()
    model = sc.prepare_model(DEVICE)
    rows = []
    with torch.no_grad():
        for name, clean in sc.load_set12([f"{i:02d}.png" for i in range(1, 13)]):
            h, w = clean.shape[2:]
            y = (clean + 25 / 255 * noise[:, :, :h, :w]).to(DEVICE)
            xa, _ = utils.AdaGD(y, model, lmbd=L0, mu=M0, max_iter=200, tol=1e-6)
            xb, _, _ = sc.solve("fista_restart", model, y, L0, M0, 3000, nothing)
            rows.append({"image": name, "A_200step": psnr(xa, clean), "B_converged": psnr(xb, clean)})
    p1 = pd.DataFrame(rows)
    p1.to_csv(out / "part1_set12.csv", index=False)
    part1 = {"A_mean": p1.A_200step.mean(), "B_mean": p1.B_converged.mean(),
             "B_minus_A": (p1.B_converged - p1.A_200step).mean(),
             "n_A_better": int((p1.A_200step > p1.B_converged).sum())}
    print("PART1 " + json.dumps(part1), flush=True)

    # ---- Part 2: BSD68 (diagnostic only)
    model, inputs = load_inputs(DEVICE)
    tests = [r for r in inputs if r[0] == "test"][:args.limit]
    abc = pd.read_csv(ROOT / "results/explore/bsd68_abc/per_image.csv")
    a_psnr = abc[abc.group == "A"].set_index("image").psnr_db
    b_psnr = abc[abc.group == "B"].set_index("image").psnr_db
    rows = []
    with torch.no_grad():
        for _, filename, clean, noisy in tests:
            y = noisy.to(DEVICE)
            for lmbd in LAMBDAS:
                x, it, _ = sc.solve("fista_restart", model, y, lmbd, M0, 3000, nothing)
                rows.append({"image": filename, "lmbd": lmbd, "psnr_db": psnr(x, clean), "iterations": it})
            print(f"{filename} done", flush=True)
    p2 = pd.DataFrame(rows)
    p2.to_csv(out / "part2_bsd68.csv", index=False)
    table = []
    for lmbd, g in p2.groupby("lmbd"):
        g = g.set_index("image").psnr_db
        diff = (g - a_psnr.loc[g.index]).to_numpy()
        table.append({"lmbd": lmbd, "mean_psnr": g.mean(), "minus_A_db": diff.mean(),
                      "n_better_than_A": int((diff > 0).sum())})
    table.append({"lmbd": L0, "mean_psnr": b_psnr.mean(), "minus_A_db": (b_psnr - a_psnr).mean(),
                  "n_better_than_A": int((b_psnr > a_psnr).sum())})
    t = pd.DataFrame(table).sort_values("lmbd")
    t.to_csv(out / "part2_summary.csv", index=False)
    print(t.to_string(index=False), flush=True)
    (out / "manifest.json").write_text(json.dumps({
        "nature": "diagnostic; BSD68 is used only to explain a mechanism, no parameter is selected from it",
        "part1": part1, "part2_lambdas": LAMBDAS, "mu": M0,
        "solver": "FISTA+restart tol 1e-7 cap 3000; A = official AdaGD 200 steps"}, indent=2) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
