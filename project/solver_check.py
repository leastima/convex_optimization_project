"""Step 1 of the exploration: compare solvers on the CRR-NN proximal denoising problem.

Author: Xiaozhen Gan

    min_x 0.5*||x - y||^2 + (lmbd/mu) * R(mu x)      (paper eq. 42 with H = I)

Solvers (iterations transcribed from official models/utils.py so that the
trajectory can be recorded; each transcription is checked against the
unmodified official function after 200 iterations):
  gd            fixed step 1/(1 + lmbd*mu*L)                  (baseline, O(1/k))
  adagd         official AdaGD (adaptive step, no momentum)   (used by official tests)
  fista         official accelerated_gd, no restart           (paper's Algorithm 1)
  fista_restart official accelerated_gd, ada_restart=True
  fista_sc_restart  ada_restart=True, use_strong_convexity=True (the line commented out
                    in official denoising/test_proximal_denoisers.py)

Stop rule ("reached the bottom"): relative update < 1e-8 on a non-restart step,
or an exactly zero step, or 3000 iterations.

Inputs: Set12 images with the official validation noise (torch.manual_seed(0),
one 512x512 noise field shared by all images). No test (BSD68) data is used.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "official"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
sys.path[:0] = [str(OFFICIAL), str(ROOT / "project")]

import cv2
import numpy as np
import pandas as pd
import torch

from models import utils
from iteration_sweep import StableObjective  # teammate's float64 objective

SOLVERS = ["gd", "adagd", "fista", "fista_restart", "fista_sc_restart"]
TOL = 1e-8
MAX_ITER = 3000
# iterations at which objective/PSNR are recorded (log-spaced, plus every stop point)
RECORD = sorted(set([0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300,
                     400, 500, 700, 1000, 1500, 2000, 2500, 3000]))


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def load_set12(names):
    images = []
    for name in names:
        image = cv2.imread(str(OFFICIAL / "training/data/images/BSD/Set12" / name))
        images.append((name, torch.from_numpy(np.float32(image[:, :, 0] / 255.0))[None, None]))
    return images


def prepare_model(device):
    model = utils.load_model("Sigma_25_t_10", device=device)
    model.eval()
    model.activation.cache_constraint()
    model.prune(prune_filters=True, collapse_filters=False, change_splines_to_clip=False)
    model.initializeEigen(size=400)
    with torch.no_grad():
        model.L.data = model.precise_lipschitz_bound(n_iter=100)
    return model


def solve(name, model, y, lmbd, mu, max_iter, on_record, stop=True):
    """Run one solver from x0 = y. on_record(k, x, info) is called at RECORD iterations.
    Returns (x, iterations_done, info)."""
    L = model.L.item()
    grad = lambda v: (v - y) + lmbd * model(mu * v)
    info = {"restarts": 0, "zero_step_at": None, "stop_reason": "max_iter"}
    x = y.clone()
    on_record(0, x, info)

    if name == "gd":
        alpha = 1 / (1 + mu * lmbd * L)
        for k in range(1, max_iter + 1):
            x_old = x
            x = x - alpha * grad(x)
            if k in RECORD:
                on_record(k, x, info)
            if stop and (torch.norm(x_old - x) / torch.norm(x_old)).item() < TOL:
                info["stop_reason"] = "tol"
                break
        return x, k, info

    if name == "adagd":
        # official AdaGD: one tiny initial step, then the adaptive loop
        x_old = x.clone()
        alpha = 1e-5
        g = grad(x_old)
        x = x_old - alpha * g
        theta = float("inf")
        for k in range(1, max_iter + 1):
            g_old = g
            g = grad(x)
            alpha_1 = (torch.norm(x - x_old) / (1e-10 + torch.norm(g - g_old))).item() / 2
            alpha_2 = math.sqrt(1 + theta) * alpha
            alpha_old, alpha = alpha, min(alpha_1, alpha_2)
            x_old = x.clone()
            x = x - alpha * g
            theta = alpha / (alpha_old + 1e-10)
            if k in RECORD:
                on_record(k, x, info)
            if alpha == 0.0:
                info["zero_step_at"] = k
                info["stop_reason"] = "zero_step"
                break
            if stop and (torch.norm(x_old - x) / torch.norm(x_old)).item() < TOL:
                info["stop_reason"] = "tol"
                break
        return x, k, info

    # FISTA family (official accelerated_gd)
    restart = name in ("fista_restart", "fista_sc_restart")
    strong = name == "fista_sc_restart"
    alpha = 1 / (1 + mu * lmbd * L)
    z = x.clone()
    t = 1.0
    for k in range(1, max_iter + 1):
        x_old = x.clone()
        step = alpha * grad(z)
        x = z - step
        t_old = t
        t = 0.5 * (1 + math.sqrt(1 + 4 * t ** 2))
        gamma = (1 - math.sqrt(alpha)) / (1 + math.sqrt(alpha)) if strong else (t_old - 1) / t
        z = x + gamma * (x - x_old)
        restarted = False
        if restart and torch.sum(step * (x - x_old)) > 0:
            t = 1.0
            z = x_old.clone()
            x = x_old.clone()
            info["restarts"] += 1
            restarted = True
        if k in RECORD:
            on_record(k, x, info)
        if stop and not restarted:
            if (torch.norm(x_old - x) / torch.norm(x_old)).item() < TOL:
                info["stop_reason"] = "tol"
                break
    return x, k, info


def verify_transcriptions(model, y, lmbd, mu):
    """Our transcriptions must match the unmodified official functions after 200 iterations."""
    nothing = lambda *a: None
    checks = {}
    with torch.no_grad():
        ref, _ = utils.AdaGD(y, model, lmbd=lmbd, mu=mu, max_iter=200, tol=0.0)
        ours, _, _ = solve("adagd", model, y, lmbd, mu, 200, nothing, stop=False)
        checks["adagd"] = ((ref - ours).norm() / ref.norm()).item()
        for name, kw in [("fista", dict(ada_restart=False)),
                         ("fista_restart", dict(ada_restart=True)),
                         ("fista_sc_restart", dict(ada_restart=True, use_strong_convexity=True))]:
            ref, _, _ = utils.accelerated_gd(y, model, lmbd=lmbd, mu=mu, max_iter=200, tol=0.0, **kw)
            ours, _, _ = solve(name, model, y, lmbd, mu, 200, nothing, stop=False)
            checks[name] = ((ref - ours).norm() / ref.norm()).item()
    for name, diff in checks.items():
        assert diff < 1e-4, (name, diff)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--images", nargs="+", default=["01.png", "05.png", "09.png", "12.png"])
    parser.add_argument("--params", nargs="+", default=["11.31370849898476,16", "4,16", "32,16"],
                        help="lambda,mu pairs")
    parser.add_argument("--solvers", nargs="+", default=SOLVERS, choices=SOLVERS)
    parser.add_argument("--output", type=Path, default=ROOT / "results/explore/solver_check")
    parser.add_argument("--tol", type=float, default=TOL, help="relative-update stop tolerance")
    args = parser.parse_args()
    globals()["TOL"] = args.tol
    if (args.output / "summary.csv").exists():
        raise RuntimeError(f"Refusing to overwrite an existing run: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    # official validation noise: seed 0, one 512x512 field, cropped per image
    torch.manual_seed(0)
    noise = torch.zeros((1, 1, 512, 512)).normal_()
    model = prepare_model(args.device)
    L = model.L.item()
    images = load_set12(args.images)
    params = [tuple(map(float, p.split(","))) for p in args.params]
    print(f"L = {L:.6f}; images = {args.images}; params = {params}", flush=True)

    rows, summary = [], []
    checks = None
    for lmbd, mu in params:
        objective = StableObjective(model, lmbd, mu)
        for name_img, clean_cpu in images:
            h, w = clean_cpu.shape[2:]
            noisy_cpu = clean_cpu + 25 / 255 * noise[:, :, :h, :w]
            clean, y = clean_cpu.to(args.device), noisy_cpu.to(args.device)
            if checks is None:
                checks = verify_transcriptions(model, y, lmbd, mu)
                print(f"transcription checks vs official (relative diff at 200 its): {checks}", flush=True)
            for solver in args.solvers:
                clock = {"solver_seconds": 0.0, "last": None}

                def on_record(k, x, info):
                    sync(args.device)
                    now = time.perf_counter()
                    if clock["last"] is not None:
                        clock["solver_seconds"] += now - clock["last"]
                    x_cpu = x.detach().cpu()
                    rows.append({"lmbd": lmbd, "mu": mu, "image": name_img, "solver": solver, "iter": k,
                                 "objective": objective(x_cpu, noisy_cpu),
                                 "psnr_db": (-10 * torch.log10(((x_cpu.double() - clean_cpu.double()) ** 2).mean())).item(),
                                 "solver_seconds": clock["solver_seconds"], "restarts": info["restarts"]})
                    sync(args.device)
                    clock["last"] = time.perf_counter()

                with torch.no_grad():
                    x, iters, info = solve(solver, model, y, lmbd, mu, MAX_ITER, on_record)
                    on_record(iters, x, info)  # final point (may duplicate a RECORD iteration)
                final = rows[-1]
                summary.append({"lmbd": lmbd, "mu": mu, "image": name_img, "solver": solver,
                                "iterations": iters, "stop_reason": info["stop_reason"],
                                "restarts": info["restarts"], "final_objective": final["objective"],
                                "final_psnr_db": final["psnr_db"], "solver_seconds": final["solver_seconds"]})
                print(f"lmbd={lmbd:.3g} mu={mu:g} {name_img} {solver:17s} iters={iters:5d} "
                      f"({info['stop_reason']}, restarts={info['restarts']}) "
                      f"obj={final['objective']:.6f} PSNR={final['psnr_db']:.5f} "
                      f"time={final['solver_seconds']:.1f}s", flush=True)
            pd.DataFrame(rows).to_csv(args.output / "trajectories.csv", index=False)
            pd.DataFrame(summary).to_csv(args.output / "summary.csv", index=False)

    (args.output / "manifest.json").write_text(json.dumps({
        "model": "official Sigma_25_t_10 (pruned, L from 400x400 grid, 100 power iterations)",
        "L": L, "images": args.images, "params": params, "solvers": args.solvers,
        "tol_relative_update": args.tol, "max_iter": MAX_ITER, "device": args.device,
        "noise": "official validation noise: torch.manual_seed(0); one (1,1,512,512) field cropped",
        "objective": "teammate StableObjective (float64 CPU, piecewise-linear activation integral)",
        "transcription_checks_rel_diff_at_200": checks,
        "torch": torch.__version__}, indent=2) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
