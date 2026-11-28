"""Why does the 200-step early-stopped AdaGD (A) beat the exact minimizer (B)?

Author: Xiaozhen Gan

Hypothesis: gradient descent removes high-curvature components (noise, quadratic part of the
spline potentials) within a few steps, while low-curvature components (edges sitting in the
linear part of the potentials, Hessian ~ I there) converge slowly. On those, the regularizer
applies a constant pull that slowly shrinks edge contrast (the TV-like contrast-loss bias).
Stopping early keeps edge contrast that the exact minimizer gives away.

Predictions tested on BSD68 (diagnostic: explains a mechanism, selects nothing):
  P1  d = x_A - x_B lives in low-curvature directions: its Rayleigh quotient d'Hd/d'd
      (H = Hessian of the objective at x_B, in [1, kappa]) is close to 1 and far below
      that of the noise y - x_clean.
  P2  A's PSNR advantage comes from edge pixels (top 10% clean-gradient magnitude), not flat ones.
  P3  A keeps more edge contrast than B: mean |grad x| on the edge mask is higher for A,
      closer to the clean image.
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


def hvp(model, x, v, lmbd, mu):
    """Hessian-vector product of 0.5||x-y||^2 + (lmbd/mu) R(mu x): v + lmbd*mu*H_R(mu x) v,
    by central differences of the gradient lmbd*gradR(mu x) (piecewise-linear splines)."""
    eps = 1e-3 * (v.numel() ** 0.5) / v.norm()
    plus = model(mu * (x + eps * v))
    minus = model(mu * (x - eps * v))
    return v + lmbd * (plus - minus) / (2 * eps)


def rayleigh(model, x, v, lmbd, mu):
    return (torch.sum(v * hvp(model, x, v, lmbd, mu)) / torch.sum(v * v)).item()


def grad_mag(img):
    gx = img[..., :, 1:] - img[..., :, :-1]
    gy = img[..., 1:, :] - img[..., :-1, :]
    return torch.sqrt(gx[..., :-1, :] ** 2 + gy[..., :, :-1] ** 2)


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None, help="first N BSD68 images (quick check)")
    parser.add_argument("--output", type=Path, default=ROOT / "results/explore/mechanism")
    args = parser.parse_args()
    DEVICE, out = args.device, args.output
    if (out / "summary.json").exists():
        raise RuntimeError(f"Refusing to overwrite an existing run: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    sc.TOL = 1e-7
    nothing = lambda *a: None
    model, inputs = load_inputs(DEVICE)
    tests = [r for r in inputs if r[0] == "test"]
    if args.limit:
        tests = tests[:args.limit]
    kappa = 1 + L0 * M0 * model.L.item()
    rows = []
    with torch.no_grad():
        for _, name, clean_cpu, noisy_cpu in tests:
            clean, y = clean_cpu.to(DEVICE), noisy_cpu.to(DEVICE)
            xa, _ = utils.AdaGD(y, model, lmbd=L0, mu=M0, max_iter=200, tol=1e-6)
            xb, _, _ = sc.solve("fista_restart", model, y, L0, M0, 3000, nothing)
            d = xa - xb
            g = torch.Generator(device="cpu").manual_seed(1)
            white = torch.randn(y.shape, generator=g).to(DEVICE)
            r = {"image": name,
                 "q_d_A_minus_B": rayleigh(model, xb, d, L0, M0),
                 "q_noise": rayleigh(model, xb, y - clean, L0, M0),
                 "q_removed_y_minus_B": rayleigh(model, xb, y - xb, L0, M0),
                 "q_error_B": rayleigh(model, xb, xb - clean, L0, M0),
                 "q_white": rayleigh(model, xb, white, L0, M0)}
            # regions from the clean image (cropped to the gradient grid)
            gm = grad_mag(clean)[0, 0]
            crop = lambda t: t[0, 0, :-1, :-1]
            ea, eb = (crop(xa) - crop(clean)) ** 2, (crop(xb) - crop(clean)) ** 2
            edge = gm >= torch.quantile(gm.flatten().float().cpu(), 0.90).to(DEVICE)
            flat = gm <= torch.quantile(gm.flatten().float().cpu(), 0.50).to(DEVICE)
            dsse_total = (eb.sum() - ea.sum()).item()  # >0: A better
            r.update({"psnr_A": (-10 * torch.log10(((xa - clean) ** 2).mean())).item(),
                      "psnr_B": (-10 * torch.log10(((xb - clean) ** 2).mean())).item(),
                      "dSSE_total": dsse_total,
                      "dSSE_edge": (eb[edge].sum() - ea[edge].sum()).item(),
                      "dSSE_flat": (eb[flat].sum() - ea[flat].sum()).item(),
                      "d_energy_share_edge": ((crop(d) ** 2)[edge].sum() / (crop(d) ** 2).sum()).item(),
                      "contrast_edge_clean": gm[edge].mean().item(),
                      "contrast_edge_A": grad_mag(xa)[0, 0][edge].mean().item(),
                      "contrast_edge_B": grad_mag(xb)[0, 0][edge].mean().item(),
                      "contrast_flat_A": grad_mag(xa)[0, 0][flat].mean().item(),
                      "contrast_flat_B": grad_mag(xb)[0, 0][flat].mean().item(),
                      "contrast_flat_clean": gm[flat].mean().item()})
            rows.append(r)
            print(f"{name}: q(d)={r['q_d_A_minus_B']:.2f} q(noise)={r['q_noise']:.1f} "
                  f"edge share of dSSE={r['dSSE_edge']/r['dSSE_total'] if r['dSSE_total'] else float('nan'):.2f} "
                  f"contrast edge A/B/clean={r['contrast_edge_A']:.4f}/{r['contrast_edge_B']:.4f}/{r['contrast_edge_clean']:.4f}",
                  flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image.csv", index=False)
    s = {"kappa": kappa, "n": len(df),
         "rayleigh_median": {c: float(df[c].median()) for c in df if c.startswith("q_")},
         "dSSE_sum_total": float(df.dSSE_total.sum()), "dSSE_sum_edge": float(df.dSSE_edge.sum()),
         "dSSE_sum_flat": float(df.dSSE_flat.sum()),
         "edge_pixels_fraction": 0.10, "flat_pixels_fraction": 0.50,
         "median_d_energy_share_on_edges": float(df.d_energy_share_edge.median()),
         "contrast_edge_mean": {k: float(df[f"contrast_edge_{k}"].mean()) for k in ("clean", "A", "B")},
         "contrast_flat_mean": {k: float(df[f"contrast_flat_{k}"].mean()) for k in ("clean", "A", "B")},
         "n_images_A_more_edge_contrast": int((df.contrast_edge_A > df.contrast_edge_B).sum())}
    (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print("SUMMARY " + json.dumps(s, indent=2), flush=True)


if __name__ == "__main__":
    main()
