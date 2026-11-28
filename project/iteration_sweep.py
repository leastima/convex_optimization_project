"""Trace fixed-objective AdaGD on all BSD68 images and Set12 validation.

The updates below are transcribed from upstream models.utils.AdaGD, with the
relative-update early stop disabled. An exact zero-step absorbing state is
detected and carried forward to requested budgets without redundant computation.
Clean images participate only in diagnostic scoring, never in solver updates.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "official"
sys.path.insert(0, str(OFFICIAL))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from torchmetrics import StructuralSimilarityIndexMeasure
from models import utils
from training.data import dataset

BUDGETS = [0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]


class StableObjective:
    """Integrate the actual cached piecewise-linear activations in float64.

This is the same regularizer up to an additive constant, with psi_i(0)=0.
It avoids cancellation of the upstream quadratic B-spline formula far from
the knots. Actual effective float32 convolution weights are frozen before
conversion to double, so zero-mean parametrizations are not re-evaluated.
"""
    def __init__(self, model, lmbd, mu):
        self.layers = [(layer.weight.detach().cpu().double(), layer.padding, layer.dilation, layer.groups)
                       for layer in model.conv_layer.conv_layers]
        self.activation = copy.deepcopy(model.activation).cpu().double()
        self.coeff = model.activation.projected_coefficients.detach().cpu().double()
        self.delta = model.activation.grid.item()
        self.n = self.coeff.shape[1]
        self.center = self.n // 2
        self.areas = torch.zeros_like(self.coeff)
        self.areas[:, 1:] = torch.cumsum(.5 * (self.coeff[:, :-1] + self.coeff[:, 1:]) * self.delta, dim=1)
        self.areas -= self.areas[:, self.center:self.center+1].clone()
        self.lmbd, self.mu = lmbd, mu
        for parameter in self.activation.parameters():
            parameter.requires_grad_(False)

    def convolution(self, x):
        for weight, padding, dilation, groups in self.layers:
            x = torch.nn.functional.conv2d(x, weight, padding=padding, dilation=dilation, groups=groups)
        return x

    def gradient(self, x):
        value = self.activation(self.convolution(x))
        for weight, padding, dilation, groups in reversed(self.layers):
            value = torch.nn.functional.conv_transpose2d(value, weight, padding=padding, dilation=dilation, groups=groups)
        return value

    def regularizer(self, x):
        z = self.convolution(x)
        z_clipped = z.clamp(-self.center*self.delta, (self.n-1-self.center)*self.delta)
        interval = (torch.floor(z_clipped/self.delta).long() + self.center).clamp(0, self.n-2)
        offsets = torch.arange(self.coeff.shape[0]).view(1, -1, 1, 1) * self.n
        indexes = interval + offsets
        c = self.coeff.reshape(-1)
        a = self.areas.reshape(-1)
        lower = (interval-self.center).double() * self.delta
        local = z_clipped - lower
        slope = (c[indexes+1]-c[indexes])/self.delta
        value = a[indexes] + c[indexes]*local + .5*slope*local**2
        boundary_slope = torch.where(z < -self.center*self.delta,
                                     self.coeff[:, 0].view(1, -1, 1, 1),
                                     self.coeff[:, -1].view(1, -1, 1, 1))
        value = value + boundary_slope*(z-z_clipped)
        return value.sum()

    def __call__(self, x, y):
        x, y = x.double(), y.double()
        return (.5*((x-y)**2).sum() + self.lmbd/self.mu * self.regularizer(self.mu*x)).item()


def load_inputs(device):
    # Preserve the exact CPU-noise stream used by the previous full evaluation.
    torch.manual_seed(0)
    random.seed(42)
    data = dataset.H5PY(str(OFFICIAL / "training/data/preprocessed/BSD/test.h5"))
    loader = DataLoader(Subset(data, range(68)), batch_size=1, shuffle=False)
    model = utils.load_model("Sigma_25_t_10", device=device)
    model.eval()
    model.activation.cache_constraint()
    model.prune(prune_filters=True, collapse_filters=False, change_splines_to_clip=False)
    model.initializeEigen(size=400)
    with torch.no_grad():
        model.L.data = model.precise_lipschitz_bound(n_iter=100)
    StructuralSimilarityIndexMeasure().to(device)
    names = sorted((OFFICIAL / "training/data/images/BSD/Set68").glob("*.png"))
    result = []
    for index, clean in enumerate(loader):
        noisy = clean + 25/255*torch.empty(clean.shape).normal_()
        result.append(("test", names[int(data.keys_list[index])].name, clean, noisy))
    # Independent fixed validation noise; never use test ground truth to stop.
    generator = torch.Generator(device="cpu").manual_seed(12345)
    from PIL import Image
    for path in sorted((OFFICIAL / "training/data/images/BSD/Set12").glob("*.png")):
        # PNG images are grayscale replicated across channels, as checked below.
        image = np.asarray(Image.open(path))
        if image.ndim == 3:
            assert np.array_equal(image[:, :, 0], image[:, :, 2])
            image = image[:, :, 0]
        clean = torch.from_numpy(np.float32(image/255.))[None, None]
        noisy = clean + 25/255*torch.randn(clean.shape, generator=generator)
        result.append(("validation", path.name, clean, noisy))
    # Validation is processed first, but all noise was already fixed above.
    return model, result[68:] + result[:68]


def psnr(x, clean):
    return (-10*torch.log10(((x-clean)**2).mean())).item()


def run_image(model, objective, clean_cpu, noisy_cpu, device, lmbd, mu, max_iter, output, identity, verify=False):
    split, filename = identity
    clean, noisy = clean_cpu.to(device), noisy_cpu.to(device)
    rows, snapshots = [], {}
    started = time.perf_counter()
    original_stop, zero_step = None, None
    x200 = None

    def capture(budget, x, alpha, rel_update):
        gradient = x-noisy + lmbd*model(mu*x)
        cpu = x.detach().cpu()
        mse = ((cpu.double()-clean_cpu.double())**2).mean().item()
        energy = objective(cpu, noisy_cpu)
        data_fidelity = .5*((cpu.double()-noisy_cpu.double())**2).sum().item()
        # Double-precision scoring and energy diagnostics, no clipping.
        rows.append({"split": split, "filename": filename, "budget": budget,
                     "pixel_updates": 0 if budget == 0 else budget+1,
                     "psnr_db": -10*math.log10(mse), "mse": mse,
                     "objective": energy,
                     "data_fidelity": data_fidelity,
                     "weighted_regularizer": energy-data_fidelity,
                     "relative_gradient_norm": (gradient.norm()/noisy.norm()).item(),
                     "relative_update": rel_update, "alpha": alpha,
                     "elapsed_with_diagnostics_seconds": time.perf_counter()-started,
                     "carried_after_zero_step": False})
        snapshots[budget] = cpu

    with torch.no_grad():
        x_old = noisy.clone()
        alpha = 1e-5
        grad = x_old-noisy + lmbd*model(mu*x_old)
        x = x_old-alpha*grad
        theta = float("inf")
        capture(0, noisy, 0., 0.)
        for i in range(max_iter):
            grad_old = grad.clone()
            grad = x-noisy + lmbd*model(mu*x)
            alpha_1 = (torch.norm(x-x_old)/(1e-10+torch.norm(grad-grad_old))).item()/2
            alpha_2 = math.sqrt(1+theta)*alpha
            alpha_old = alpha
            alpha = min(alpha_1, alpha_2)
            x_old = x.clone()
            x = x-alpha*grad
            theta = alpha/(alpha_old+1e-10)
            rel_update = (torch.norm(x_old-x)/torch.norm(x_old)).item()
            budget = i+1
            if original_stop is None and rel_update < 1e-6:
                original_stop = budget
            if budget == 200:
                x200 = x.clone()
            if budget in BUDGETS:
                capture(budget, x, alpha, rel_update)
            if alpha == 0.:
                zero_step = budget
                if budget not in BUDGETS:
                    capture(budget, x, alpha, rel_update)
                last = rows[-1]
                for remaining in BUDGETS:
                    if budget < remaining <= max_iter:
                        row = dict(last, budget=remaining, pixel_updates=remaining+1,
                                   carried_after_zero_step=True)
                        rows.append(row)
                        snapshots[remaining] = x.detach().cpu()
                if x200 is None and budget < 200:
                    x200 = x.clone()
                break
        if not torch.isfinite(x).all():
            raise RuntimeError(f"Nonfinite result: {identity}")
        check = None
        if verify:
            reference, _ = utils.AdaGD(noisy, model, lmbd=lmbd, mu=mu, max_iter=200, tol=0.)
            relative_difference = ((reference-x200).norm()/reference.norm()).item()
            assert relative_difference < 1e-4, relative_difference
            check = {"relative_output_difference_at_200": relative_difference,
                     "reference": "unmodified upstream AdaGD, max_iter=200, tol=0"}
    # Only selected frames for representative visual diagnosis, not all images.
    if split == "test" and filename in ["test023.png", "test001.png", "test068.png"]:
        np.savez_compressed(output / f"frames_{filename[:-4]}.npz",
                            clean=clean_cpu.numpy(), noisy=noisy_cpu.numpy(),
                            **{f"k_{k}": v.numpy() for k, v in snapshots.items()})
    return rows, {"split": split, "filename": filename,
                  "original_tol_first_hit": original_stop, "zero_step_at": zero_step,
                  "actual_loops": i+1, "max_budget": max_iter,
                  "noisy_sha256": hashlib.sha256(noisy_cpu.numpy().tobytes()).hexdigest(),
                  "prefix_check": check,
                  "wall_seconds": time.perf_counter()-started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-iter", type=int, choices=[k for k in BUDGETS if k >= 200], default=2000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--lmbd", type=float, default=None,
                        help="Fixed lambda; default is the author's validation choice.")
    parser.add_argument("--mu", type=float, default=None,
                        help="Fixed mu; default is the author's validation choice.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.lmbd is not None and args.lmbd <= 0) or (args.mu is not None and args.mu <= 0):
        parser.error("--lmbd and --mu must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "checkpoints.csv").exists():
        raise RuntimeError("Refusing to overwrite an existing sweep")
    torch.set_num_threads(4)
    started = time.perf_counter()
    model, inputs = load_inputs(args.device)
    val = pd.read_csv(OFFICIAL / "denoising/validation_scores/validation_scores_sigma_val_25_sigma_25_t_10.csv")
    best = val.loc[val.psnr.idxmax()]
    lmbd = float(best.p1) if args.lmbd is None else args.lmbd
    mu = float(best.p2) if args.mu is None else args.mu
    objective = StableObjective(model, lmbd, mu)
    # A directional finite-difference check on the actual objective primitive.
    with torch.no_grad():
        probe = inputs[0][2][:, :, :40, :40].double()
        direction = torch.linspace(-1, 1, probe.numel()).reshape_as(probe)
        direction /= direction.norm()
        x = mu*probe
        analytic = (objective.gradient(x)*direction).sum().item()
        step = 1e-4
        finite = ((objective.regularizer(x+step*direction)-objective.regularizer(x-step*direction))/(2*step)).item()
        assert abs(analytic-finite) < 1e-6, (analytic, finite)
    manifest = {"model": "official Sigma_25_t_10", "lambda": lmbd, "mu": mu,
                "parameter_source": {"lambda": "author_validation" if args.lmbd is None else "explicit_argument",
                                     "mu": "author_validation" if args.mu is None else "explicit_argument"},
                "sigma": 25, "device": args.device, "budgets": [k for k in BUDGETS if k <= args.max_iter],
                "early_stop_disabled": True, "original_tol_recorded": 1e-6,
                "zero_step_policy": "Exact absorbing alpha=0 state; carry unchanged values to later budgets, mark explicitly.",
                "test_noise": "CPU seed0, original full-evaluation stream",
                "validation_noise_seed": 12345,
                "energy_precision": "CPU float64 stable analytic primitive; psi_i(0)=0",
                "gradient_check": {"analytic": analytic, "finite_difference": finite},
                "budget_convention": "k>=1 means k upstream loop iterations plus its initial tiny update; 0 means noisy input.",
                "scoring": "CPU float64 per-image MSE/PSNR, no clipping; clean image never used for updates."}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    protocol = json.loads(Path(__file__).with_name("analysis_protocol.json").read_text())
    if args.lmbd is not None or args.mu is not None:
        protocol["parameter_caveat"] = "Parameters explicitly supplied for this run; record validation-only selection before making test comparisons."
    (args.output / "analysis_protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    inputs = inputs[:args.limit] if args.limit else inputs
    statuses = []
    validation_rows = []
    with (args.output / "checkpoints.csv").open("w", newline="") as handle:
        writer = None
        for index, (split, filename, clean, noisy) in enumerate(inputs):
            rows, status = run_image(model, objective, clean, noisy, args.device, lmbd, mu,
                                     args.max_iter, args.output, (split, filename),
                                     verify=(index == 0 or filename == "test023.png"))
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            statuses.append(status)
            if split == "validation":
                validation_rows.extend(rows)
                if len({r["filename"] for r in validation_rows}) == 12:
                    # Freeze the shared stopping budget before processing BSD68.
                    grid = pd.DataFrame(validation_rows)
                    grid = grid[grid.budget.isin(manifest["budgets"]) & (grid.budget > 0)]
                    means = grid.groupby("budget").psnr_db.mean()
                    choice = {"chosen_budget": int(means.idxmax()),
                              "validation_mean_psnr_db": float(means.max()),
                              "chosen_using": "Set12 only, fixed noise seed12345",
                              "test_scores_used_for_selection": False,
                              "all_validation_means": {str(k): float(v) for k, v in means.items()}}
                    (args.output / "validation_stopping_choice.json").write_text(
                        json.dumps(choice, indent=2)+"\n")
            (args.output / "image_status.json").write_text(json.dumps(statuses, indent=2)+"\n")
            r200 = next(row for row in rows if row["budget"] == 200)
            rfinal = next(row for row in rows if row["budget"] == args.max_iter)
            print(f"{index+1}/{len(inputs)} {split}/{filename}: PSNR200={r200['psnr_db']:.5f} final={rfinal['psnr_db']:.5f} delta={rfinal['psnr_db']-r200['psnr_db']:+.5f} zero_at={status['zero_step_at']} time={status['wall_seconds']:.1f}s", flush=True)
    manifest.update(completed=True, image_count=len(inputs), elapsed_seconds=time.perf_counter()-started)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("SWEEP_COMPLETE " + json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
