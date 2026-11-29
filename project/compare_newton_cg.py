"""Compare AdaGD and matrix-free Newton-CG on the same frozen CRR objective.

The CRR is C1 and piecewise quadratic, not globally C2. At spline knots we
select the right interval slope (a generalized Hessian); no claim of the
classical smooth-Newton quadratic-convergence theorem is made. Ground truth
is used only for reporting PSNR, never for steps, line search, or stopping.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

from iteration_sweep import ROOT, StableObjective, load_inputs


class FrozenObjective:
    def __init__(self, snapshot, device, dtype):
        self.device = device
        self.layers = [(w.to(device=device, dtype=dtype), p, d, g)
                       for w, p, d, g in snapshot["layers"]]
        self.coeff = snapshot["coefficients"].to(device=device, dtype=dtype)
        self.delta = float(snapshot["grid"])
        self.lmbd, self.mu = float(snapshot["lambda"]), float(snapshot["mu"])
        self.n = self.coeff.shape[1]
        self.center = self.n // 2
        self.offsets = torch.arange(self.coeff.shape[0], device=device).view(1, -1, 1, 1)*self.n
        self.areas = torch.zeros_like(self.coeff)
        self.areas[:, 1:] = torch.cumsum(.5*(self.coeff[:, :-1]+self.coeff[:, 1:])*self.delta, dim=1)
        self.areas -= self.areas[:, self.center:self.center+1].clone()
        slopes = (self.coeff[:, 1:]-self.coeff[:, :-1])/self.delta
        padded_slopes = functional.pad(slopes, (1, 1))
        self.slope_changes = padded_slopes[:, 1:]-padded_slopes[:, :-1]
        self.counts = {"gradient_calls": 0, "hvp_calls": 0, "value_calls": 0,
                       "stable_change_calls": 0, "knot_crossing_passes": 0,
                       "forward_convolution_calls": 0, "adjoint_convolution_calls": 0}

    def forward(self, x):
        self.counts["forward_convolution_calls"] += 1
        for weight, padding, dilation, groups in self.layers:
            x = functional.conv2d(x, weight, padding=padding, dilation=dilation, groups=groups)
        return x

    def adjoint(self, x):
        self.counts["adjoint_convolution_calls"] += 1
        for weight, padding, dilation, groups in reversed(self.layers):
            x = functional.conv_transpose2d(x, weight, padding=padding, dilation=dilation, groups=groups)
        return x

    def spline(self, z, potential=False, curvature=False):
        lo, hi = -self.center*self.delta, (self.n-1-self.center)*self.delta
        clipped = z.clamp(lo, hi)
        interval = (torch.floor(clipped/self.delta).long()+self.center).clamp(0, self.n-2)
        indexes = interval+self.offsets
        coefficients = self.coeff.reshape(-1)
        left = coefficients[indexes]
        slope = (coefficients[indexes+1]-left)/self.delta
        local = clipped-(interval-self.center).to(z.dtype)*self.delta
        activation = left+slope*local
        values = None
        if potential:
            values = self.areas.reshape(-1)[indexes]+left*local+.5*slope*local.square()
            values = values+activation*(z-clipped)
        if curvature:
            slope = torch.where((z >= lo) & (z < hi), slope, 0.)
        return activation, slope if curvature else None, values

    def gradient(self, x, y, state=False):
        self.counts["gradient_calls"] += 1
        z = self.mu*self.forward(x)
        activation, slope, potential = self.spline(z, potential=state, curvature=state)
        gradient = x-y+self.lmbd*self.adjoint(activation)
        if state:
            self.counts["value_calls"] += 1
            value = (.5*(x-y).square().sum()+self.lmbd/self.mu*potential.sum()).item()
            return gradient, value, z, slope
        return gradient

    def value(self, x, y, features=None):
        self.counts["value_calls"] += 1
        if features is None:
            features = self.mu*self.forward(x)
        _, _, potential = self.spline(features, potential=True)
        return (.5*(x-y).square().sum()+self.lmbd/self.mu*potential.sum()).item()

    def hvp(self, direction, slopes):
        self.counts["hvp_calls"] += 1
        return direction+self.lmbd*self.mu*self.adjoint(slopes*self.forward(direction))

    def change(self, features, slopes, feature_increment, gradient_dot_step, step_squared_norm):
        """Evaluate F(x+d)-F(x) without subtracting two large potential values.

        Use g.d + ||d||^2/2 + (lambda/mu) B_psi(z+mu*Wd,z).
        Within a spline interval B_psi = slope*d_z^2/2. Each crossed knot
        contributes sign(d_z)*slope_jump*(z+d_z-knot)^2/2. This includes
        arbitrarily many crossings and the constant activation tails.
        """
        self.counts["stable_change_calls"] += 1
        endpoint = features+feature_increment
        sign = torch.sign(feature_increment).long()
        next_knot = torch.floor(features/self.delta).long()+self.center
        next_knot = torch.where(sign > 0, (next_knot+1).clamp(min=0), next_knot.clamp(max=self.n-1))
        bregman = .5*slopes*feature_increment.square()
        for _ in range(self.n):
            location = (next_knot-self.center).to(features.dtype)*self.delta
            crossed = ((next_knot >= 0) & (next_knot < self.n) & (sign != 0) &
                       torch.where(sign > 0, endpoint > location, endpoint < location))
            if not crossed.any().item():
                break
            self.counts["knot_crossing_passes"] += 1
            indexes = next_knot.clamp(0, self.n-1)+self.offsets
            jump = self.slope_changes.reshape(-1)[indexes]
            correction = .5*sign*jump*(endpoint-location).square()
            bregman += torch.where(crossed, correction, 0.)
            next_knot = next_knot+sign
        return gradient_dot_step+.5*step_squared_norm+self.lmbd/self.mu*bregman.sum().item()


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def conjugate_gradient(objective, gradient, slopes, relative_tolerance, max_iter):
    solution = torch.zeros_like(gradient)
    residual = -gradient.clone()
    direction = residual.clone()
    norm_squared = (residual*residual).sum().item()
    initial_norm_squared = norm_squared
    for iteration in range(max_iter):
        product = objective.hvp(direction, slopes)
        denominator = (direction*product).sum().item()
        if denominator <= 0 or not math.isfinite(denominator):
            raise RuntimeError("Nonpositive CG curvature in an expected SPD system")
        alpha = norm_squared/denominator
        solution.add_(direction, alpha=alpha)
        residual.add_(product, alpha=-alpha)
        next_squared = residual.square().sum().item()
        if next_squared <= relative_tolerance**2*initial_norm_squared:
            return solution, iteration+1, math.sqrt(next_squared/initial_norm_squared)
        direction = residual+(next_squared/norm_squared)*direction
        norm_squared = next_squared
    return solution, max_iter, math.sqrt(next_squared/initial_norm_squared)


def verify_derivatives(objective, x, y):
    # Independent autograd of the integrated potential, symmetry, and a
    # directional gradient check. All occur outside benchmark timing.
    variable = x.detach().clone().requires_grad_(True)
    _, _, potential = objective.spline(objective.mu*objective.forward(variable), potential=True)
    value = .5*(variable-y).square().sum()+objective.lmbd/objective.mu*potential.sum()
    automatic, = torch.autograd.grad(value, variable)
    manual, _, _, slopes = objective.gradient(x, y, state=True)
    gradient_error = ((automatic-manual).norm()/manual.norm()).item()
    generator = torch.Generator(device="cpu").manual_seed(20261128)
    first = torch.randn(x.shape, generator=generator, dtype=torch.float64).to(x)
    second = torch.randn(x.shape, generator=generator, dtype=torch.float64).to(x)
    first /= first.norm()
    second /= second.norm()
    h_first, h_second = objective.hvp(first, slopes), objective.hvp(second, slopes)
    symmetry_error = abs((first*h_second).sum().item()-(second*h_first).sum().item())
    # Autograd Jacobian-vector multiplication avoids finite-difference knot crossings.
    variable = x.detach().clone().requires_grad_(True)
    gradient = objective.gradient(variable, y)
    automatic_hvp, = torch.autograd.grad((gradient*first).sum(), variable)
    hvp_error = ((automatic_hvp-h_first).norm()/h_first.norm()).item()
    if gradient_error > 1e-6 or hvp_error > 1e-6 or symmetry_error > 1e-5:
        raise RuntimeError(f"Derivative verification failed: {gradient_error}, {hvp_error}, {symmetry_error}")
    return {"gradient_relative_error": gradient_error, "hvp_relative_error": hvp_error,
            "hessian_symmetry_absolute_error": symmetry_error,
            "positive_curvature": (first*h_first).sum().item()}


def solve(objective, clean, noisy, method, args, image):
    objective.counts = dict.fromkeys(objective.counts, 0)
    x = noisy.clone()
    rows, reached = [], set()
    synchronize(objective.device)
    started = time.perf_counter()
    previous_x, previous_gradient = None, None
    alpha, theta = 1e-5, float("inf")
    total_cg = 0
    reason = "iteration_limit"
    max_iterations = args.adagd_max_iter if method == "adagd" else args.newton_max_iter
    if method == "hybrid":
        max_iterations += args.warmup_steps
    for iteration in range(max_iterations+1):
        use_newton = method == "newton_cg" or (method == "hybrid" and iteration >= args.warmup_steps)
        if use_newton:
            gradient, value, features, slopes = objective.gradient(x, noisy, state=True)
        else:
            gradient = objective.gradient(x, noisy)
        gradient_rms = gradient.norm().item()/math.sqrt(x.numel())
        synchronize(objective.device)
        elapsed = time.perf_counter()-started
        hits = [threshold for threshold in args.thresholds
                if gradient_rms <= threshold and threshold not in reached]
        final = gradient_rms <= min(args.thresholds) or iteration == max_iterations
        if hits or final:
            psnr = -10*math.log10((x-clean).square().mean().item())
            for threshold in hits or [None]:
                rows.append({"image": image, "method": method, "threshold": threshold,
                             "iterations": iteration, "seconds": elapsed,
                             "gradient_rms": gradient_rms, "psnr_db": psnr,
                             "cg_iterations": total_cg, **objective.counts})
            reached.update(hits)
        if final:
            reason = "accuracy_reached" if gradient_rms <= min(args.thresholds) else "iteration_limit"
            break
        if not use_newton:
            if previous_x is not None:
                local = ((x-previous_x).norm()/(1e-10+(gradient-previous_gradient).norm())).item()/2
                new_alpha = min(local, math.sqrt(1+theta)*alpha)
                theta = new_alpha/(alpha+1e-10)
                alpha = new_alpha
            previous_x, previous_gradient = x, gradient
            x = x-alpha*gradient
            if alpha == 0:
                reason = "zero_step"
                break
        else:
            direction, cg_iterations, cg_relative_residual = conjugate_gradient(
                objective, gradient, slopes, args.cg_rtol, args.cg_max_iter)
            total_cg += cg_iterations
            directional_derivative = (gradient*direction).sum().item()
            if directional_derivative >= 0:
                raise RuntimeError("Newton-CG failed to produce a descent direction")
            direction_features = objective.mu*objective.forward(direction)
            direction_squared_norm = direction.square().sum().item()
            alpha = 1.
            for line_trial in range(40):
                candidate = x+alpha*direction
                use_stable = (args.line_search == "stable_change" or
                              (args.line_search == "auto" and abs(alpha*directional_derivative) <=
                               64*torch.finfo(x.dtype).eps*max(abs(value), 1.)))
                if use_stable:
                    change = objective.change(features, slopes, alpha*direction_features,
                                              alpha*directional_derivative, alpha**2*direction_squared_norm)
                    accepted = change <= 1e-4*alpha*directional_derivative
                else:
                    trial_value = objective.value(candidate, noisy, features+alpha*direction_features)
                    accepted = trial_value <= value+1e-4*alpha*directional_derivative
                if accepted:
                    break
                alpha *= .5
            else:
                reason = "line_search_failed"
                break
            x = candidate
        if iteration % 25 == 0 or use_newton:
            print(json.dumps({"image": image, "method": method, "iteration": iteration+1,
                              "gradient_rms_before_step": gradient_rms, "seconds": elapsed,
                              "cg_total": total_cg, "step": alpha}), flush=True)
    synchronize(objective.device)
    total_seconds = time.perf_counter()-started
    final_gradient = objective.gradient(x, noisy)
    result = {"image": image, "method": method, "shape": list(x.shape),
              "reason": reason, "iterations": iteration, "seconds": total_seconds,
              "newton_iterations": iteration if method == "newton_cg" else max(0, iteration-args.warmup_steps) if method == "hybrid" else 0,
              "gradient_rms": final_gradient.norm().item()/math.sqrt(x.numel()),
              "objective": objective.value(x, noisy),
              "psnr_db": -10*math.log10((x-clean).square().mean().item()),
              "cg_iterations": total_cg,
              "counts_including_final_diagnostics": dict(objective.counts)}
    print(json.dumps({"completed_solver": result}), flush=True)
    return x, rows, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", default=["test001.png", "test002.png", "test003.png"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[1e-2, 1e-3, 1e-4])
    parser.add_argument("--newton-max-iter", type=int, default=50)
    parser.add_argument("--adagd-max-iter", type=int, default=2000)
    parser.add_argument("--cg-max-iter", type=int, default=100)
    parser.add_argument("--cg-rtol", type=float, default=.1)
    parser.add_argument("--methods", nargs="+", choices=["adagd", "newton_cg", "hybrid"], default=["adagd", "newton_cg", "hybrid"])
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--line-search", choices=["auto", "values", "stable_change"], default="auto",
                        help="Auto uses an exact Bregman change formula when value subtraction loses precision")
    parser.add_argument("--crop", type=int, default=None, help="Optional centered diagnostic crop; default full images")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT/"results/newton_cg_comparison")
    args = parser.parse_args()
    if min(args.thresholds) <= 0 or not 0 < args.cg_rtol < 1 or args.repeats < 1 or args.warmup_steps < 0:
        parser.error("Positive thresholds/repeats and 0 < cg-rtol < 1 required")
    if args.device == "mps" and args.dtype == "float64":
        parser.error("MPS does not support float64; use CPU for high-accuracy comparisons")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/"protocol.json").exists():
        raise RuntimeError("Refusing to overwrite an existing comparison")
    torch.set_num_threads(args.threads)
    model, inputs = load_inputs("cpu")
    if args.snapshot:
        snapshot = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    else:
        stable = StableObjective(model, 11.31370849898476, 16.)
        snapshot = {"layers": stable.layers, "coefficients": stable.coeff, "grid": stable.delta,
                    "lambda": stable.lmbd, "mu": stable.mu}
    objective = FrozenObjective(snapshot, args.device, getattr(torch, args.dtype))
    reference_objective = FrozenObjective(snapshot, "cpu", torch.float64)
    lookup = {name: (clean, noisy) for split, name, clean, noisy in inputs if split == "test"}
    protocol = {"images": args.images, "device": args.device, "dtype": args.dtype,
                "threads": args.threads, "crop": args.crop, "thresholds": args.thresholds,
                "initialization": "Identical noisy image for both solvers",
                "lambda": objective.lmbd, "mu": objective.mu,
                "newton": "Matrix-free inexact Newton-CG; right interval generalized curvature at knots; Armijo c=1e-4, factor .5, initial step 1",
                "cg_rtol": args.cg_rtol, "cg_max_iter": args.cg_max_iter,
                "methods": args.methods, "hybrid_adagd_steps": args.warmup_steps,
                "line_search_evaluation": args.line_search,
                "newton_max_iter": args.newton_max_iter, "adagd_max_iter": args.adagd_max_iter,
                "adagd": "Upstream update formula, relative-update stopping replaced by shared gradient-RMS accuracy criterion",
                "snapshot": str(args.snapshot) if args.snapshot else "Fresh CPU effective operator",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "timing": "Same backend/dtype/thread count; model setup, derivative checks, warmup and final diagnostics excluded. Shared threshold monitoring included. Newton line search and all inner CG work included.",
                "scope": "Small diagnostic image set; no training, lambda/mu search, or population speedup claim",
                "repeats": args.repeats, "torch": torch.__version__, "derivative_checks": {}}
    (args.output/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    all_rows, summaries = [], []
    for name in args.images:
        clean, noisy = [x.to(device=args.device, dtype=getattr(torch, args.dtype)) for x in lookup[name]]
        if args.crop:
            h, w = clean.shape[-2:]
            if args.crop > min(h, w):
                raise ValueError("Crop exceeds image dimensions")
            top, left = (h-args.crop)//2, (w-args.crop)//2
            clean = clean[..., top:top+args.crop, left:left+args.crop].contiguous()
            noisy = noisy[..., top:top+args.crop, left:left+args.crop].contiguous()
        protocol["derivative_checks"][name] = verify_derivatives(objective, noisy, noisy)
        for repeat in range(args.repeats):
            # Rotate order across images/repeats to reduce simple order effects.
            shift = (args.images.index(name)+repeat) % len(args.methods)
            methods = args.methods[shift:]+args.methods[:shift]
            for method in methods:
                with torch.no_grad():
                    for _ in range(3):
                        objective.gradient(noisy, noisy, state=method != "adagd")
                    solution, rows, summary = solve(objective, clean, noisy, method, args, name)
                    reference_x, reference_y = solution.cpu().double(), noisy.cpu().double()
                    reference_gradient = reference_objective.gradient(reference_x, reference_y)
                    summary["float64_reference_gradient_rms"] = reference_gradient.norm().item()/math.sqrt(solution.numel())
                    summary["float64_reference_objective"] = reference_objective.value(reference_x, reference_y)
                    summary["float64_reference_psnr_db"] = -10*math.log10((reference_x-clean.cpu().double()).square().mean().item())
                    summary["reference_accuracy_reached"] = summary["float64_reference_gradient_rms"] <= min(args.thresholds)
                all_rows.extend([dict(row, repeat=repeat) for row in rows])
                summaries.append(dict(summary, repeat=repeat))
                pd.DataFrame(all_rows).to_csv(args.output/"thresholds.csv", index=False)
                (args.output/"partial_summary.json").write_text(json.dumps(summaries, indent=2)+"\n")
    protocol["completed"] = True
    protocol["results"] = summaries
    (args.output/"summary.json").write_text(json.dumps(protocol, indent=2)+"\n")
    print("COMPARISON_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
