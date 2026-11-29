"""Fast fixed-objective solves with a common CPU-double accuracy certificate.

The accelerated iteration uses a conservative power-based smoothness
estimate; the estimate itself is not a certified spectral upper bound.
Returned points must satisfy the independently computed double gradient
criterion. No image truth enters steps, restarts or stopping.
"""
import hashlib
import math
import time
import torch

from compare_newton_cg import synchronize
from experiment_spatial_weights import solve
from structure_aware_crr import FixedBankObjective

BOUND_CACHE = {}


def prior_bound(snapshot, objective):
    digest = hashlib.sha256()
    for w, padding, dilation, groups in snapshot["layers"]:
        digest.update(w.cpu().numpy().tobytes())
        digest.update(str((padding, dilation, groups)).encode())
    for c in snapshot["banks"]:
        digest.update(c.cpu().numpy().tobytes())
    digest.update(str(snapshot["grid"]).encode())
    key = digest.hexdigest(), str(objective.base.device)
    if key not in BOUND_CACHE:
        coefficients = torch.stack([b.coeff for b in objective.banks])
        slopes = ((coefficients[..., 1:]-coefficients[..., :-1])/objective.base.delta).amax(dim=(0, 2))
        u = torch.randn((1, 1, 64, 64), generator=torch.Generator().manual_seed(411)).to(coefficients)
        with torch.no_grad():
            for _ in range(80):
                u = u/u.norm().clamp(min=1e-12)
                u = objective.base.adjoint(slopes[None, :, None, None]*objective.base.forward(u))
            bound = 1.5*u.norm().item()
        BOUND_CACHE[key] = bound
    return BOUND_CACHE[key]


def solve_fast_verified(snapshot, noisy, start, args, gates=None, spatial=None, multiplier=1., capture=False):
    device = args.device
    objective = FixedBankObjective(snapshot, device, torch.float32, gates, spatial, multiplier)
    y = noisy.float().to(device)
    x = start.float().to(device).clone()
    guide = None
    synchronize(device)
    began = time.perf_counter()
    with torch.no_grad():
        if capture:
            x, guide, _ = solve(objective, y, x, 0., 200, True)
        maximum_weight = 1. if spatial is None else spatial.max().item()
        bound = 1+objective.lmbd*objective.mu*prior_bound(snapshot, objective)*maximum_weight
        z = x.clone()
        initial = objective.gradient(x, y).norm().item()/math.sqrt(x.numel())
        best, best_residual = x.clone(), initial
        reason, restarts = "iteration_limit", 0
        for iteration in range(500):
            alpha = 1/bound
            momentum = (1-math.sqrt(alpha))/(1+math.sqrt(alpha))
            previous = x
            x = z-alpha*objective.gradient(z, y)
            if iteration % 5 == 0:
                residual = objective.gradient(x, y).norm().item()/math.sqrt(x.numel())
                if math.isfinite(residual) and residual < best_residual:
                    best, best_residual = x.clone(), residual
                if residual <= 9e-6:
                    reason = "accuracy_reached"
                    break
                if not math.isfinite(residual) or residual > max(initial*10, best_residual*100):
                    bound *= 2
                    x, z = best.clone(), best.clone()
                    restarts += 1
                    if restarts > 5:
                        break
                    continue
            z = x if iteration % 50 == 49 else x+momentum*(x-previous)
        else:
            x = best
        if reason != "accuracy_reached":
            x = best
        synchronize(device)
    timing = {"iterations": iteration+1, "solver_gradient_rms": best_residual,
              "solver_reason": reason, "solver": "strong_accelerated_gradient",
              "estimated_smoothness": bound, "bound_doublings": restarts,
              "solve_seconds": time.perf_counter()-began}
    x, yd = x.cpu().double(), noisy.double().cpu()
    reference = FixedBankObjective(snapshot, "cpu", torch.float64, gates, spatial, multiplier)
    with torch.no_grad():
        rms = reference.gradient(x, yd).norm().item()/math.sqrt(x.numel())
    refined = False
    if rms > 1e-5:
        v = x.clone().requires_grad_(True)
        optimizer = torch.optim.LBFGS([v], max_iter=200, max_eval=300, tolerance_grad=1e-10,
                                      tolerance_change=1e-14, history_size=20, line_search_fn="strong_wolfe")
        def closure():
            optimizer.zero_grad()
            value = reference.value_tensor(v, yd)
            value.backward()
            return value
        optimizer.step(closure)
        x = v.detach()
        with torch.no_grad():
            rms = reference.gradient(x, yd).norm().item()/math.sqrt(x.numel())
        refined = True
    if not math.isfinite(rms) or rms > 1e-5:
        raise RuntimeError(f"Double gradient accuracy failed: {rms}")
    return x, guide.cpu().double() if guide is not None else None, {
        **timing, "float64_gradient_rms": rms, "cpu_refined": refined}
