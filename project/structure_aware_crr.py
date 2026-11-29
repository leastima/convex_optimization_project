"""Shared-filter convex potential banks with observation-only fixed gates."""
import copy
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from compare_newton_cg import FrozenObjective


def guide_gradient(guide):
    guide = guide.detach().cpu().double()
    g = torch.arange(-3, 4, dtype=guide.dtype)
    g = torch.exp(-g.square()/2)
    g /= g.sum()
    smooth = F.conv2d(F.pad(guide, (3, 3, 0, 0), mode="reflect"), g[None, None, None, :])
    smooth = F.conv2d(F.pad(smooth, (0, 0, 3, 3), mode="reflect"), g[None, None, :, None])
    k = guide.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None]/8
    padded = F.pad(smooth, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(padded, k)
    gy = F.conv2d(padded, k.transpose(-1, -2))
    return (gx.square()+gy.square()).sqrt()


def edge_and_gates(guide, gate_scale=None):
    """Old spatial weights plus separately calibrated conditional gates.

    Old weights retain their per-image q90 rule. Conditional gates use one
    training-calibrated absolute scale across patches and whole images.
    """
    magnitude = guide_gradient(guide)
    scales = np.quantile(magnitude.flatten(1).numpy(), .9, axis=1)
    scale = torch.from_numpy(scales).reshape(-1, 1, 1, 1).clamp(min=1e-12)
    edge = (magnitude/scale).clamp(0, 1)
    conditional = edge if gate_scale is None else (magnitude/float(gate_scale)).clamp(0, 1)
    gates = torch.cat([(1-2*conditional).clamp(min=0), 1-(2*conditional-1).abs(), (2*conditional-1).clamp(min=0)], dim=1)
    assert gates.min() >= 0 and (gates.sum(1)-1).abs().max() < 1e-12
    raw = 1-.5*edge
    weights = raw/raw.flatten(1).mean(1).reshape(-1, 1, 1, 1)
    return edge, gates, weights


class PotentialBank(nn.Module):
    def __init__(self, original, banks=1):
        super().__init__()
        self.conv_layer = copy.deepcopy(original.conv_layer)
        self.activations = nn.ModuleList([copy.deepcopy(original.activation) for _ in range(banks)])
        self.lmbd, self.mu = 11.31370849898476, 16.
        self.u = original.u.detach().clone()

    def forward(self, x, gates=None):
        z = self.conv_layer(x)
        if len(self.activations) == 1:
            response = self.activations[0](z)
        else:
            if gates is None or gates.requires_grad:
                raise RuntimeError("Need frozen observation gates")
            response = sum(gates[:, k:k+1]*activation(z) for k, activation in enumerate(self.activations))
        return self.conv_layer.transpose(response)

    def tv2(self):
        return sum(a.TV2() for a in self.activations)/len(self.activations)

    def smoothness(self, iterations=10):
        """Warm-start spectral estimate with worst bank slope per channel.

        The analytical bound uses max bank slopes because fixed gates form a
        convex combination. Power iteration is a numerical estimate, as in
        the original training implementation; a 10% margin is added.
        """
        with torch.no_grad():
            maximum = torch.stack([a.slope_max for a in self.activations]).max(0).values
            u = self.u.to(next(self.parameters()))
            for _ in range(iterations-1):
                u = u/u.norm().clamp(min=1e-12)
                u = self.conv_layer.transpose(maximum[None, :, None, None]*self.conv_layer(u))
            u = u/u.norm().clamp(min=1e-12)
        maximum = torch.stack([a.slope_max for a in self.activations]).max(0).values
        product = self.conv_layer.transpose(maximum[None, :, None, None]*self.conv_layer(u))
        self.u = product.detach()
        return 1.1*product.norm().clamp(min=.1)

    def reconstruct(self, noisy, gates=None, steps=40):
        bound = 1+self.lmbd*self.mu*self.smoothness()
        alpha = 1/bound
        momentum = (1-alpha.sqrt())/(1+alpha.sqrt())
        x, z = noisy.clone(), noisy.clone()
        for _ in range(steps):
            previous = x
            x = z-alpha*(z-noisy+self.lmbd*self(self.mu*z, gates))
            z = x+momentum*(x-previous)
        return x

    def snapshot(self):
        return {"layers": [(c.weight.detach().cpu().clone(), c.padding, c.dilation, c.groups)
                           for c in self.conv_layer.conv_layers],
                "banks": [a.projected_coefficients.detach().cpu().clone() for a in self.activations],
                "grid": self.activations[0].grid.item(), "lambda": self.lmbd, "mu": self.mu}


class FixedBankObjective:
    def __init__(self, snapshot, device, dtype, gates=None, spatial=None, multiplier=1.):
        self.banks = [FrozenObjective({**snapshot, "coefficients": coefficients}, device, dtype)
                      for coefficients in snapshot["banks"]]
        self.base = self.banks[0]
        self.lmbd, self.mu = snapshot["lambda"]*multiplier, snapshot["mu"]
        self.gates = None if gates is None else gates.detach().to(device=device, dtype=dtype)
        self.spatial = None if spatial is None else spatial.detach().to(device=device, dtype=dtype)
        if len(self.banks) > 1 and self.gates is None:
            raise RuntimeError("Missing conditional gates")
        for weights in [self.gates, self.spatial]:
            if weights is not None and (weights.min() < 0 or weights.requires_grad):
                raise RuntimeError("Weights must be fixed and nonnegative")

    def weight(self, index):
        w = 1. if self.gates is None else self.gates[:, index:index+1]
        return w if self.spatial is None else w*self.spatial

    def gradient(self, x, noisy):
        z = self.mu*self.base.forward(x)
        response = sum(self.weight(k)*b.spline(z)[0] for k, b in enumerate(self.banks))
        return x-noisy+self.lmbd*self.base.adjoint(response)

    def value_tensor(self, x, noisy):
        z = self.mu*self.base.forward(x)
        potential = sum((self.weight(k)*b.spline(z, potential=True)[2]).sum() for k, b in enumerate(self.banks))
        return .5*(x-noisy).square().sum()+self.lmbd/self.mu*potential


def scale_projection(snapshot):
    """Diagnostic projection onto one potential shape times bank scalars.

    Keeps the conditional model's trained filters. Fits a nonnegative scalar
    per bank on the spline knots; not claimed to be the best scale-only model.
    """
    coefficients = torch.stack(snapshot["banks"]).double()
    template = coefficients.mean(0)
    scales = (coefficients*template).flatten(1).sum(1)/template.square().sum().clamp(min=1e-20)
    scales = scales.clamp(min=0)
    residual = (coefficients-scales[:, None, None]*template).norm()/coefficients.norm().clamp(min=1e-20)
    projected = {**snapshot, "banks": [template.to(snapshot["banks"][0].dtype)]}
    return projected, scales, {"bank_scalars": scales.tolist(), "knot_fit_relative_residual": residual.item()}


def verify_structure(snapshot):
    generator = torch.Generator().manual_seed(319)
    x = .4+.1*torch.randn((1, 1, 20, 20), generator=generator, dtype=torch.float64)
    y = x+.1*torch.randn(x.shape, generator=generator, dtype=x.dtype)
    random = torch.rand((1, 3, 20, 20), generator=generator, dtype=x.dtype)
    gates = random/random.sum(1, keepdim=True)
    single = {**snapshot, "banks": [snapshot["banks"][0]]}
    identical = {**snapshot, "banks": [snapshot["banks"][0]]*3}
    base = FixedBankObjective(single, "cpu", x.dtype)
    same = FixedBankObjective(identical, "cpu", x.dtype, gates)
    initial_error = ((base.gradient(x, y)-same.gradient(x, y)).norm()/base.gradient(x, y).norm()).item()
    assert initial_error < 1e-12
    # Nonidentical potentials ensure this also tests placement of the gates.
    varied = {**snapshot, "banks": [snapshot["banks"][0]*s for s in [.7, 1., 1.3]]}
    objective = FixedBankObjective(varied, "cpu", x.dtype, gates)
    variable = x.clone().requires_grad_(True)
    automatic, = torch.autograd.grad(objective.value_tensor(variable, y), variable)
    relative = ((automatic-objective.gradient(x, y)).norm()/automatic.norm()).item()
    assert relative < 1e-10, relative
    minimum_slope = min((c[:, 1:]-c[:, :-1]).min().item() for c in snapshot["banks"])
    assert minimum_slope >= -1e-7
    gaps = []
    for fraction in [.2, .5, .8]:
        gaps.append((objective.value_tensor(fraction*x+(1-fraction)*y, y)
                     -fraction*objective.value_tensor(x, y)-(1-fraction)*objective.value_tensor(y, y)).item())
    assert max(gaps) <= 1e-9
    return {"identical_banks_match_original_relative_error": initial_error,
            "nonuniform_gate_potential_gradient_relative_error": relative,
            "minimum_projected_coefficient_difference": minimum_slope, "maximum_sampled_convexity_gap": max(gaps)}
