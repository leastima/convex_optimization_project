"""Small paired stage-one feasibility check, not a performance experiment.

Keep the unconditional convex CRR architecture and global lambda/mu fixed.
Compare ordinary continuation training to adding clean-reference spatial
gradient fidelity. Both arms start at the same official t10 checkpoint and
see exactly the same BSD400 patches/noise. No test images are read.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"official"))
from models.utils import build_model, tStepDenoiser


def spatial_gradient(x):
    k = x.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])/8
    kernels = torch.stack([k, k.T])[:, None]
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernels)


def check_convex_model(model):
    model.eval()
    rng = torch.Generator().manual_seed(731)
    x = (.4+.1*torch.randn((2, 1, 16, 16), generator=rng)).to(model.device)
    z = (.4+.1*torch.randn((2, 1, 16, 16), generator=rng)).to(model.device)
    with torch.no_grad():
        coefficients = model.activation.projected_coefficients
        min_difference = (coefficients[:, 1:]-coefficients[:, :-1]).min().item()
        gap = (model.cost(.3*x+.7*z)-.3*model.cost(x)-.7*model.cost(z)).max().item()
    v = x.clone().requires_grad_(True)
    automatic, = torch.autograd.grad(model.cost(v).sum(), v)
    explicit = model(v)
    relative = ((automatic-explicit).norm()/explicit.norm().clamp(min=1e-12)).item()
    assert min_difference >= -1e-6, min_difference
    assert gap <= 1e-4, gap
    assert relative < 2e-4, relative
    return {"minimum_projected_coefficient_difference": min_difference,
            "sampled_convexity_gap": gap, "potential_gradient_relative_error": relative}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-weight", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=713)
    parser.add_argument("--output", type=Path, default=ROOT/"results/stage1_gradient_training_smoke")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.gradient_weight <= 0:
        parser.error("Need positive steps, batch size and gradient weight")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/"protocol.json").exists():
        raise RuntimeError("Refusing to overwrite an existing probe")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    directory = ROOT/"official/trained_models/Sigma_25_t_10"
    config = json.loads((directory/"config.json").read_text())
    checkpoint_path = directory/"checkpoints/checkpoint_10.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    original, _ = build_model(copy.deepcopy(config))
    original.load_state_dict(checkpoint["state_dict"])
    if "u" in checkpoint:
        original.u = checkpoint["u"].detach().cpu().clone()
    fixed_lambda, fixed_mu = 11.31370849898476, 16.
    with torch.no_grad():
        original.lmbd.fill_(fixed_lambda)
        original.mu.fill_(fixed_mu)
    original.lmbd.requires_grad_(False)
    original.mu.requires_grad_(False)
    models = {name: copy.deepcopy(original).to(args.device) for name in ["ordinary", "gradient_fidelity"]}
    optimizers = {name: torch.optim.Adam([
        {"params": list(model.conv_layer.parameters()), "lr": 1e-4},
        {"params": [model.activation.coefficients_vect], "lr": 5e-6}]) for name, model in models.items()}
    patches = np.load(ROOT/"training_data/bsd400_patches_40_stride10.npy", mmap_mode="r")
    indexes = np.random.default_rng(args.seed).choice(len(patches), args.steps*args.batch_size, replace=False)
    generator = torch.Generator().manual_seed(args.seed+1)
    protocol = {"purpose": "Training feasibility only, not restoration performance or generalization",
                "steps": args.steps, "batch_size": args.batch_size, "seed": args.seed,
                "fixed_lambda": fixed_lambda, "fixed_mu": fixed_mu, "device": args.device,
                "unroll_steps": 10, "gradient_weight": args.gradient_weight,
                "same_initialization_data_and_noise": True, "test_images_read": False,
                "dataset": "BSD400 training patches only", "architecture": "Original unconditional CRR; no guide-dependent weight at inference",
                "loss": "mean L1(output,clean) + beta*mean L1(Sobel(output),Sobel(clean)) + (0.002*25/1600)*TV2",
                "tv2_note": "Divide original per-image-sum objective by 1600 to use pixel means; relative TV2 strength is unchanged",
                "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                "patch_indices_sha256": hashlib.sha256(indexes.tobytes()).hexdigest(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    initial = {name: {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
               for name, model in models.items()}
    rows = []
    began = time.perf_counter()
    for step in range(args.steps):
        ii = indexes[step*args.batch_size:(step+1)*args.batch_size]
        clean = torch.from_numpy(np.array(patches[ii], copy=True)).to(args.device)
        noise = 25/255*torch.randn(clean.shape, generator=generator).to(args.device)
        noisy = clean+noise
        for name, model in models.items():
            model.train()
            optimizer = optimizers[name]
            optimizer.zero_grad()
            output = tStepDenoiser(model, noisy, t_steps=10)
            fidelity = F.l1_loss(output, clean)
            # Only this training term uses clean spatial derivatives.
            grad_fidelity = F.l1_loss(spatial_gradient(output)[..., 3:-3, 3:-3],
                                      spatial_gradient(clean)[..., 3:-3, 3:-3])
            if step == 0:
                grad, = torch.autograd.grad(grad_fidelity, model.activation.coefficients_vect, retain_graph=True)
                if grad.norm() == 0 or not torch.isfinite(grad).all():
                    raise RuntimeError("Gradient fidelity does not backpropagate to learned potentials")
            tv2 = model.TV2()
            beta = args.gradient_weight if name == "gradient_fidelity" else 0.
            loss = fidelity+beta*grad_fidelity+(0.002*25/1600)*tv2
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            gradient_norm = sum(p.grad.square().sum() for p in model.parameters() if p.grad is not None).sqrt().item()
            optimizer.step()
            assert model.lmbd.item() == original.lmbd.item() and model.mu.item() == original.mu.item()
            assert model.lmbd.grad is None and model.mu.grad is None
            rows.append({"step": step, "arm": name, "l1": fidelity.item(), "gradient_fidelity": grad_fidelity.item(),
                         "tv2": tv2.item(), "loss": loss.item(), "parameter_gradient_norm": gradient_norm})
    checks = {}
    for name, model in models.items():
        change = sum((p.detach().cpu()-initial[name][k]).square().sum() for k, p in model.named_parameters() if p.requires_grad).sqrt().item()
        assert change > 0
        checks[name] = {**check_convex_model(model), "trainable_parameter_change_norm": change,
                        "lambda": model.lmbd.item(), "mu": model.mu.item()}
        torch.save({"state_dict": model.cpu().state_dict(), "u": model.u.detach().cpu(),
                    "config": config, "fixed_lambda": fixed_lambda, "fixed_mu": fixed_mu}, args.output/f"{name}.pth")
    difference = sum((dict(models["ordinary"].named_parameters())[k].detach()-p.detach()).square().sum()
                     for k, p in models["gradient_fidelity"].named_parameters() if p.requires_grad).sqrt().item()
    assert difference > 1e-10
    summary = {**protocol, "completed": True, "elapsed_seconds": time.perf_counter()-began,
               "checks": checks, "between_arm_parameter_difference_norm": difference,
               "training_trace": rows, "performance_claim": "None; no validation/test PSNR was evaluated"}
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({"completed": True, "elapsed_seconds": summary["elapsed_seconds"],
                      "checks": checks, "between_arm_parameter_difference_norm": difference}), flush=True)


if __name__ == "__main__":
    main()
