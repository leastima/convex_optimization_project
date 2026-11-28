"""Fixed-probe first-stage objective/PSNR and spline-reduction diagnostics.

This is not retraining, a full-risk estimate, or an optimizer comparison.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "official"))
from models import utils
from models.linear_spline import LinearSpline_Func


def dot(a, b):
    return sum((x.double()*y.double()).sum().item() for x, y in zip(a, b) if x is not None and y is not None)


def reduction_check(model, noisy, device, repeats):
    # Freeze inputs and projected coefficients: only reduction arithmetic varies.
    with torch.no_grad():
        x = model.conv_layer(model.mu_transformed*noisy).detach().to(device)
    module = copy.deepcopy(model.activation).to(device)
    size, even = model.activation.size, model.activation.even
    grid = model.activation.grid.to(device)
    zero = model.activation.zero_knot_indexes.to(device)
    generator = torch.Generator(device="cpu").manual_seed(7788)
    upstream = torch.randn(x.shape, generator=generator).to(device)
    rows = []
    for variant in ["original_extrapolation", "bounded_tail_input"]:
        values = x if variant == "original_extrapolation" else x.clamp(-grid.item()*(size//2), grid.item()*(size//2))
        gradients = []
        for _ in range(repeats):
            result = module(values)
            g, = torch.autograd.grad(result, module.coefficients_vect, grad_outputs=upstream)
            gradients.append(g.detach().cpu().double())
        table = torch.stack(gradients)
        rows.append({"variant": variant, "device": device, "repeats": repeats,
                     "max_abs_gradient_range": (table.max(0).values-table.min(0).values).max().item(),
                     "mean_gradient_l2_norm": table.mean(0).norm().item(),
                     "max_repetition_l2_difference": (table-table[0]).norm(dim=1).max().item(),
                     "gradient_mean": table.mean(0).tolist()})
    # For the constrained parameterization the endpoint coefficients are tied.
    # Compare complete raw-parameter gradients on CPU float64, including projection.
    xd = x.cpu().double()
    up = upstream.cpu().double()
    raw = model.activation.coefficients_vect.detach().cpu().double().requires_grad_(True)
    def projected(c):
        # Same constraint map, preserving dtype. Upstream creates its temporary
        # zeros with default float32, so activation.double() is not sufficient.
        cs = c.view(-1, size)
        slopes = (cs[:, 1:]-cs[:, :-1]).clamp(min=0)
        slopes = torch.cat((torch.zeros_like(slopes[:, :1]), slopes[:, 1:-1], torch.zeros_like(slopes[:, -1:])), dim=1)
        cs = torch.cat((torch.zeros_like(cs[:, :1]), torch.cumsum(slopes, dim=1)), dim=1)
        return (cs-cs[:, size//2:size//2+1]).reshape(-1)
    def activation(v):
        return LinearSpline_Func.apply(v, projected(raw), grid.cpu().double(), zero.cpu(), size, even)
    original = activation(xd)
    ga, = torch.autograd.grad(original, raw, grad_outputs=up)
    bounded = activation(xd.clamp(-grid.item()*(size//2), grid.item()*(size//2)))
    gb, = torch.autograd.grad(bounded, raw, grad_outputs=up)
    return {"rows": rows, "scope": "Repeated raw spline-parameter gradients, including the constraint map, with exactly fixed activation inputs and upstream gradient; not full training.",
            "cpu_double_forward_max_difference": (original-bounded).abs().max().item(),
            "cpu_double_raw_parameter_gradient_relative_difference": (ga-gb).norm().item()/max(ga.norm().item(), 1e-30)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/training_objective_audit")
    parser.add_argument("--reduction-device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--skip-reduction", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.batches <= 0 or args.batch_size*args.batches > 512 or args.repeats <= 0:
        parser.error("Use positive batch counts/repetitions and at most 512 probe patches")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        raise RuntimeError("Refusing to overwrite a completed audit")
    torch.set_num_threads(4)
    source = np.load(ROOT / "training_data/bsd400_patches_40_stride10.npy", mmap_mode="r")
    indexes = np.random.default_rng(123456).choice(len(source), 512, replace=False)
    clean_all = torch.from_numpy(source[indexes].copy())
    generator = torch.Generator(device="cpu").manual_seed(6789)
    noisy_all = clean_all+25/255*torch.randn(clean_all.shape, generator=generator)
    names = ["LipschitzPI2_Sigma_25_t_1_seed43", "LipschitzPI20_Sigma_25_t_1_seed43", "LipschitzPI2Repeat_Sigma_25_t_1_seed43"]
    rows, finite_rows, gradient_sums = [], [], {}
    for name, batch_index in [(name, b) for name in names for b in range(args.batches)]:
        begin = args.batch_size*batch_index
        clean, noisy = clean_all[begin:begin+args.batch_size], noisy_all[begin:begin+args.batch_size]
        directory = ROOT / "scratch_models" / name
        config = json.loads((directory / "config.json").read_text())
        manifest = json.loads((directory / "run_manifest.json").read_text())
        checkpoint = torch.load(directory / "checkpoints/checkpoint_10.pth", map_location="cpu")
        torch.manual_seed(0)
        model, _ = utils.build_model(config)
        model.load_state_dict(checkpoint["state_dict"])
        model.u = checkpoint["u"].clone()
        initial_u = model.u.clone()
        count = manifest["training_lipschitz_power_iterations"]
        bound = model.precise_lipschitz_bound
        def training_bound(n_iter=50, differentiable=False):
            return bound(n_iter=count if differentiable else n_iter, differentiable=differentiable)
        model.precise_lipschitz_bound = training_bound
        model.train()
        prediction = utils.tStepDenoiser(model, noisy, t_steps=1)
        data_loss = (prediction-clean).abs().sum()/len(clean)
        objective = data_loss+.002*25*model.TV2()
        squared_error = (prediction-clean).square().sum()/len(clean)
        parameters = [p for p in model.parameters() if p.requires_grad]
        g1 = torch.autograd.grad(objective, parameters, retain_graph=True, allow_unused=True)
        gdata = torch.autograd.grad(data_loss, parameters, retain_graph=True, allow_unused=True)
        g2 = torch.autograd.grad(squared_error, parameters, allow_unused=True)
        if name not in gradient_sums:
            gradient_sums[name] = {key: [None if g is None else torch.zeros_like(g, dtype=torch.float64) for g in gs]
                                   for key, gs in [("training", g1), ("L1_data", gdata), ("squared_error", g2)]}
        for key, gs in [("training", g1), ("L1_data", gdata), ("squared_error", g2)]:
            for total, gradient in zip(gradient_sums[name][key], gs):
                if total is not None:
                    total.add_(gradient.double())
        before = [p.detach().clone() for p in parameters]
        groups = [list(model.conv_layer.parameters()), [model.activation.coefficients_vect], [model.lmbd], [model.mu]]
        optimizers = [torch.optim.Adam(group) for group in groups]
        for i, optimizer in enumerate(optimizers):
            optimizer.load_state_dict(checkpoint[f"optimizer_{i+1}_state_dict"])
        for p, gradient in zip(parameters, g1):
            p.grad = None if gradient is None else gradient.clone()
        for optimizer in optimizers:
            optimizer.step()
        delta = [p.detach()-old for p, old in zip(parameters, before)]
        model.u = initial_u
        after_prediction = utils.tStepDenoiser(model, noisy, t_steps=1)
        after_loss = (after_prediction-clean).abs().sum()/len(clean)+.002*25*model.TV2()
        after_mse = (after_prediction-clean).square().sum()/len(clean)
        row = {"run_name": name, "probe_batch_index": batch_index, "training_power_iterations": count,
               "cosine_training_objective_gradient_and_squared_error_gradient": dot(g1,g2)/np.sqrt(dot(g1,g1)*dot(g2,g2)),
               "cosine_L1_data_gradient_and_squared_error_gradient": dot(gdata,g2)/np.sqrt(dot(gdata,gdata)*dot(g2,g2)),
               "predicted_squared_error_change_along_saved_adam_step": dot(g2,delta),
               "probe_training_loss_before": objective.item(), "probe_training_loss_after": after_loss.item(),
               "probe_mse_per_pixel_before": squared_error.item()/1600,
               "probe_mse_per_pixel_after": after_mse.item()/1600}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if name == names[1] and batch_index == 0:
            # Check finite changes, not just a gradient inner product. The same
            # initial power vector is used before/after each parameter change.
            for label, gradients in [("negative_training_gradient", g1), ("negative_squared_error_gradient", g2)]:
                scale = np.sqrt(dot(gradients, gradients))
                for epsilon in [1e-6, 1e-5, 1e-4]:
                    with torch.no_grad():
                        for p, old, gradient in zip(parameters, before, gradients):
                            p.copy_(old if gradient is None else old-epsilon/scale*gradient)
                        model.u = initial_u.clone()
                        output = utils.tStepDenoiser(model, noisy, t_steps=1)
                        loss = (output-clean).abs().sum()/len(clean)+.002*25*model.TV2()
                        mse = (output-clean).square().mean()
                    finite_rows.append({"direction": label, "parameter_step_norm": epsilon,
                                        "training_loss_change": loss.item()-objective.item(),
                                        "mse_per_pixel_change": mse.item()-squared_error.item()/1600})
            pd.DataFrame(finite_rows).to_csv(args.output / "finite_parameter_direction_checks.csv", index=False)
        if not args.skip_reduction and name == names[0] and batch_index == 0:
            # Restore the fixed checkpoint for the independent operation diagnostic.
            model.load_state_dict(checkpoint["state_dict"])
            result = reduction_check(model, noisy[:8], args.reduction_device, args.repeats)
            (args.output / "spline_reduction_diagnostic.json").write_text(json.dumps(result, indent=2)+"\n")
            print(json.dumps({k:v for k,v in result.items() if k!="rows"}), flush=True)
            for r in result["rows"]:
                print(json.dumps({k:v for k,v in r.items() if k!="gradient_mean"}), flush=True)
    pd.DataFrame(rows).to_csv(args.output / "fixed_probe_gradient_checks.csv", index=False)
    aggregate = []
    for name, gs in gradient_sums.items():
        aggregate.append({"run_name": name, "probe_patches": args.batch_size*args.batches,
                          "cosine_mean_training_gradient_and_mean_squared_error_gradient": dot(gs["training"], gs["squared_error"])/np.sqrt(dot(gs["training"], gs["training"])*dot(gs["squared_error"], gs["squared_error"])),
                          "cosine_mean_L1_data_gradient_and_mean_squared_error_gradient": dot(gs["L1_data"], gs["squared_error"])/np.sqrt(dot(gs["L1_data"], gs["L1_data"])*dot(gs["squared_error"], gs["squared_error"]))})
    pd.DataFrame(aggregate).to_csv(args.output / "mean_gradient_alignment.csv", index=False)
    print(json.dumps({"aggregate_gradient_alignment": aggregate}), flush=True)
    info = {"completed": True, "batch_size": args.batch_size, "batches": args.batches, "train_index_seed": 123456, "noise_seed": 6789,
            "scope": "CPU float32, fixed training probes at final checkpoints; one counterfactual Adam step per probe using saved moments. Not a full-risk or test-PSNR improvement claim.",
            "held_fixed_for_one_step": "Same data, noise, initial power vector; recompute the finite forward with updated parameters.",
            "limitations": "Raw gradient alignment uses Euclidean coordinates. The normalization estimator differentiates only its final power operation, as upstream. Actual Adam directions also depend on saved moments. Finite direction changes are checked separately on one PI20 probe. No claim about global nonconvex optimality."}
    (args.output / "summary.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    main()
