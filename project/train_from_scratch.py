"""Run the official Trainer, optionally varying training Lipschitz iterations.

Default: sigma25, t1, full 238400-patch training set, upstream epochs 0..10.
No pretrained model or optimizer state is loaded. See run_manifest.json.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "official"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
sys.path[:0] = [str(OFFICIAL / "training"), str(OFFICIAL)]

import numpy as np
import torch
from torch.utils.data import Dataset
import trainer


class DensePatches(Dataset):
    def __init__(self, path, limit=None):
        self.path = path
        self.array = np.load(path, mmap_mode="r")
        # Preserve upstream HDF5's lexicographic string-key order and shuffle.
        keys = sorted(map(str, range(len(self.array))))
        random.shuffle(keys)
        self.indices = [int(k) for k in keys]
        if limit is not None:
            self.indices = self.indices[:limit]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return torch.from_numpy(self.array[self.indices[index]].copy())


class QuietProgress:
    def __init__(self, iterable, **kwargs):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def set_description(self, text):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--t", type=int, default=1)
    parser.add_argument("--last-epoch", type=int, default=10)
    parser.add_argument("--smoke-batches", type=int, default=None)
    parser.add_argument("--name", default="Scratch_Sigma_25_t_1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lipschitz-iters", type=int, default=2,
                        help="Warm-start power iterations per training batch (upstream: 2).")
    args = parser.parse_args()
    if args.lipschitz_iters < 2:
        parser.error("--lipschitz-iters must be at least 2")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    output = ROOT / "scratch_models" / args.name
    output.mkdir(parents=True, exist_ok=True)
    if (output / "checkpoints").exists():
        raise RuntimeError(f"Refusing to overwrite existing training run: {output}")

    config = json.loads((OFFICIAL / "trained_models/Sigma_25_t_1/config.json").read_text())
    config["exp_name"] = args.name
    config["sigma"] = 25
    config["training_options"]["t_steps"] = args.t
    config["training_options"]["epochs"] = args.last_epoch
    config["training_options"]["lipschitz_power_iterations"] = args.lipschitz_iters
    config["logging_info"]["log_dir"] = str(ROOT / "scratch_models")
    config["logging_info"]["save_epoch"] = 1
    config["train_dataloader"]["train_data_file"] = str(ROOT / "training_data/bsd400_patches_40_stride10.npy")
    config["val_dataloader"]["val_data_file"] = str(OFFICIAL / "training/data/preprocessed/BSD/validation.h5")
    config["train_dataloader"]["num_workers"] = 0
    config["val_dataloader"]["num_workers"] = 0

    original_dataset = trainer.dataset.H5PY
    def data_factory(path):
        if str(path).endswith(".npy"):
            return DensePatches(path, args.smoke_batches * 128 if args.smoke_batches else None)
        return original_dataset(path)
    trainer.dataset.H5PY = data_factory
    trainer.tqdm = QuietProgress
    # PyTorch 2.8 removed the obsolete verbose keyword. LR values are unchanged.
    original_step_lr = torch.optim.lr_scheduler.StepLR
    def step_lr(*pos, **kw):
        kw.pop("verbose", None)
        return original_step_lr(*pos, **kw)
    torch.optim.lr_scheduler.StepLR = step_lr

    started = time.perf_counter()
    manifest = {"device": args.device, "seed": args.seed, "from_scratch": True,
                "pretrained_weights_loaded": False, "t_steps": args.t, "sigma": 25,
                "full_training_patches": 238400, "smoke_batches": args.smoke_batches,
                "training_lipschitz_power_iterations": args.lipschitz_iters,
                "training_lipschitz_grid": 20, "training_lipschitz_floor": 0.1,
                "lipschitz_autograd": "Original estimator: intermediate iterations under no_grad; final operation differentiable.",
                "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "training_patch_manifest_sha256": hashlib.sha256((ROOT / "training_data/manifest.json").read_bytes()).hexdigest(),
                "epoch_first_noisy_batch_sha256": {},
                "epoch_indices": list(range(args.last_epoch+1)),
                "epoch_note": "Upstream Trainer uses range(epochs+1); final index 10 means 11 passes, unlike paper's prose saying 10 epochs.",
                "adapters": ["Dense float32 storage with identical patch values/order",
                             "num_workers=0 for local macOS loading", "Remove obsolete StepLR verbose keyword",
                             "CSV progress in addition to official TensorBoard", "Save checkpoint each epoch"],
                "torch": torch.__version__, "python": sys.version,
                "randomness_scope": "Seed changes initialization, training order, training/validation noise; final test noise is separately fixed.",
                "official_commit": subprocess.check_output(["git", "-C", str(OFFICIAL), "rev-parse", "HEAD"], text=True).strip()}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    with (output / "training_steps.csv").open("w", newline="") as log:
        fields = ["step", "epoch", "elapsed_seconds", "loss", "lipschitz", "lmbd", "mu", "tv2"]
        writer = csv.DictWriter(log, fieldnames=fields)
        writer.writeheader()
        dynamics_log = (output / "parameter_dynamics.csv").open("w", newline="")
        dynamics_writer = csv.DictWriter(dynamics_log, fieldnames=[
            "step", "epoch", "parameter_group", "learning_rate", "gradient_norm",
            "parameter_norm_before", "update_norm", "relative_update_norm", "parameters_without_gradient"])
        dynamics_writer.writeheader()

        class RecordedTrainer(trainer.Trainer):
            def __init__(self, *pos, **kw):
                super().__init__(*pos, **kw)
                # Keep the original denoising formula, floor, warm start and
                # differentiation policy. Override only training power count.
                original_bound = self.model.precise_lipschitz_bound
                def bound(n_iter=50, differentiable=False):
                    if self.model.training and differentiable:
                        n_iter = args.lipschitz_iters
                    return original_bound(n_iter=n_iter, differentiable=differentiable)
                self.model.precise_lipschitz_bound = bound
                digest = hashlib.sha256()
                for name, value in self.model.state_dict().items():
                    digest.update(name.encode())
                    digest.update(value.detach().cpu().numpy().tobytes())
                digest.update(self.model.u.detach().cpu().numpy().tobytes())
                manifest["initial_model_and_power_vector_sha256"] = digest.hexdigest()
                (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")

            def tStepDenoiser(self, x_noisy, t_steps=50):
                step = getattr(self, "_recorded_optimizer_steps", 0)
                if self.model.training and step % len(self.train_dataloader) == 0:
                    manifest["epoch_first_noisy_batch_sha256"][str(self.epoch)] = hashlib.sha256(
                        x_noisy.detach().cpu().numpy().tobytes()).hexdigest()
                    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
                return super().tStepDenoiser(x_noisy, t_steps=t_steps)

            def optimizer_step(self):
                step = getattr(self, "_recorded_optimizer_steps", 0)
                measurements = []
                if step < 20 or step % 100 == 0:
                    for name, optimizer in zip(["convolution", "spline", "lambda", "mu"], self.optimizers):
                        parameters = [p for group in optimizer.param_groups for p in group["params"]]
                        before = [p.detach().clone() for p in parameters]
                        gradient_squared = sum((p.grad.detach()**2).sum() for p in parameters if p.grad is not None)
                        gradient_norm = gradient_squared.sqrt().item() if torch.is_tensor(gradient_squared) else 0.
                        norm = sum((p.detach()**2).sum() for p in parameters).sqrt().item()
                        measurements.append((name, optimizer, parameters, before, gradient_norm, norm))
                super().optimizer_step()
                for name, optimizer, parameters, before, gradient_norm, norm in measurements:
                    update = sum(((p.detach()-old)**2).sum() for p, old in zip(parameters, before)).sqrt().item()
                    dynamics_writer.writerow({"step": step, "epoch": self.epoch, "parameter_group": name,
                                              "learning_rate": optimizer.param_groups[0]["lr"],
                                              "gradient_norm": gradient_norm, "parameter_norm_before": norm,
                                              "update_norm": update,
                                              "relative_update_norm": update/norm if norm > 0 else None,
                                              "parameters_without_gradient": sum(p.grad is None for p in parameters)})
                if measurements:
                    dynamics_log.flush()
                self._recorded_optimizer_steps = step+1

            def write_scalars_tb(self, logs):
                super().write_scalars_tb(logs)
                record = {"step": self.wrt_step, "epoch": self.epoch,
                          "elapsed_seconds": time.perf_counter()-started}
                for key, value in logs.items():
                    record[key] = value.item() if torch.is_tensor(value) else value
                if not all(np.isfinite(value) for value in record.values()):
                    raise RuntimeError(f"Nonfinite training values: {record}")
                writer.writerow(record)
                if self.wrt_step % 100 == 0:
                    log.flush()
                    print(json.dumps(record), flush=True)

            def valid_epoch(self, epoch):
                super().valid_epoch(epoch)
                print(f"EPOCH_COMPLETE {epoch}; elapsed={time.perf_counter()-started:.1f}s", flush=True)

            def save_checkpoint(self, epoch):
                super().save_checkpoint(epoch)
                status = {"last_saved_epoch": epoch, "elapsed_seconds": time.perf_counter()-started}
                (output / "status.json").write_text(json.dumps(status, indent=2)+"\n")

        instance = RecordedTrainer(config, seed=args.seed, device=args.device)
        print(f"STARTED {args.name}; {len(instance.train_dataloader)} batches/pass; {args.last_epoch+1} passes", flush=True)
        instance.train()
        dynamics_log.close()
    manifest["completed"] = True
    manifest["elapsed_seconds"] = time.perf_counter()-started
    manifest["final_checkpoint"] = str(output / f"checkpoints/checkpoint_{args.last_epoch}.pth")
    manifest["final_checkpoint_sha256"] = hashlib.sha256(Path(manifest["final_checkpoint"]).read_bytes()).hexdigest()
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("TRAINING_COMPLETE " + json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
