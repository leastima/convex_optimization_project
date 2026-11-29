"""Export the original frozen operator used by regional lambda diagnostics.

Run prepare_data.py first. This uses the same initialization, pruning and
effective CPU weights as the original iteration analysis; no training occurs.
"""
import argparse
from pathlib import Path

import torch

from iteration_sweep import ROOT, StableObjective, load_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT/"results/reconstruction_mechanism_verification/frozen_operator.pt")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(4)
    model, _ = load_inputs("cpu")
    frozen = StableObjective(model, 11.31370849898476, 16.)
    snapshot = {"layers": frozen.layers, "coefficients": frozen.coeff,
                "grid": frozen.delta, "lambda": frozen.lmbd, "mu": frozen.mu}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(snapshot, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
