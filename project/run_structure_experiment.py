"""Run paired training, verified evaluation, force diagnostics and calibration.

Prepare BSD400 patches first. A new output directory is required. Commands
are printed before execution. Interrupted evaluation can be resumed with the
individual scripts; completed training is never automatically overwritten.
"""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path,
                        default=ROOT/"results/stage1_structure_comparison")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run = str(args.output.resolve())
    jobs = [
        ["compare_stage1_structure.py", "--train-only", "--device", args.device, "--output", run],
        ["resume_structure_evaluation.py", "--device", args.device, "--output", run],
        ["analyze_stage1_forces.py", "--run", run],
        ["evaluate_structure_scale_calibration.py", "--device", args.device, "--run", run],
    ]
    for script, *options in jobs:
        command = [sys.executable, str(ROOT/"project"/script), *options]
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
