"""Publish a small, auditable result snapshot without images or model weights.

Copies only selected completed runs. The manifest hashes every exported file
and records its original repository-relative path. Never reruns experiments.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
RUNS = ["spatial_weights_pilot", "regional_lambda_scatter", "regional_lambda_curves",
        "stage1_structure_comparison"]
EXCLUDED = {"latest_case_partial.csv", "scores_before_accelerated_resume.csv"}
FIGURES = {"curves_gradient.png", "curves_gradient_by_image.png", "all_factor_curves.png",
           "raw_and_calibrated.png", "primary_comparison.png", "test_psnr_changes.png"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"evidence")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    selected = []
    for run in RUNS:
        source = ROOT/"results"/run
        if not (source/"summary.json").exists():
            raise FileNotFoundError(f"Completed run required: {source}")
        for path in sorted(source.rglob("*")):
            if not path.is_file() or "cache" in path.relative_to(source).parts or path.name in EXCLUDED:
                continue
            if path.suffix in {".csv", ".json", ".py"} or path.name in FIGURES:
                selected.append(path)
    records = []
    for path in selected:
        relative = path.relative_to(ROOT/"results")
        target = args.output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        records.append({"file": relative.as_posix(), "source": path.relative_to(ROOT).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {"scope": "Completed development experiments; no unseen-image generalization claim",
                "contains": "Scores, protocols, training logs, source snapshots and selected figures; no model weights or image arrays",
                "files": records}
    (args.output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"files": len(records), "bytes": sum(r["bytes"] for r in records),
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
