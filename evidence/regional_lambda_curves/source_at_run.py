"""Replot existing regional scans as raw MSE-versus-lambda tuning curves.

Feature groups are defined within each image using the first noise guide and
held fixed for the second noise. Neither axis nor regional errors are
normalized. Stars mark actual tested minima of group-mean reconstruction MSE.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


FEATURES = {
    "gradient": "引导图梯度",
    "local_std": "局部对比度",
    "highpass_rms": "高频活动",
    "coherence": "方向一致性",
    "zero_slope_fraction": "激活零斜率比例",
    "guide_error_oracle": "引导图真实误差（仅诊断）",
}
COLORS = ["#2877B5", "#E49A28", "#C94B4B"]
GROUP_NAMES = ["低", "中", "高"]


def save(fig, output, stem):
    fig.savefig(output/f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(output/f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def panel(ax, curves, title, lmbd, full=False, legend=False):
    minima = []
    for group, rows in curves.groupby("group"):
        rows = rows.sort_values("lambda_region")
        best = rows.loc[rows.mse.idxmin()]
        shown = rows if full else rows[rows.multiplier.between(.5, 2)]
        label = f"{GROUP_NAMES[int(group)]}组"
        if legend:
            label += f"  最低点 λ={best.lambda_region:.2f}"
        color = COLORS[int(group)]
        ax.plot(shown.lambda_region, shown.mse, "o-", color=color,
                lw=2, ms=4.5, label=label)
        ax.scatter([best.lambda_region], [best.mse], color=color, marker="*",
                   s=210, edgecolors="white", linewidths=.65, zorder=5)
        minima.append(best.lambda_region)
    ax.axvline(lmbd, color="#999999", ls="--", lw=.9, zorder=0)
    ax.set(title=title, xlabel="正则化强度 λ", ylabel="重建误差 MSE（越低越好）")
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    if not full:
        ticks = lmbd*np.array([.5, .75, 1, 1.25, 1.5, 2])
        ax.set_xticks(ticks, [f"{tick:.2f}" for tick in ticks])
    ax.grid(axis="y", color="#E8E8E8", lw=.7)
    ax.set_axisbelow(True)
    ax.margins(x=.035, y=.12)
    if legend:
        ax.legend(frameon=False, fontsize=10, loc="best")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"results/regional_lambda_scatter")
    parser.add_argument("--output", type=Path, default=ROOT/"results/regional_lambda_curves")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((args.input/"summary.json").read_text())
    if not protocol["completed"]:
        raise RuntimeError("Need completed scans")
    scans = pd.read_csv(args.input/"scans.csv")
    scans = scans[scans.context == 128].copy()
    features = pd.read_csv(args.input/"features.csv")
    first_seed = min(features.seed)
    reference = features[features.seed == first_seed].sort_values(["image", "cy", "cx"]).copy()
    keys = ["image", "cy", "cx"]
    lmbd = protocol["lambda"]
    plt.rcParams.update({"font.family": "Arial Unicode MS", "font.size": 11,
                         "axes.titlesize": 13, "axes.labelsize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "pdf.fonttype": 42})
    all_memberships, all_curves, all_image_curves, all_minima = [], [], [], []
    for feature, title in FEATURES.items():
        membership = reference[keys+[feature]].copy()
        rank = membership.groupby("image")[feature].rank(method="first")-1
        counts = membership.groupby("image")[feature].transform("size")
        membership["group"] = (3*rank/counts).astype(int)
        assert membership.groupby(["image", "group"]).size().eq(3).all()
        all_memberships.extend(membership.assign(feature=feature).to_dict(orient="records"))
        data = scans.merge(membership[keys+["group"]], on=keys, validate="many_to_one")
        # Equal-size regions -> ordinary MSE means; average noises, then give
        # each development image equal weight. No normalization by baseline.
        image_curves = data.groupby(["image", "group", "multiplier", "lambda_region"], as_index=False).mse.mean()
        overall = image_curves.groupby(["group", "multiplier", "lambda_region"], as_index=False).mse.mean()
        all_curves.extend(overall.assign(feature=feature).to_dict(orient="records"))
        all_image_curves.extend(image_curves.assign(feature=feature).to_dict(orient="records"))
        for image_name, c in [("all", overall)]+list(image_curves.groupby("image")):
            for group, g in c.groupby("group"):
                best = g.loc[g.mse.idxmin()]
                if not .5 <= best.multiplier <= 2:
                    raise RuntimeError("Focused x-range must include every tested group minimum")
                all_minima.append({"feature": feature, "image": image_name, "group": int(group),
                                   "best_lambda": best.lambda_region, "best_mse": best.mse})
        fig, ax = plt.subplots(figsize=(8.5, 5.6))
        panel(ax, overall, f"按{title}分组", lmbd, legend=True)
        fig.text(.5, .01, "每条线：该组区域的平均 MSE；星号：实测最低点；竖虚线：原始 λ", ha="center", fontsize=10)
        fig.tight_layout(rect=(0, .045, 1, 1))
        save(fig, args.output, f"curves_{feature}")
        fig, ax = plt.subplots(figsize=(8.5, 5.6))
        panel(ax, overall, f"按{title}分组（全部候选）", lmbd, full=True, legend=True)
        fig.tight_layout()
        save(fig, args.output, f"curves_{feature}_full")
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, (name, c) in zip(axes.flat, image_curves.groupby("image")):
            panel(ax, c, f"图 {Path(name).stem}", lmbd, legend=True)
        fig.suptitle(f"按{title}分组：分别查看四张图像", fontsize=16)
        fig.text(.5, .012, "每组含 3 个区域、2 次噪声；组别由第一份引导图固定；星号为实测最低点", ha="center", fontsize=11)
        fig.tight_layout(rect=(0, .045, 1, .96))
        save(fig, args.output, f"curves_{feature}_by_image")

    curves = pd.DataFrame(all_curves)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.8))
    for ax, (feature, title) in zip(axes.flat, FEATURES.items()):
        panel(ax, curves[curves.feature == feature], title, lmbd)
    handles = [Line2D([], [], color=color, marker="o", lw=2, label=f"因素{label}组")
               for color, label in zip(COLORS, GROUP_NAMES)]
    handles.append(Line2D([], [], color="#555555", marker="*", ms=12, ls="", label="实测最低点"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=12)
    fig.suptitle("λ 扫描曲线：比较不同因素组的最低点", fontsize=18)
    fig.tight_layout(rect=(0, .06, 1, .95))
    save(fig, args.output, "all_factor_curves")
    curves.to_csv(args.output/"group_curves.csv", index=False)
    pd.DataFrame(all_image_curves).to_csv(args.output/"image_group_curves.csv", index=False)
    pd.DataFrame(all_memberships).to_csv(args.output/"group_memberships.csv", index=False)
    pd.DataFrame(all_minima).to_csv(args.output/"tested_group_minima.csv", index=False)
    member_table = pd.DataFrame(all_memberships).pivot(index=keys, columns="feature", values="group")
    metadata = {"input": str(args.input), "completed": True,
                "lambda": lmbd, "group_reference_seed": int(first_seed),
                "grouping": "Within each image rank first-noise guide features; three groups of three locations; fixed across noises",
                "averaging": "Raw regional MSE, equal-region and equal-noise mean within image, then equal-image mean",
                "axes": "Actual lambda and actual reconstruction MSE; no normalization, logarithm, or loss offsets",
                "focused_range": [lmbd*.5, lmbd*2], "all_group_minima_in_focus": True,
                "full_candidates_also_saved": True,
                "style_reference": "https://arxiv.org/abs/2203.03466, Figure 1",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "input_hashes": {name: hashlib.sha256((args.input/name).read_bytes()).hexdigest() for name in ["scans.csv", "features.csv"]},
                "identical_membership_to_gradient": {name: bool((member_table[name] == member_table.gradient).all()) for name in FEATURES},
                "caveats": ["Existing four development images, two noise draws, conditional regional scans",
                            "Colored groups are observed-feature terciles, not controlled interventions",
                            "Minimum of mean MSE differs from mean or median of regional optimal lambdas",
                            "Connected line segments join tested points; stars are tested minima, not interpolated optima",
                            "Reconstruction MSE is not the convex reconstruction objective F(x)"]}
    (args.output/"summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n")
    (args.output/"source_at_run.py").write_bytes(Path(__file__).read_bytes())
    print(pd.DataFrame(all_minima).query("image == 'all'").to_string(index=False))
    print(json.dumps(metadata["identical_membership_to_gradient"]))


if __name__ == "__main__":
    main()
