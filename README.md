# CRR-NN：复现与探索

论文：[A Neural-Network-Based Convex Regularizer for Inverse Problems](https://arxiv.org/abs/2211.12461)。
复现范围是 BSD68、噪声标准差 25/255 的图像去噪，包括作者预训练模型评测和 `t=1` 从头训练；没有复现整张 Table II 或 CT/MRI 实验。

## 先看这条实验主线

我们研究的问题是：**把凸恢复目标求得更准，为什么图像质量未必更好？全局正则化强度是否足以适配不同区域？**

1. **复现和现象**：作者模型的 BSD68 去噪；记录目标函数与 PSNR 随迭代的变化，并用高精度解核验。
2. **全局参数与求解过程**：队友在 [`xgan/solver-retune-mechanism`](https://github.com/leastima/convex_optimization_project/tree/xgan/solver-retune-mechanism) 分支研究收敛后重调 lambda/mu、早停能否由换 lambda 复现，以及曲率和求解器行为。该分支独立保留，本次没有合并。
3. **空间差异与影响因素**：在固定全局参数下，比较不同区域的 lambda 扫描曲线；梯度较大的区域在当前开发样本中往往偏好较弱正则化，图像间存在差异。
4. **两种改善途径**：恢复时使用固定空间权重；训练时分别尝试梯度保真损失、梯度条件化凸 R，并通过共同的全局尺度校准区分幅度漂移和适配效果。

这些实验从全局设置推进到空间适配，互相补充；现有调参范围不能排除所有全局参数解释，区域差异也不能直接证明 R 的“真实近似误差”。课程联系是凸函数的非负组合、仿射复合、强凸性、梯度法与收敛精度，以及模型选择和优化求解的区别。一阶段训练参数仍是非凸问题。

### 不重训，直接查看或重画结果

[`evidence/manifest.json`](evidence/manifest.json) 索引已完成实验的小体积结果快照，包含 CSV、实验协议、训练日志、运行时源码及关键图，记录每个文件的来源和 SHA256；不包含训练图片数组或模型权重。

- [区域 lambda 调参曲线](evidence/regional_lambda_curves/curves_gradient.png)：实际 lambda 对实际重建 MSE。
- [两种一阶段改进的原始与尺度校准结果](evidence/stage1_structure_comparison/scale_calibrated/raw_and_calibrated.png)。
- [原始逐图评分](evidence/stage1_structure_comparison/scores.csv)与[尺度校准逐图评分](evidence/stage1_structure_comparison/scale_calibrated/scores.csv)。

安装依赖后可直接重画，无需准备训练数据、无需重新扫描 lambda：

```bash
python project/plot_lambda_response_curves.py \
  --input evidence/regional_lambda_scatter --output results/curves_from_evidence
```

主要结论限于开发实验：梯度保真损失本配方未显示收益；尺度校准后的条件化 R 比原均匀模型高约 0.194 dB，但只比旧空间权重高约 0.034 dB、5/12 张改善，尚未稳定胜过旧规则。不能把反复分析过的 Set12/BSD68 当作新图像盲测。

### 从零运行本轮核心实验

先完成下方安装与 `prepare_data.py`。CPU 均可运行；以下用 MPS 加速，NVIDIA 改为 `cuda`。

```bash
# 恢复阶段：旧空间权重
python project/experiment_spatial_weights.py --device mps

# 区域强度扫描：先生成分析算子，不依赖此前的长迭代产物
python project/export_operator.py
python project/scan_regional_lambda.py --device mps
python project/plot_lambda_response_curves.py

# 一阶段：准备训练 patches，再依次训练、评测、诊断尺度、校准评测
python project/prepare_training_data.py
python project/compare_stage1_structure.py --check-only
python project/run_structure_experiment.py --device mps
```

`run_structure_experiment.py --dry-run` 仅显示四个底层步骤。默认输出 `results/stage1_structure_comparison/`，也可用 `--output` 指定新目录；不覆盖已有训练。若训练完成后评测中断，依次运行 `resume_structure_evaluation.py --output <目录> --device mps`、`analyze_stage1_forces.py --run <目录>` 和 `evaluate_structure_scale_calibration.py --run <目录> --device mps`，无需重训。旧的直接入口 `compare_stage1_structure.py` 仍保留原有训练加 AdaGD 评测行为。

新入口统一使用加速且双精度复核的评测器。归档结果的前 7 个完整图像/噪声案例使用 AdaGD、其余使用该加速评测器；两者求解相同目标并采用相同终点精度要求，不承诺不同设备或重新训练逐位一致。

## 目录

```text
official/          作者完整原始仓库，Git 子模块，不修改原始源码
project/           我们新增的复现、训练和分析代码
evidence/          已完成核心实验的轻量结果与来源哈希
requirements.txt   运行依赖
```

作者仓库：[axgoujon/convex_ridge_regularizers](https://github.com/axgoujon/convex_ridge_regularizers)，锁定提交 `5bd6e3ee3c9e0188f333a8cc3f5dcf7ff8b8e902`。图片、预训练权重和作者参考分数都在该子模块内。作者代码保持独立；我们仅选取轻量实验记录放入 `evidence/`，自己的训练权重和完整生成目录不上传。

| 新增代码（均位于 `project/`） | 用途 |
| --- | --- |
| `prepare_data.py` | 生成 Set12 / BSD68 评测数据 |
| `reproduce_denoising.py` | 调用原始 t-step / AdaGD 评测函数 |
| `prepare_training_data.py` | 生成 BSD400 训练 patches |
| `train_from_scratch.py` | 调用原始 Trainer，记录损失和参数更新 |
| `iteration_sweep.py` | 记录不同求解迭代数下的目标函数、PSNR 和残差 |
| `analyze_iteration_sweep.py` | 汇总早停实验、配对差异及图表 |
| `probe_training_dynamics.py` | 固定训练子集和验证噪声，比较各轮 checkpoint |
| `analyze_seed_variance.py` | 汇总三个训练种子及参数更新曲线 |
| `audit_training_normalization.py` | 固定模型和输入，仅改变 Lipschitz 归一化估计 |
| `compare_lipschitz_training.py` | 比较训练时 2 / 20 次幂迭代的配对实验 |
| `verify_reconstruction_mechanism.py` | CPU 双精度参考解、小步长与误差分解核验 |
| `evaluate_accuracy_stopping.py` | 验证集选择精度阈值后重放测试轨迹 |
| `audit_training_objective.py` | 第一阶段训练损失/MSE 梯度与样条数值诊断 |
| `compare_newton_cg.py` | 固定二阶段目标，对比 AdaGD、Newton-CG 与先 AdaGD 后牛顿的耗时 |
| `inspect_prior_conflict.py` | 检查正则梯度对噪声、干净结构和恢复误差的作用 |
| `experiment_spatial_weights.py` | Set12 选固定空间权重，对比干净图引导、初步去噪图引导和均匀正则化 |
| `explore_lambda_factors.py` | 仅在 Set12 开发图上检查局部强度偏好与图像特征的关系 |
| `export_operator.py` | 从作者模型生成区域扫描所需的冻结分析算子 |
| `scan_regional_lambda.py` / `plot_lambda_response_curves.py` | 区域 lambda 扫描、散点诊断与实际数值调参曲线 |
| `run_structure_experiment.py` | 一阶段核心实验的完整运行入口 |
| `compare_stage1_structure.py` / `structure_aware_crr.py` | 普通微调、梯度保真训练、梯度条件化凸势函数组 |
| `structure_solver.py` / `resume_structure_evaluation.py` | 加速恢复、独立双精度精度复核和中断后继续评测 |
| `analyze_stage1_forces.py` / `evaluate_structure_scale_calibration.py` | 训练数据正则力尺度诊断及统一校准对照 |
| `probe_gradient_aware_training.py` | 较早的短程可行性检查，不作为效果实验 |
| `adaptive_lambda_protocol.json` | 空间规则和两种训练改进的设计、状态与结论 |
| `export_experiment_evidence.py` | 选择已完成实验记录，生成轻量快照和哈希清单 |
| `analysis_protocol.json` | 早停分析的比较口径与效应阈值 |

## 安装与最小复现

```bash
git clone --recurse-submodules https://github.com/leastima/convex_optimization_project.git
cd convex_optimization_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python project/prepare_data.py

# 先跑一张图，检查环境
python project/reproduce_denoising.py --mode tsteps --limit 1 --output results/smoke

# BSD68 全部 68 张图，预训练 t=10 模型
python project/reproduce_denoising.py --mode tsteps --output results/bsd68_sigma25_t10_cpu
python project/reproduce_denoising.py --mode proximal --noise-device cpu --output results/bsd68_sigma25_proximal_cpu
```

如果已经普通 clone 了仓库，先运行 `git submodule update --init --recursive`。
本地验证环境为 Python 3.13.9 / PyTorch 2.8.0。默认使用 CPU，不要求 GPU；训练和长迭代实验建议加 `--device mps`（Apple GPU）或 `--device cuda`（NVIDIA GPU）。跨设备比较时，评测加 `--noise-device cpu` 固定输入噪声。

每个评测目录输出 `summary.json`、`per_image.csv`、对比图和第一张图的数组。生成的数据、模型、日志和结果均被 `.gitignore` 排除。

## 从头训练

```bash
python project/prepare_training_data.py
python project/train_from_scratch.py --seed 42 --name Scratch_Sigma_25_t_1
python project/reproduce_denoising.py --mode tsteps --t 1 --noise-device cpu \
  --model-dir scratch_models/Scratch_Sigma_25_t_1 \
  --output results/scratch_sigma25_t1_bsd68
```

训练文件约 1.53 GB，包含全部 238,400 个 40×40 patches。生成器会对部分 patches 与作者的 `Im2Patch` 做逐位一致检查。训练沿用原始模型、L1 损失、样条 TV2 惩罚、分组 Adam 和每轮乘 0.75 的学习率衰减；仅适配存储、DataLoader、旧版 StepLR 参数和日志，不载入预训练权重。

论文文字写 10 epochs，但原始 Trainer 使用 `range(epochs+1)`，默认实际执行索引 0…10 共 11 次数据遍历、20,482 次更新。`t=1` 指每次前向的一步去噪，与训练轮数不同；这一公式不使用 λ，因此 λ 不更新属于预期行为。

快速检查训练流程可以使用独立名字，避免覆盖正式模型：

```bash
python project/train_from_scratch.py --name Smoke --last-epoch 0 --smoke-batches 2
```

## 探索一：恢复阶段的迭代与早停

```bash
python project/iteration_sweep.py --output results/iteration_sweep_bsd68_set12
python project/analyze_iteration_sweep.py
```

默认上限 2000 步，使用作者 `t=10` 正则器及验证参数 λ=11.31370849898476、μ=16。先完成 Set12，再自动保存验证集选出的统一停止步数，之后处理 BSD68；测试集真值只用于诊断评分。输出为轨迹 CSV、配对统计和图表。可用 `--limit 1 --max-iter 200` 在独立输出目录检查求解流程；分析汇总要求完整的 12+68 张图。

求解更新来自原始 AdaGD，关闭相对更新量早停；若步长精确变为零，后续记录延用该点并标记，不能据此宣称达到精确最优解。目标函数诊断用 CPU float64 的分段线性激活积分，避免原始势函数数值抵消。步数口径为 AdaGD 循环次数，另有一次初始微小更新。

轨迹还记录 `data_fidelity` 与 `weighted_regularizer`，两者相加为 `objective`，用来区分观测拟合与正则化的变化。可用 `--lmbd`、`--mu` 固定另一组参数，例如：

```bash
python project/iteration_sweep.py --device mps --lmbd 11.31370849898476 --mu 16 \
  --output results/iteration_sweep_fixed_parameters
```

上面数值仍是作者的原参数，不是新调参结果。参数调优应仅使用 Set12；比较新的参数时，停止步数/阈值也应按预先约定的 Set12 流程校准，不应直接假定原来的 150 步仍适用。`analyze_iteration_sweep.py --input <结果目录>` 可汇总指定的完整轨迹。

## 探索二：训练随机性与归一化

下面的脚本依次生成三次完整训练、固定噪声下的 BSD68 评测，再进行训练动态分析。若 seed42 已完成，跳过相应两条命令；训练入口会拒绝覆盖已有 checkpoint。

```bash
for seed in 42 43 44; do
  name=Scratch_Sigma_25_t_1
  result=scratch_sigma25_t1_bsd68
  if [ "$seed" != 42 ]; then
    name=Scratch_Sigma_25_t_1_seed${seed}
    result=scratch_sigma25_t1_seed${seed}_bsd68
  fi
  python project/train_from_scratch.py --seed "$seed" --name "$name" || break
  python project/reproduce_denoising.py --mode tsteps --t 1 --noise-device cpu \
    --model-dir "scratch_models/$name" --output "results/$result" || break
done
python project/probe_training_dynamics.py
python project/analyze_seed_variance.py
python project/audit_training_normalization.py
```

`probe_training_dynamics.py` 固定 512 个训练 patches 和 Set12 噪声。训练子集损失使用 checkpoint 保存的 L，验证 PSNR 使用统一的 400×400、200 次幂迭代校准。它是诊断子集，不能当作完整训练目标。

归一化审计默认检查 seed43 的第 2、10 号 checkpoint，仅改变 L，比较保存值、同一暖启动向量下的 2/200 次幂迭代，以及重新初始化的 20/400 网格。可用 `--device`、`--model-dir`、`--epochs`、`--normalizations` 和 `--output` 指定其他配置；此脚本只适用于 `t=1` 模型。

## 已有本地结果与解释边界

下面这些复现、早停和训练随机性实验的完整产物保留在本地；本次新增空间适配实验的轻量记录另见 `evidence/`。

| 设置 | BSD68 平均 PSNR / dB |
| --- | ---: |
| 作者预训练 t10，CPU 十步去噪 | 28.056023 |
| 作者预训练 t10，MPS AdaGD 上限 200 | 28.071485 |
| 从头训练 t1，seed42 | 27.824052 |
| 从头训练 t1，seed43 | 27.823615 |
| 从头训练 t1，seed44 | 27.806275 |

预训练两项与对应作者 CSV 的差分别约为 −0.00848 / +0.00196 dB；对应 checkpoint 的结果不等于论文中跨配置取优的 Table II 数字。均为逐图 PSNR 取平均，`data_range=1`，评分前不裁剪。

- 200→2000 步：68 张图的最终目标函数都更低，53 张 PSNR 下降，平均下降约 0.00907 dB；效应较小，并非每张图都变差。Set12 选出的 150 步相对最终点平均提高约 0.01453 dB。λ/μ 仍是原始求解协议下调好的参数，后续可做重新调参控制实验。
- 三次训练平均 PSNR 的样本标准差约 0.01014 dB。这只初步估计初始化、训练顺序和训练噪声共同引起的变化，未单独隔离初始化。
- seed43 第 2 号 checkpoint 的暖启动 L 从约 0.25269 改为 0.29329 时，同一固定 Set12 输入的 PSNR 从约 28.56894 降至 27.94283 dB。单步预测公式包含 `2/(μL)`，只改测试时 L 就改变了去噪映射。这不能证明用更准确的 L 重新训练会更差，也不能据此建议无约束地减小 L。

## 训练时的 L 估计：配对重训

训练入口的 `--lipschitz-iters` 默认是作者的 2；下面比较 2 与 20。固定 seed43、sigma25、t1、完整训练集、Adam、学习率衰减和 11 次数据遍历，只改变每批训练时的幂迭代次数。保留 20×20 网格、暖启动向量、0.1 下限和原始估计器的求导方式。两组评测都重新使用 400×400、200 次幂迭代校准，测试噪声固定在 CPU。

```bash
python project/compare_lipschitz_training.py --prepare-only
for n in 2 20; do
  python project/train_from_scratch.py --device mps --seed 43 \
    --lipschitz-iters "$n" --name "LipschitzPI${n}_Sigma_25_t_1_seed43" || break
  python project/reproduce_denoising.py --mode tsteps --t 1 --device mps \
    --noise-device cpu --model-dir "scratch_models/LipschitzPI${n}_Sigma_25_t_1_seed43" \
    --output "results/lipschitz_training_comparison_seed43/eval_pi${n}" || break
done
# 可选：相同 seed、相同 PI=2 设置再训练一次，检查数值/运行波动
python project/train_from_scratch.py --device mps --seed 43 --lipschitz-iters 2 \
  --name LipschitzPI2Repeat_Sigma_25_t_1_seed43
python project/reproduce_denoising.py --mode tsteps --t 1 --device mps --noise-device cpu \
  --model-dir scratch_models/LipschitzPI2Repeat_Sigma_25_t_1_seed43 \
  --output results/lipschitz_training_comparison_seed43/eval_pi2_repeat
python project/probe_training_dynamics.py --device mps --seeds 43 43 \
  --names LipschitzPI2_Sigma_25_t_1_seed43 LipschitzPI20_Sigma_25_t_1_seed43 \
  --output results/lipschitz_training_comparison_seed43
python project/compare_lipschitz_training.py
```

这里固定最终第 10 号 checkpoint，不依据测试分数挑轮次。训练日志还记录初始模型/幂迭代向量的哈希和每轮首批带噪输入的哈希，以核对配对条件。单个配对种子只能作为初步比较，不能证明跨随机种子的普遍提升。尚未实现新的训练优化器或学习率策略。

### 配对重训的本地结果

三组均从头训练，seed43、完整数据、20,482 次更新，并使用同一套 BSD68 测试输入和校准。A/B 是相同设置的两次独立运行。初始化、每轮首批带噪输入、训练配置及测试输入检查均通过。

| 训练时每批估计 L 的幂迭代次数 | BSD68 平均 PSNR / dB |
| --- | ---: |
| 2 次，运行 A（原定基线） | 27.785853 |
| 20 次 | 27.851406 |
| 2 次，运行 B（重复对照） | 27.872657 |

原定比较中 20 次高出 A **0.065552 dB**，40/68 张图更好。但相同设置的 B 比 A 高出 **0.086804 dB**，20 次反而比 B 低 **0.021251 dB**。因此当前实验不能证明增加幂迭代次数能带来稳定的 PSNR 提升，不能只报告原定比较的正向差值。训练次数很少，重复对照也不足以精确估计训练结果的方差。

本地 MPS 的八批次短训练重复试验未达到逐位一致，即使开启 PyTorch 确定性算法开关仍如此；完整重复对照进一步显示最终 PSNR 的运行波动。图像 bootstrap 区间仅针对已训练模型和固定噪声，不能代替跨训练重复的不确定性分析。原对照的固定噪声 Set12 最终 PSNR 为 A=28.515145、20 次=28.628565 dB；这两条曲线也不代表已证明跨运行更稳定。

本地输出位于 `results/lipschitz_training_comparison_seed43/`：`summary.json`、三组 `run_comparison.csv`、68 张图的 `paired_per_image.csv`、训练曲线 `comparison.png` 和固定探针/验证曲线 `fixed_validation_curves.png`。三个最终模型保存在各自 `scratch_models/` 目录；这些生成文件不上传到代码仓库。各组训练壁钟时间约 23.5 / 26.0 / 21.1 分钟，运行存在并发和启动时间差，不能当作严格速度对比。

## 优化精度与图像误差：进一步核验

先完成完整迭代轨迹；第一阶段诊断还需要前面 PI2-A、PI20、PI2-B 三组训练 checkpoint。以下命令不改动作者源码：

```bash
python project/verify_reconstruction_mechanism.py --snapshot-device mps
python project/evaluate_accuracy_stopping.py --device mps
python project/audit_training_objective.py --reduction-device mps
```

高精度核验先冻结有效卷积权重和已投影的激活系数，再转换为 CPU float64。用强 Wolfe 线搜索的 L-BFGS 求解同一无约束凸目标；真值只用于评分和分析，不参与求解。对三张已有缓存图，另加入原轨迹中后期质量上升最大的 `test066` 作诊断对照。这不是代表性抽样。

| 图像 | 200 步 PSNR | 双精度参考 PSNR | 差值 / dB |
| --- | ---: | ---: | ---: |
| test023 | 27.549124 | 27.529043 | -0.020081 |
| test001 | 25.103311 | 25.088969 | -0.014342 |
| test068 | 24.956480 | 24.928406 | -0.028074 |
| test066 | 35.305148 | 35.397656 | +0.092508 |

参考点梯度 RMS 约为 1.4e-8 至 4.0e-8。利用去噪目标的 1-强凸性，可得 `F(x)-F* <= ||grad F(x)||^2/2` 和 `||x-x*|| <= ||grad F(x)||`，进而估算最优点 PSNR 的数值不确定区间；这些区间宽度小于 0.00005 dB。它们使用 float64 梯度和精确算术理论，不是区间算术证明。`test023` 从两个起点求得的参考解 RMS 距离约 2.0e-8；从 200 步点继续做 150 次回溯 GD，PSNR 也降至约 27.533919。三个下降样本用 1e-4、1e-3、3e-3 的小梯度步仍是目标下降、PSNR 下降，上升对照则相反。这支持这些样本存在目标与真实误差的方向冲突，不能归因于 AdaGD 单独的数值停滞，也不能泛化成所有图像都会下降。

精度阈值试验只重放已经保存的检查网格，用 `||grad F||^2/(2*N)` 作为每像素优化误差上界的数值代理。阈值只在 Set12 选择，选出 3e-6 后再评估 BSD68：

| 策略 | BSD68 平均 PSNR / dB |
| --- | ---: |
| 固定 200 步 | 28.071487 |
| 验证集选定的固定 150 步 | 28.076951 |
| 网格检查的精度阈值策略 | 28.081460 |
| 2000 步预算终点 | 28.062419 |

阈值策略在 10 张图停于 100 步、56 张停于 150 步、2 张停于 200 步。相对 200 步提高 0.009973 dB，相对固定 150 步提高 0.004509 dB。无缓存实现的模型梯度调用数估算平均为 155，包含额外网格检查；尚未进行墙钟计时或独立噪声验证。记录梯度来自 float32，故不能把该代理当作严格数值证书。收益很小，仍是单个噪声实现下的初步结果。

第一阶段固定四批各 64 个训练 patches，在三个最终 checkpoint 上检查实现中的训练目标与平方误差梯度。12 个模型/批次组合中 5 个夹角余弦为负；对 256 个 patches 平均梯度后，PI20 的余弦约 -0.772，另外两组约 +0.472、+0.985。一个 PI20 批次中，沿训练梯度作 1e-6 范数的小参数更新，训练损失下降而 MSE 增加；沿平方误差负梯度更新则 MSE 减少、训练损失增加。该诊断不是完整训练风险，更不是测试集性能改进，不能据此认定改用 L2 损失一定更好。

样条算子另有一个数值线索：固定输入与上游梯度，多次 MPS 反向计算不能逐位一致；把常数尾部的输入先限制到结点范围，数学上保持受约束样条及其原始参数梯度不变，CPU float64 参照差异约 1e-16，但在短 MPS 诊断中只部分减小了梯度累加波动。尚未用该变体完整重训，不能声称它改善最终 PSNR。

输出分别位于 `results/reconstruction_mechanism_verification/`、`results/accuracy_stopping_replay/` 和训练诊断输出目录。双精度核验不是全部 BSD68 的参考求解；新的精度策略也尚未跨噪声重复。第一阶段的非凸参数优化不能套用第二阶段的强凸误差证书。

## 二阶段 Newton-CG 求解器比较

固定作者 t10 模型、sigma25、lambda=11.31370849898476、mu=16 和测试噪声，比较 AdaGD、从含噪图像开始的 Newton-CG，以及先执行 100 步 AdaGD 再切换 Newton-CG 的混合方法。默认使用三张完整图像 test001/002/003；真值只参与 PSNR 评分，不参与更新、线搜索、切换或停止。

```bash
python project/compare_newton_cg.py --device mps --dtype float32 \
  --thresholds 0.01 0.001 0.0001 0.00001 --repeats 2 \
  --output results/newton_cg_comparison
```

没有 MPS 时用 `--device cpu --dtype float64`。不需要额外训练或前面生成的结果文件；默认从作者模型冻结一个 CPU 有效算子。如需复用已有高精度核验中的完全相同算子，可传入 `--snapshot results/reconstruction_mechanism_verification/frozen_operator.pt`，该本地产物不随仓库分发。

在样条的可微区间，牛顿矩阵为 `I + lambda*mu*W.T*diag(sigma'(mu*W*x))*W`。代码通过 Hessian 与向量乘积求解牛顿方向，使用相对残差 0.1 的 CG 和 Armijo 回溯，不构造完整 Hessian，也不显式求逆。样条结点处选择右侧斜率对应的广义 Hessian；目标是 C1、分段二次的，不能直接套用全局 C2 假设下的经典牛顿二次收敛定理。

线搜索默认在预计下降量接近浮点分辨率时，改用等价的 Bregman 余项公式计算目标变化量，避免相减两个接近的单精度目标值。`--line-search values` 可重现直接相减的版本，`stable_change` 则全程使用稳定公式。稳定公式已用跨多个结点和常数尾部的双精度案例检查；CG 用已知解析解的二次函数检查，梯度及 Hessian 乘积也与自动微分对照。新的双精度势函数/梯度与已有独立 StableObjective 核验实现一致。

各方法以相同的梯度 RMS 阈值比较求解精度；表中的时间包含内层 CG、回溯和阈值监测，排除模型准备、预热及计时后的 CPU float64 复核。输出 `thresholds.csv` 记录首次达到各阈值的耗时，`summary.json` 记录最终解的双精度复核和未达到精度的原因，`source_at_run.py` 保存运行时源码。仅有三张图、每张两次计时，不代表完整 BSD68 的速度表现。达到同一优化精度也不保证相同或更高的 PSNR。

本机 MPS float32 的三张完整图、每张两次计时结果（每张平均秒数）：

| 梯度 RMS 阈值 | AdaGD | Newton-CG | 100 步 AdaGD 后切换 |
| --- | ---: | ---: | ---: |
| 1e-3 | 1.197 | 2.913 | 1.270 |
| 1e-4 | 2.390 | 3.331 | 2.718 |
| 1e-5 | 3.785 | 3.558 | 3.829 |

终点 1e-5 的 18 次运行全部经过 CPU float64 复核达标。Newton-CG 到该阈值平均 36 次外层更新，但内部平均约 568 次 Hessian 乘积；AdaGD 平均 497 次更新。较高精度时牛顿方法的均值略快，但 test001 上直接 Newton-CG 更慢；混合方案也只在其中一张图更快，不能声称普遍加速。主要结果位于 `results/newton_cg_comparison/`，聚合表为 `aggregate_by_accuracy.csv`。

额外的 1e-6 探针中，只有 4/18 次运行通过双精度终点复核；其余包含预算用尽、零步长，以及单精度判停但双精度残差略高于阈值的情况。此精度下未完成的运行不用于加速结论。早期直接相减目标值的版本在部分 MPS 案例中停滞，结果保留在单独目录中，不与修正后的版本混用。

## 正则项与恢复误差方向诊断

已有 `iteration_sweep.py` 保存的 test001/023/068 完整轨迹后，运行：

```bash
python project/inspect_prior_conflict.py
```

如果已有 `verify_reconstruction_mechanism.py` 的冻结算子与 test066 端点，会自动复用；否则使用新冻结的 CPU 算子并跳过上升对照。所有求值在 CPU float64 进行，模型、lambda、mu 和噪声不变。输出位于 `results/prior_conflict_diagnostic/`。初始诊断覆盖全部 68 张图；轨迹案例是此前选择的三个下降案例，test066 是此前选择的最大上升案例，不能当成代表性抽样。

含噪图像上的正则梯度与实际噪声的平均余弦约 0.870，范围约 0.729–0.935；68 张图在初始点沿正则负梯度作充分小的更新，真实 MSE 均会下降。对干净图像，68 张的同一更新方向均降低了内部区域的相邻像素梯度能量。这说明该先验兼有去噪和抑制真实图像变化的作用；干净图像上的正则梯度非零，不能单独证明先验有缺陷。

区域按干净图像 Sobel 梯度幅值的最高/最低 20% 定义，并排除 6 像素边界；不是语义边缘/纹理标注。test023 的 200→2000 步中，高梯度区平均 MSE 增加约 3.31e-5，低梯度区减少约 2.65e-6，全图 PSNR 下降约 0.020 dB。test068 也出现高梯度区变差、低梯度区改善。test066 仍有少量高梯度区损失，但其他区域改善使全图 PSNR 提高约 0.092 dB。

这四例在 200 步的数据项与正则项梯度余弦都接近 -1，不能据此判定质量下降。更直接的诊断是 `-2*<x-x_gt, grad F>/N`：该 MSE 方向导数在三个下降例中为正，在上升对照中为负。数据项与正则项相互抵消是正常最优性行为，目标下降方向与真实误差的冲突才是质量诊断。

`initial_all68.csv`、`trajectory_directions.csv` 和 `endpoint_comparison.csv` 保存数值，`focused_conflict.png` 放大后期变化，其他图展示初始分布及梯度/误差空间图。现有结果只支持固定参数、单次噪声下的这些诊断，尚不能把原因单独归结为 R 的训练质量或推广到全部图像的后期轨迹。

## 固定空间权重的初步实验

```bash
python project/experiment_spatial_weights.py --device mps
```

不重新训练模型，固定原始 lambda、mu。在各通道、各位置的凸势函数上乘非负权重，梯度实现为 `x-y + lambda*W.T*(a*sigma(mu*W*x))`。权重在一次恢复中保持不变，因此仍是凸正则项；去噪数据项使总目标至少 1-强凸。权重全 1 时与原版目标、梯度一致，加权梯度已与标量势函数的自动微分核对。

两种引导图分别为干净图（仅作 oracle 诊断）和原均匀正则化做 200 次 AdaGD 更新的图像（实际可获得）。对引导图做 sigma=1、半径 3 的高斯平滑，再计算 Sobel 幅值；以该图的 90% 分位数归一化并限制到 [0,1]，得到 edge。使用 `a=(1-rho*edge)/mean(1-rho*edge)`，使边缘附近权重降低、其他位置相对增强，权重均值为 1。

先在全部 Set12 上，从 rho=0.25/0.5 中为两种引导分别选择平均 PSNR 最好的非零强度，再冻结选择，测试文件名排序前 12 张 BSD68 图。原始均匀正则化始终单独保留为对照，不因非零候选变差而隐藏结果。另用验证集扫描原 lambda 的 0.8/1/1.25 倍作均匀强度对照；mu 不变。均匀正则化的 200 次更新结果也单独报告，避免混淆早停与目标函数变化。

所有收敛求解统一使用梯度 RMS < 1e-5 的 CPU float64 复核，必要时只对同一目标做双精度精化。除 oracle 权重构建外，真值只用于验证集选择及评分。加权目标和 lambda 对照从已收敛的原版结果暖启动；初步引导仍固定使用 200 次更新时的图像，不随加权求解改变。实验输出位于 `results/spatial_weights_pilot/`，验证集选择文件在测试评分前写出；结果产物不随 Git 仓库分发。

本次 Set12 选择两种引导均用 rho=0.5；全局 lambda 的三档扫描选回原值。在预先指定的 test001–test012、单次固定噪声上：

| 方法 | 平均 PSNR / dB | 相对均匀 200 次更新 / dB |
| --- | ---: | ---: |
| 均匀正则化，收敛求解 | 28.006723 | -0.014259 |
| 均匀正则化，200 次更新 | 28.020982 | 0 |
| 干净图引导固定权重（oracle） | 28.318486 | +0.297504 |
| 初步去噪图引导固定权重 | 28.163583 | +0.142600 |

实际可用的初步去噪图版本，相对均匀收敛解在 11/12 张图改善，相对均匀 200 次更新在 10/12 张改善。test006 相对 200 次更新下降约 0.264 dB，不能声称逐图都改善。对这 12 张图做条件图像 bootstrap，平均增益相对 200 次更新的区间约为 [0.0478, 0.2256] dB；这不覆盖噪声实现、模型训练或其他测试图的不确定性。干净图引导只用于诊断，不是实际算法，也不是严格上界。

验证和测试的全部 132 个收敛评分均通过双精度复核，最大梯度 RMS 约 9.19e-6，无需额外 CPU 精化。权重全 1 的等价性、加权梯度及数值凸性样例检查也通过。预先指定的 test001 中，实际权重版本相对 200 次更新使高梯度区域 MSE 降低约 10%，低梯度区域基本持平；这是单图机制诊断，不能替代全部测试图的区域统计。

用 `python project/experiment_spatial_weights.py --analyze-only` 从已有输出生成 `paired_statistics.json` 和 `paired_test_scores.csv`。`test_psnr_changes.png` 展示逐图增益，`fixed_weight_maps.png` 展示引导图与固定权重。每张图的优化问题仍凸；因为实际权重随观测图像而改变，未直接继承原论文固定正则项下的跨输入稳定性结论。

## 局部正则化强度与特征：开发诊断

```bash
python project/explore_lambda_factors.py --device mps
```

复用现有冻结算子，默认只读取 Set12 的 01/05/09/12 四张开发图，不读取或评分 BSD68。固定 sigma25、lambda=11.31370849898476，分别考察 mu=16/20；两种尺度条件使用同一份 mu16、200 次更新的引导图。验证噪声仍是本项目独立生成器 seed12345 的实现。

先将均匀正则化解精化到 CPU float64 梯度 RMS < 1e-7。在当前样条分段内，解 `H*v=x*-clean`，得到各空间权重对重建误差的一阶导数 `h_p=-lambda*sum_c[sigma(mu*W*x*)*(W*v)]`。再去除内部区域均值，判断固定平均强度时，哪个位置相对加强或减弱更有利。该计算包含整张图的 Hessian 耦合，不能解释为每块图像独立求最优 lambda。

比较的特征是引导图的梯度幅度、7×7 局部标准差、高频活动、方向一致性，以及已学激活函数的零斜率比例。另记录引导图误差（需要干净参考），仅作 oracle 诊断，不能直接作为实际权重的输入。它们可能相互相关，相关性不等于独立因果作用。

在第一张图上，对两种 mu 分别执行 `epsilon=±0.02` 的均值不变扰动 `a=1+epsilon*(high_gradient_mask-mask_fraction)`，重新求解并核对预测误差方向；这不表示每个位置的权重都变化 2%。另用已知解析解的二次函数验证导数公式。输出在 `results/lambda_factor_exploration/`。这只是均匀解附近的一阶方向偏好，不是逐像素最优 lambda，也没有据此更新新的自适应规则。旧数据用于开发探索；冻结方法后，泛化评价需要另外未参与开发的图像和独立噪声。

首轮四张开发图、两种 mu 均完成。以“正值表示相对增强有利”为方向，一张图内计算 Spearman 相关，再取四张图的中位数：

| 可观测特征 | mu=16 | mu=20 |
| --- | ---: | ---: |
| 引导图梯度 | -0.339 | -0.338 |
| 局部对比度 | -0.396 | -0.396 |
| 高频活动 | -0.369 | -0.370 |
| 方向一致性 | -0.069 | -0.068 |
| 激活零斜率比例 | -0.184 | -0.173 |

四张图的前三种特征都呈负相关，但它们相互相关，尚未识别独立作用。高频活动也可能包含边缘和残余噪声，不能直接称为纯纹理指标。方向一致性的关联较弱，且有一张图的方向相反。图 09 的高频活动相关约 -0.537，梯度相关约 -0.206，提示只用梯度的规则可能遗漏信息，仍需条件对照和更多图像检查。

第一张图上，减弱高梯度位置并补偿其他位置的微小扰动，在 mu16 下预测 PSNR 提高 0.026002 dB，重新收敛求解后实测提高 0.025694 dB；反向扰动实测下降 0.026355 dB。mu20 的结果接近。全部八个参考解的双精度梯度 RMS 小于 1e-7，已知二次函数的导数核对最大误差约 1.63e-19。这支持局部敏感度计算及所检查扰动方向，不能据此声称有限幅度的最佳权重或新方法的泛化增益。

## 因素与区域最优强度散点图

```bash
python project/scan_regional_lambda.py --device mps
```

这是开发用 oracle 扫描，不是部署时自动选参。固定作者模型、mu16、sigma25 和周围区域的原始正则化强度，在 Set12 的 01/05/09/12 上，分别用 seed12345/54321 生成完整图像的独立噪声。每张图选规则 3×3 网格的 9 个中心；每个中心独立构造 128×128 上下文，改变中央 64×64 特征位置的权重，评分中央 48×48 像素。卷积和恢复仍在上下文内耦合，周围权重固定为 1。每次只改变一个区域，各区域的最优值不能直接拼成联合最优权重场。

候选强度是原始 lambda 的 `0/0.0625/0.125/0.25/0.5/0.75/1/1.25/1.5/2/3/4/8` 倍。纵轴“最优”严格表示该有限候选集内、给定上下文和周围权重下，中央区域真实 MSE 最小的 lambda。干净图只参与评分及明确标注的 oracle 误差特征，求解和可部署特征不使用真值。引导图是完整含噪图像在原版均匀正则化下恰好 200 次更新的结果。各因素横轴取评分区域均值，激活零斜率比例也从该引导计算。

每个区域使用独立的 AdaGD 步长和停止条件；批处理与单独求解在已知二次函数上核对一致，最大解析解误差约 3.07e-11。所有扫描结果由 CPU float64 复核梯度 RMS < 1e-5，必要时对原目标做混合精度 Newton-CG 精化（GPU 提出方向，CPU float64 梯度及 Armijo 检验控制精度），仍不达标时用双精度 LBFGS。混合精化的已知二次函数最大解析解误差约 8.57e-9，加权 Hessian 乘积与自动微分的相对误差约 1.26e-16。利用 1-强凸性 `||x-x*|| <= ||grad F(x)||`，为评分 MSE 给出保守的数值误差范围。灰色竖线表示与最佳结果相差 0.01 dB 内、再考虑此数值误差的候选跨度，不是统计置信区间；中间可能有不满足条件的候选。黑圈标出最优值落在搜索边界的点。

第一份噪声下，对四张图的中央区域额外扫描 160×160 上下文，检查扩展周围区域后最优候选是否变化。这只是有限的截断边界检查。四张图的区域和两次噪声也不能当作大量独立图像；图中相关系数先在同一图像、同一噪声的 9 个区域内计算，再报告中位数，不作像素级显著性声明。

输出在 `results/regional_lambda_scatter/`：`scans.csv` 保存逐候选分数及精度，`features.csv` 保存因素，`regional_optima.csv` 保存纵轴标签，`scatter_*.png` 为各因素独立散点图，`all_factor_scatter.png` 为总览。已有结果可用 `--analyze-only` 重画。该诊断不直接证明一阶段 R 拟合存在缺陷，仍需区分空间强度校准、整体参数、有限噪声实现和先验表达能力。

首轮完成 72 个主要区域标签及 4 个扩大上下文的检查，共 988 次区域候选恢复。全部通过 CPU float64 精度复核，最大梯度 RMS 约 7.42e-6；没有标签落在搜索边界，主要最优强度范围是原始 lambda 的 0.75–1.5 倍。两次噪声下，36 个位置中 33 个选择同一候选（91.7%），候选排序 Spearman 相关约 0.945；四个扩大上下文的检查均未改变最佳候选。这是固定网格上的有限重复性检查，不代表精确连续最优值或更多噪声下的统计区间。

01/09/12 三张图在两次噪声下均有区域差异，05 的全部区域在两次噪声下均选择原始 lambda。对于有区域差异的 6 个图像/噪声组合，区域特征与最佳强度的 Spearman 相关中位数分别为：梯度 -0.833、局部对比度 -0.833、高频活动 -0.840、方向一致性 +0.162、激活零斜率比例 -0.866；oracle 引导误差为 -0.881。05 的相关系数因纵轴恒定而未定义，明确保留为无网格差异案例，不能把这些中位数解释为全部图像都有同样规律。原始逐组合系数见 `within_case_correlations.csv`。

梯度与局部对比度的同图/同噪声秩相关平均约 0.994，梯度与高频活动约 0.942，不能把各因素的散点趋势当作独立机制。`feature_intercorrelations.csv` 保存这一检查。方向一致性的关联方向因图像变化，暂不支持通用规则。进一步细化最佳值附近的候选并做匹配梯度的条件比较，再检验只依赖可观测特征的规则，才能判断额外因素是否有独立预测价值。即使空间强度改进成立，也不能仅据此归因于一阶段拟合不足。

独立散点图同时导出 PNG/PDF。`source_at_run.py` 和 `source_sha256` 对应数值扫描源码，`analysis_source_sha256` 对应最后生成图表的源码；图形排版改动不重新求解。较早一轮在高强度精度核验处停止，未完成的协议单独保留于 `results/regional_lambda_scatter_failed_precision/`，不计入本轮任何数值。

## 用实际数值画 lambda 调参曲线

```bash
python project/plot_lambda_response_curves.py
```

只对现有扫描结果重新绘图，不重新求解。横轴为实际 lambda，纵轴为实际区域重建 MSE，不做归一化、对数或损失平移；MSE 也不是用于恢复的凸目标 F。仿照多条超参数扫描曲线比较最低点的展示方式，将各图像内的 9 个位置按第一份含噪引导图的因素值分成低/中/高三组，每组 3 个位置；组别在第二次噪声中固定。先平均每组区域及两次噪声，再对四张图像等权平均。点是实际扫描值，连线只连接已有点，星号是组平均 MSE 的最低已测点，不作平滑拟合。

输出目录 `results/regional_lambda_curves/` 中，`curves_因素.png/pdf` 为分组平均曲线，`curves_因素_by_image.png/pdf` 分别显示四张图像，`all_factor_curves.png/pdf` 为六个因素总览。主图放大原始 lambda 的 0.5–2 倍范围，但轴标签使用实际数值；已验证全部组的最低已测点都在此范围内。`curves_因素_full.png/pdf` 保留全部 13 个候选。`group_curves.csv`、`image_group_curves.csv`、`group_memberships.csv` 和 `tested_group_minima.csv` 保存曲线、固定组别及最低点。

本轮按梯度分组后，低/中/高组的组平均 MSE 最低已测 lambda 分别为 11.3137/11.3137/8.4853。梯度、局部对比度、高频活动这三个因素的三等分恰好选中相同的位置，因此对应曲线相同，不能算三个独立证据。组平均 MSE 的最优 lambda，与单独区域最优 lambda 的平均或中位数不是同一统计量；图像间的差异请查看单图版本。已逐因素核对图表的 MSE 与原始扫描直接分组平均结果一致，运行源码和输入文件哈希保存在同目录。

## 固定全局参数的一阶段结构感知训练：可行性检查

保留此前均值为 1 的空间权重规则，不继续开发单向减弱的改版。新的研究目标是：固定 lambda/mu 后，改进 R 的学习能否改善各类结构的恢复，并减少它对旧空间权重校正的依赖。当前空间权重收益不是某个已知“真实 R”的近似误差证据；作者的卷积响应已经包含对图像结构的感知。完整设计更新在 `project/adaptive_lambda_protocol.json`。

```bash
python project/probe_gradient_aware_training.py
```

该命令只做 8 次更新的配对可行性检查，不评估去噪质量。两个分支从同一个作者 sigma25/t10 checkpoint 开始，使用相同 BSD400 patches、噪声和更新次数：一支按原来的 L1+TV2 目标继续训练，另一支增加 `beta*mean(abs(Sobel(output)-Sobel(clean)))`。这里是图像空间梯度保真，不是惩罚恢复图梯度大小，也不是优化目标关于 x 的梯度。lambda 固定为 11.31370849898476（以 float32 存储），mu 固定为 16，不参与优化。沿用 t10 展开；不能用不含 lambda 的原始 t1 前向检验固定 lambda 下的训练适配。

保持原有凸 CRR 结构，只训练卷积及单调样条参数，推理公式仍是无引导条件的 R(x)。把作者每图像求和的 L1 损失改写为逐像素均值时，同步将 TV2 系数除以 1600，保留原相对强度。训练梯度监督使用 BSD400 干净训练图，不读取 Set12/BSD68。

当前可行性检查已经通过：两个分支反向传播有限、R 参数发生更新、lambda/mu 保持不变，投影后的样条系数非降，抽样凸性检查通过；标量势函数自动微分与显式 R 梯度的相对差异约为 2.68e-6/1.87e-6。结果在 `results/stage1_gradient_training_smoke/`，含运行源码、协议、两支权重及训练轨迹。没有验证/测试 PSNR，不能据此声称训练改善了图像质量。

后续效果实验需要普通继续训练作等预算对照，并分别对每个 R 使用均匀强度和原空间权重，充分求解后比较。固定 lambda 仍允许 R 整体幅度变化，因此还需要原 R 的全局缩放/全局 lambda 对照。改善有限步输出不保证改善收敛解，两者分开记录。若再考虑把梯度显式纳入 R 公式，应使用观测引导图产生的固定非负门控与凸势函数组合；由优化变量 x 动态决定权重时，原凸性论证不再直接适用。

## 一阶段两种改进的配对效果实验

```bash
python project/compare_stage1_structure.py --check-only
python project/compare_stage1_structure.py --device mps
```

该实验从作者未剪枝的 sigma25/t10 模型开始，固定 lambda=11.31370849898476、mu=16。每次配对微调含三个分支：普通继续训练、增加 beta=1 的梯度保真损失、使用三个梯度条件化凸势函数组。两份数据/噪声种子为 713/714；各分支每份种子使用完全相同的 256 个批次、batch16，共 4096 个 BSD400 patch/噪声对。不是从头完整训练。卷积/样条 Adam 学习率分别为 2e-5/1e-6，不按 Set12 分数选训练轮次。

所有分支统一使用 40 次强凸加速梯度展开进行训练，区别于作者原来的 t10 前向及上面的 8 步可行性检查；这是为了改善训练有限步与收敛恢复之间的匹配。步长使用各组最大激活斜率的谱估计，10 次暖启动幂迭代并留 10% 余量。幂迭代是数值估计，不能把它误称为严格认证的全局上界。普通继续训练使用同样的展开和更新预算，避免把额外训练或训练求解器的改变误认为新损失的效果。

条件化结构位于 `project/structure_aware_crr.py`：共用卷积 W，三套独立的单调样条，各套势函数都凸。门控是固定引导梯度的非负三角基函数，三者之和为 1；训练前将原样条复制三份，故初始模型与原模型一致。TV2 对三组取平均。条件化模型增加了样条参数和计算量，不宣称与普通分支具有相同参数量或壁钟预算。

条件化门控使用绝对 Sobel 梯度，并在 32 个 BSD400 训练 patch 的观测引导图上预先标定一个固定 q90 尺度，排除 6 像素边界；训练与整图推理共用此尺度。标定种子 901/902，不读取 Set12 分数。避免在每个小 patch 重新分位归一化，使“高梯度”的含义在训练和整图推理中发生变化。每个引导图仍由原始冻结模型做 200 次 AdaGD 更新。旧空间权重对照仍使用原来的逐图 q90、rho=0.5、均值为 1 的规则，没有修改。

效果评测的主集合是全部 Set12、固定噪声种子 12345；01/05/09/12 另外用种子 54321 检查有限重复性，不将该子集与主集合混合平均。每个新 R 分别在均匀强度和旧空间权重下求解；另保留原 R 的 lambda×0.8/1.25 对照。为检查条件化是否主要学习了强弱变化，将其三组激活在样条结点上拟合为“共同平均激活×各组非负标量”，保留已学卷积，单独恢复评分。这个投影只是诊断对照，不是最优训练的尺度模型，残差也可能包含逐通道的幅度变化，不能仅据此声称学到了必要的非线性形状。

每个恢复目标都求解到相同精度，并经 CPU float64 梯度 RMS < 1e-5 复核。输出在 `results/stage1_structure_comparison/`：运行协议、源码快照、各组冻结算子/可训练权重、`scores.csv`、`primary_method_means.csv`、`primary_seed_means.csv`、逐图配对表和结果图。旧试验的分数不与此处混用。初始使用 patch 内相对门控的设置在效果评测前中止，单独归档于 `results/stage1_structure_comparison_patch_relative_aborted/`，不进入任何结果统计。

后续大图评测使用 `resume_structure_evaluation.py` 和 `structure_solver.py` 的强凸加速求解，保留此前 7 个完整图像案例、重算一个中断的部分案例，不重新训练。与 AdaGD 的两例核对中，PSNR 相差小于 0.001 dB，均通过同样的 CPU float64 梯度残差要求。数值谱估计留余量，不作为严格上界认证；最终解的精度独立复核。恢复记录、源码与求解器哈希保存在 `evaluation_resume_protocol.json` 及对应源码快照中。各方法使用不同暖启动，计时只作运行日志，不作速度基准。

```bash
python project/analyze_stage1_forces.py
python project/evaluate_structure_scale_calibration.py --device mps
```

`analyze_stage1_forces.py` 在另选的 32 个 BSD400 训练 patches 的干净/含噪输入上，拟合新 R 的恢复正则力对原 R 正则力的最佳非负整体倍数，得到 `force_shape_diagnostics.json`。不使用 Set12 真值或 PSNR。还区分条件化样条的全局标量投影残差与逐通道标量投影残差；小的逐通道残差意味着大部分组间差异可由通道尺度解释，不能自动归因于非线性形状变化。

尺度校准实验把每个新 R 的全部势函数除以上述正数，再以原来的全局 lambda/mu 恢复整套 Set12、噪声 12345，另对四张诊断图检查旧空间权重。模型保持凸性。这是明确的全局模型幅度校准，与改变有效 lambda 在代数上可交换；它用于将普通继续训练和两种新训练放到共同尺度上比较，不是声称识别了某个真实 R。有限训练探针的力匹配也不保证所有输入上的强度完全一致。校准前后结果分别保存，不按测试图选择是否校准。输出在 `results/stage1_structure_comparison/scale_calibrated/`。

本轮配对微调和评测已完成。下表为全部 Set12、噪声 12345，先平均两份微调结果、再按图像等权平均的实际 PSNR（dB）：

| 方法 | 直接微调结果 | 训练数据尺度校准后 |
| --- | ---: | ---: |
| 原 R，均匀强度 | 28.845264 | 不适用 |
| 原 R，旧空间权重 | 29.005434 | 不适用 |
| 普通继续训练 | 27.782705 | 28.672093 |
| 增加梯度保真损失 | 27.682846 | 28.649972 |
| 梯度条件化 R | 28.536061 | 29.039750 |
| 条件化 R 的共同曲线/组标量投影 | 28.400487 | 28.875395 |

未经校准时，两种新方法均未超过原模型。训练数据的正则力整体倍数拟合显示，普通继续训练增大到约 1.327–1.328 倍，梯度保真训练为 1.339–1.345 倍，条件化为 1.277–1.278 倍；因此固定 lambda 数值仍不能隔离 R 的尺度变化。不要只报告校准后的正结果。

在共同的训练数据尺度校准后，梯度保真损失比普通继续训练平均下降 0.022121 dB，12 张均下降，本配方未显示收益。条件化 R 比普通继续训练提高 0.367658 dB，12 张均改善；比原模型提高 0.194450 dB，12 张均改善，最小增益约 0.022785 dB。与旧空间权重相比只提高 0.034316 dB，5/12 张改善，最差下降约 0.144964 dB，因此没有证据称它稳定胜过旧方法。该对照的最大改善是图02约 +0.4965 dB、图08约 +0.2624 dB，均值受这些案例影响。

条件化模型的校准后两份微调均值分别为 29.036344/29.043157 dB。相对共同曲线/每组单标量投影，完整条件化平均高 0.164355 dB，12 张均高；但投影没有保留逐通道独立尺度。样条结点上的逐通道标量投影残差仅约 1.26%/1.44%，仍不能把额外效果单独归结为必要的非线性曲线形状变化。可观测结论是梯度条件化的特征适配在本轮有效，不是测出了某个真实 R 的近似误差。

按原始固定引导图定义的高/低梯度区，校准后的条件化模型相对原模型使平均区域 MSE 分别从约 0.002962/0.000466 变为 0.002719/0.000457。另在四张预先指定诊断图上继续加入旧空间权重，条件化结果的变化约为 +0.13470/+0.12556/-0.13512/-0.01621 dB，仍有正有负，不能说空间校正规律已被完全吸收。

原始实验共 288 个评分，最大双精度梯度 RMS 约 9.64e-6；尺度校准及投影对照共 124 个评分，最大约 9.03e-6，均达标且没有重复评分键。第一套额外检查了 4 张图的另一份噪声，尺度校准套只使用主噪声 12345。结果仍是已经参与方法开发的 Set12、短程微调、两份训练重复，尚未评测未参与开发的新图像。最终图 `scale_calibrated/raw_and_calibrated.png` 使用实际 PSNR，展示正、负结果与旧空间权重基线。
