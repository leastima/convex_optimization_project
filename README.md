# CRR-NN：复现与探索

论文：[A Neural-Network-Based Convex Regularizer for Inverse Problems](https://arxiv.org/abs/2211.12461)。
复现范围是 BSD68、噪声标准差 25/255 的图像去噪，包括作者预训练模型评测和 `t=1` 从头训练；没有复现整张 Table II 或 CT/MRI 实验。

## 目录

```text
official/          作者完整原始仓库，Git 子模块，不修改原始源码
project/           我们新增的复现、训练和分析代码
requirements.txt   运行依赖
```

作者仓库：[axgoujon/convex_ridge_regularizers](https://github.com/axgoujon/convex_ridge_regularizers)，锁定提交 `5bd6e3ee3c9e0188f333a8cc3f5dcf7ff8b8e902`。图片、预训练权重和作者参考分数都在该子模块内。我们不另行复制这些文件，也不上传自己的实验产物。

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
| `analysis_protocol.json` | 早停分析的比较口径与效应阈值 |
| `solver_check.py` / `plot_solver_check.py` | GD、AdaGD、FISTA（有无重启）收敛对比（Xiaozhen Gan） |
| `retune_converged.py` / `validate_coarse_to_fine_fixed.py` | 收敛条件下用 Set12 重新调 λ、μ；调参工具副本修正 μ 下标（Xiaozhen Gan） |
| `eval_bsd68_abc.py` / `analyze_abc.py` | BSD68 上早停、精确解、重新调参解的配对对照（Xiaozhen Gan） |
| `diag_early_stop_vs_lambda.py` / `plot_early_stop_vs_lambda.py` | 早停能否由换 λ 复现（Xiaozhen Gan） |
| `mechanism_early_stop.py` / `plot_mechanism.py` | 早停与精确解之差的曲率与区域分解（Xiaozhen Gan） |
| `sure_pilot.py` / `plot_sure.py` | 空间加权 CRR-NN，每张图用 Monte-Carlo SURE 无监督选参数（Xiaozhen Gan） |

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

这些数字来自整理前已完成的实验；原始产物仍保留在本地，未提交到这个代码仓库。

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

## 探索三：早停为何优于精确解（Xiaozhen Gan）

**结论**：200 步早停比精确最小值高约 0.009 dB，原因与 λ、μ 是否匹配无关，而是早停本身的正则化效应（早停即正则化）。

1. 用 FISTA + 重启求解，停止精度改为相对更新 1e-7。它与 AdaGD 收敛到同一解，步数少 2.5–4.6 倍；与上节双精度参考解在 4 张图上相差 < 1e-4 dB。
2. 在收敛条件下只用 Set12 重新调 λ、μ（官方粗到细工具的副本，修正了细化 μ 时误用 λ 下标的错误，另做 1% 细扫）：λ 不变，μ 16→20，仅 +0.0013 dB。BSD68 上精确解仍比 200 步低 0.0077 dB（95% CI 不含 0），否定"参数不配套"的猜想。
3. 新猜想：两者之差落在目标函数曲率≈1 的方向（正则器几乎不弯曲：低频变化与样条线性区的边缘），梯度下降在这些方向最慢，而正则器在此逐渐压平结构。验证：68 张图上差值的 Rayleigh 商为 1.04–1.19（噪声 8.4，κ≈291）；早停的优势 84% 来自梯度最大的 10% 像素，最平坦的 50% 像素为 −27%；在 Set12 上换 λ 或把 μ 增至 64，精确解都追不上早停。

```bash
python project/solver_check.py --device mps                       # 求解器对比，约 25 分钟
python project/plot_solver_check.py
python project/solver_check.py --device mps --solvers fista_restart --tol 1e-7 \
  --output results/explore/stop_rule_check                       # 验证停止精度
python project/retune_converged.py --device mps                   # 粗到细调参，约 30 分钟，可续跑
python -c "print(' '.join(f'{l},{m}' for m in (16,20) for l in sorted({round(10.9*1.01**k,4) for k in range(9)}|{11.31370849898476})))" \
  | xargs python project/retune_converged.py --device mps --score-only   # λ 1% 细扫，约 16 分钟
python project/eval_bsd68_abc.py --device mps                     # BSD68 对照，约 30 分钟
python project/analyze_abc.py
python project/diag_early_stop_vs_lambda.py --device mps          # 约 25 分钟
python project/plot_early_stop_vs_lambda.py
python project/mechanism_early_stop.py --device mps               # 约 10 分钟
python project/plot_mechanism.py --device mps
```

结果在本地 `results/explore/`，不上传。BSD68 只用于评测和解释机制，不参与挑参数；仅检验了 σ=25、t=10 模型和单个噪声实现。

## 探索四：SURE 自动调参的空间加权 CRR-NN（Xiaozhen Gan）

**结论**：把探索三发现的"边缘少磨"明确写进凸目标，并让每张图用 SURE 自己选强度（不看干净图），BSD68 上从 28.071 提到 **28.325 dB**（+0.254 dB，95% CI [0.218, 0.293]，68/68 张更好）。

1. 先用官方 200 步 AdaGD 得到引导图，按其边缘强度 e 设非负权重 a = (1−ρe)/均值（沿用上文空间权重规则）；加权目标仍是强凸的，用 FISTA + 重启解到最小值。
2. 每张图在 ρ ∈ {0, .25, .5, .75, 1} × λ 倍数 {0.9, 1, 1.1, 1.25} 和官方结果中，选 Monte-Carlo SURE（Ramani 等 2008）最小者；散度由扰动输入再解一次估计，整个流程当黑盒。候选范围只在 Set12 前 5 张上试点确定。
3. SURE 排序与真实 MSE 几乎一致（逐图秩相关中位数 0.988），拿到"看干净图挑"上限的 97%；比固定规则 ρ=0.5 高 0.134 dB（CI [0.081, 0.202]）。67/68 张选了 ρ>0，提升来自按区域区分强度，而非全局 λ。
4. 小规模稳健性检查：λ 倍数下限放宽到 0.8，前 22 张无一选中、结果不变；换一次噪声（种子 777，前 5 张），逐图提升与官方噪声几乎相同（平均 +0.187 vs +0.181 dB），5/5 更好。

```bash
python project/sure_pilot.py --device mps                         # Set12 前 5 张试点，约 4 分钟
python project/sure_pilot.py --device mps --dataset bsd68 --rhos 0 0.25 0.5 0.75 1.0 \
  --mults 0.9 1.0 1.1 1.25 --epsilons 0.002 --output results/explore/sure_bsd68   # 约 2.5–4 小时，可 --resume
python project/plot_sure.py
python project/sure_pilot.py --device mps --dataset bsd68 --rhos 0.25 0.5 0.75 --mults 0.8 \
  --epsilons 0.002 --output results/explore/sure_bsd68_m08 --limit 22          # 稳健性：λ×0.8
python project/sure_pilot.py --device mps --dataset bsd68 --limit 5 --noise-seed 777 --rhos 0 0.25 0.5 0.75 1.0 \
  --mults 0.9 1.0 1.1 1.25 --epsilons 0.002 --output results/explore/sure_bsd68_noise777   # 稳健性：换噪声
```

代价是计算量约为官方求解的 20 多倍；仅检验了 σ=25、t=10 模型。
