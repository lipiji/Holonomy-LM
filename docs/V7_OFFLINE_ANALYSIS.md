# V7 闭环切映射的只读离线分析

目标是分清三个问题。哪些旋转块长期有较强的反馈？相邻两步的反馈如何传递？在保留所有单步映射的条件下，原始时间顺序对长程拉伸有多少贡献？

入口 [analyze_v7_offline.py](../scripts/analyze_v7_offline.py) 直接读取 [Phase 2C 预更新快照](V7_PHASE2A_PHASE2C.md)。只运行无梯度前向和离线 FP64 矩阵运算。无需训练语料，不启动 DDP、优化器、反向传播、反馈干预或任何 A/B/C 训练任务。

## 服务器运行

在仓库根目录使用原训练环境。只加载自己保存的可信快照，文件中包含 Python、NumPy 与 PyTorch 随机数状态，加载时会使用 `weights_only=False`。

```bash
git pull --ff-only origin master
python -B scripts/analyze_v7_offline.py runs/v7_phase2 --dry-run
CUDA_VISIBLE_DEVICES=0 python -B scripts/analyze_v7_offline.py runs/v7_phase2 --device cuda --shuffles 32
```

一张 GPU 依次回放已保存的所有 rank 和微批次。预演检查可用清单、文件是否齐全且非空，不加载张量，不写报告。默认处理 `gamma` 和 `feedback` 中已有的完整快照。计划保存的步号为 180、260、340、360、380。正在写入且尚无清单的目录会提示跳过。若需强制核对十份快照，追加 `--arms gamma feedback --steps 180 260 340 360 380`，缺失时终止。

若先看第 380 步，运行下列命令。再运行上面的全量命令会复用该步的同配置结果。

```bash
CUDA_VISIBLE_DEVICES=0 python -B scripts/analyze_v7_offline.py runs/v7_phase2 \
  --device cuda --arms gamma --steps 380 --shuffles 32
```

- 第一个路径也可传单组目录、`checkpoints` 或 `gamma/checkpoints/step_000380`。第 380 步指第 379 步更新后的权重和第 380 步的输入。需保留 `manifest.json`、`pre_step.pt` 及所有 `rank_*.pt`。只读指标日志或 `base_latest.pt` 无法恢复这条轨迹。
- `--ranks 0` 可只回放某个 rank。`--device cpu` 用于小规模检查。涉及后端变化时优先核对原训练日志。`--lengths 128 512` 可指定前缀，整段始终包含在内。默认对 1024 步轨迹测 64、128、256、512、1024。
- `--seed 42` 控制置换，`--gamma-eps 0.01` 仅定义小反馈的描述性阈值。`--out runs/v7_offline` 指定独立输出目录。请勿在训练目录内写入或向同一输出目录并发启动多个进程。

## 四项分析

### 1. 方向相干性

对每条轨迹分别计算 $\hat u_t,\hat p_t,\mathrm{gen}_t$ 与各自前一步的有符号余弦，再沿时间取均值。`u_mean`、`p_mean`、`gen_mean` 描述输入投影的方向持续性。零向量不定义方向，跳过关联的相邻对并保留有效计数。这些量无法单独判断切映射的连乘是否放大。

### 2. 反馈的时间集中程度

逐轨迹记录 $|\gamma|$ 的均值、最大值、严格为零和小于等于阈值的比例，以及有效占比

$$
f_\gamma = \frac{(\sum_t|\gamma_t|)^2}{L\sum_t\gamma_t^2}.
$$

全零时约定为 0。若只有 $m$ 个等幅非零值，则 $f_\gamma=m/L$。稀疏性与绝对幅度分开看。报告还给出 $\kappa$ 的均值与最大值、最小 $J$、平均单步 $\log \sigma_{\max}$、它与 FTLE 的差值 `gap` 和比值 `rho`（FTLE 除以平均单步对数拉伸，分母为零时留空）。

### 3. 共同标架中的跨步交叉项

固定每一步已经观测到的输入和标架。令 $X_t=\delta C_t C_t^\top$，用六维 Spin(4) 坐标表示。$g_t$ 为原始六维生成元，$Q_t=\operatorname{Ad}_{R_t}$，$b_t$ 满足 $b_t^\top X=\hat u_t^\top X C_{t-1}\hat p_t$，其中右端的 $X$ 按反对称矩阵理解。沿该轨迹的局部导数为

$$
D_t=Q_t+\gamma_t g_t b_t^\top,\qquad
P_0=I,\qquad P_t=Q_t P_{t-1}.
$$

旋转输运会改变读写方向。把输入和输出端拉回同一初始标架，得到

$$
K_t=P_t^\top D_tP_{t-1}=I+M_t,\qquad
M_t=x_t y_t^\top,\quad
x_t=\gamma_tP_t^\top g_t,\quad y_t=P_{t-1}^\top b_t.
$$

原序下 $K_L\cdots K_1=P_L^\top D_L\cdots D_1$，所以所有奇异值保持一致。计算 $b_t$ 使用回放得到的前一步标架，$P_t$ 用实际单步旋转在 FP64 下重新累积。

两步连乘中超出两个一次项的部分恰为

$$
M_{t+1}M_t=x_{t+1}\underbrace{(y_{t+1}^\top x_t)}_{\text{跨步读写内积}}y_t^\top.
$$

- `cross_forward_mean` 是上述内积在当前因子约定下的均值。`cross_product_norm_mean` 给出乘积的 Frobenius 范数均值，量化单向传递。即使迹为零，也可能存在非零传递。
- `cross_raw_mean` 保留有符号的 $\operatorname{tr}(M_{t+1}M_t)$，包含零反馈步。`cross_mean` 则对下式沿有效相邻对取均值，保留 $\gamma$ 的符号影响。

$$
R_t=\frac{(y_{t+1}^\top x_t)(y_t^\top x_{t+1})}
{\kappa_{t+1}\kappa_t},\qquad
\kappa_t=\|M_t\|_F,\qquad -1\le R_t\le1.
$$

- `cross_weighted` 按 $\kappa_{t+1}\kappa_t$ 加权，另报绝对值均值、正值比例和有效对数。分母为零的对不参与归一化统计。若原序或所有重排都没有有效对，则该轨迹的配对差值为空。报告中原序 R、重排 R 与 ΔR 采用相同的有效轨迹集合。
- $R_t$ 对交换相邻两个因子对称，只描述二阶迹的符号和大小。完整乘积还包含更远的配对和高阶项。

### 4. 固定切映射后打乱时间顺序

对每个前缀长度 $L$，计算 $\lambda_L=L^{-1}\log\|D_L\cdots D_1\|_2$。沿原轨迹先构造所有映射并冻结，再在该前缀内部抽取均匀随机排列 $\pi$。同一次抽样的时间索引用于各样本、块、层、rank 和两组实验。每条轨迹的因子始终独立连乘，未混合样本或使用未来 token。

| 对照 | 按时间左乘的因子 | 保持的量 |
|---|---|---|
| 共同标架 | $K_{\pi(L)}\cdots K_{\pi(1)}$ | 每一步在原输运下的完整秩一更新，成对移动 $x_t,y_t$ |
| 直接重排 | $D_{\pi(L)}\cdots D_{\pi(1)}$ | 原坐标中的完整切映射，包括每一步自己的旋转 |

两者都严格保留各步局部奇异值与行列式的多重集合。重排后相邻标架通常无法抵消，故两种对照可以不同。交叉项的重排与共同标架的 FTLE 使用相同索引。模型输入没有改变，置换之后不重算状态或重建新的 $P_t$。

- `delta_ftle` 和 `direct_delta_ftle` 分别是原序减两类重排均值。正值表示原序放大更强，负值表示原序抑制放大。`delta_log_gain` 等于 $L\Delta\lambda_L$，取指数得到原序增益与重排增益几何均值之比。
- 每次重排先算块内各轨迹 FTLE 的均值，再统计这些均值的 P95 和尾比 $(1+\#\{\bar\lambda_{\pi}\ge\bar\lambda_{\rm obs}\})/(1+S)$。各次排列有放回抽样，允许抽中原序，数值平局计入上尾。默认 $S=32$，最小尾比为 $1/33$。同一排列下的不同样本不能充当独立置换。尾比仅作描述，未校正多重比较。
- 若原序与重排都强，说明这批固定映射在多个顺序下都能放大。若两种 Δ 的符号相反，结论依赖于是否连同旋转一起重排。即使 Δ 很大，也不能据此直接断定训练发散的原因、整网梯度大小或语言建模收益。

**合成校验**　单测构造了两条 1024 步轨迹，$J=1$、$\kappa=0.05$，相邻 $u,p,g$ 余弦分别为 0、0.75、0。交替施加剪切 $S,S^\top$ 时，$R=+1$，整段增益约 $1.31\times10^{11}$。改为 $S,S^{-\top}$ 后，$R=-1$，增益约 1.0114。这是区分单步几何、相邻交叉项与全程乘积的校验样例，训练结果需要从真实快照读取。

## 如何读报告

1. 先检查 `runs/v7_offline/summary.md`。每个前缀均核对两种标架的原序 FTLE，整段还独立对照训练诊断函数。超出 `atol=1e-8, rtol=1e-6` 时终止。旁边有同 run、同一步、同 rank 的 `metrics.rank*.jsonl` 时，额外比较每层每个微批次每块的 FTLE 最大值。无匹配时显示匹配数 0。重建差异超过 `1e-5` 或设备类型变化会提示复核。
2. 看 L3 n20 与 n21、L7 n23 与 n22，再查 `blocks.csv` 中的全体旋转块。层从 1 起，块从 0 起。每条轨迹先沿时间计算，再等权汇总为块级均值、中位数、P95、最大值和有效样本数。CSV 列名在指标名后追加统计量，如 `delta_ftle_mean`。原序峰值的 rank、微批次、样本及其配对差值来自同一条轨迹。
3. 每个 `组名_step_步号_摘要/` 保留 `summary.json`、`permutations.json` 和 `trajectories.jsonl.gz`。逐行解压后可按 `rank, micro, layer, sample, block, length` 定位，每行含原序统计、两组 FTLE 重排值和 R 重排值。默认 4 rank × 2 微批次 × 8 样本 × 2 层 × 24 块 × 5 个前缀，每个快照共 15,360 行。
4. 顶层报告仅汇总本次选择。单步目录按输入文件摘要、匹配日志、代码、设备与分析设置复用，命中时校验轨迹和置换文件。更换配置会新建子目录。若旧结果损坏，指定新的独立 `--out` 保留原文件。

用原训练环境运行 `python -B -m pytest -q tests/test_v7_offline_*.py` 可单独复核这组测试。CUDA 可用时还会比较相同冻结轨迹在 CPU 与 GPU 上的两类重排结果。
