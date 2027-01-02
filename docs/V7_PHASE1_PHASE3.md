# V7 闭环失稳定位与短程机制实验

两个入口互相独立，可以分开运行。请在服务器仓库根目录、原实验的 Python 环境中执行。不要启动 `scripts/run_v7_abc.sh`，旧总控会按新代码重新计算缓存指纹。

- Phase 1 只训练 `v7_closed_c`，复现原 57M 训练的前 400 步，保留原始精确反传和裁剪操作。
- Phase 3 只调度 `cond_a5` 和 `dyn_alias_quad` 的新短程课程。原 Stage 1 用 L=8 训练，这里只在评估时使用 L=8、16。
- 不读写旧模型结果目录 `runs/v7_abc`，不执行 136M 复测、57M A/B 训练、Wiki 评估或旧 Arena 训练。下列卡号来自原日志，可按空闲情况替换。

```bash
git pull --ff-only origin master
export CUDA_VISIBLE_DEVICES=0,3,6,7
python scripts/run_v7_phase1.py --dry-run
python scripts/run_v7_phase3.py --dry-run --courses 1 2 4 --archs A C --seeds 42
```

## Phase 1　捕捉首个异常更新

```bash
python scripts/run_v7_phase1.py
```

入口先验证 `data_cache/general_code_mix_disjoint_150m_bpe` 的文档去重、文件长度及与 [原日志](../results/exp_v7_abc_part1/log_v7_abc.txt) 一致的 train/val SHA-256。可用 `--data-dir` 指向同一批文件。随后在第一个可见设备上运行 T=1024 的 PyTorch 与 Triton 前向、输入梯度、内部伴随对照及非有限值定位测试。缺少四张可见卡、Triton 被禁用、测试跳过或失败都会在训练前退出。

训练使用 4 卡 DDP、BF16、small、seed 42、每卡微批 8、累积 2 次、序长 1024，共 65,536 tokens/步。峰值学习率 6e-4，预热 110 步，总计划 2200 步。截停参数 `--stop-at-step 400` 只限制循环次数。诊断期间跳过常规验证与模型发布，不生成可能被当作已完成训练的 `base_results.json`。

### 查看记录

默认输出在 `runs/v7_phase1/closed_c/`，入口拒绝覆盖非空目录。另一次实验可以指定新的 `--out-dir`、`--diag-v7-every 10` 或 `--master-port`。

| 文件 | 内容 |
|---|---|
| `phase1_summary.json` | 最近一次报告的步号、终止原因、已通过检查的更新数、有效 tokens、耗时和吞吐 |
| `metrics.rank*.jsonl` | 每个进程独立记录第 1 步、每 20 步、截停步和异常步。每行含学习率、各微批次损失、参数梯度、每层几何量与反向观测 |
| `failure/pre_step.pt` | 主进程保存的更新前模型、Adam、调度器和训练配置 |
| `failure/rank_*.pt` | 各进程的实际微批次、步前 RNG、采样偏移和本地异常字段 |

`reason=stop_at_step` 表明诊断区间内未触发异常。`reason=nonfinite` 会使所有进程保存证据后以非零状态退出，终端可能显示 torchrun 的 ChildFailedError。先检查各 rank 的最后一行。某个进程的 `local_nonfinite` 为空表示它在这一检查点没有发现本地异常。最后一个微批次的全局梯度经过 DDP 归约，多个进程同时报警时应结合各自的闭环内部记录判断。

```bash
python - <<'PY'
import json, pathlib
base = pathlib.Path("runs/v7_phase1/closed_c")
print((base / "phase1_summary.json").read_text())
for path in sorted(base.glob("metrics.rank*.jsonl")):
    r = json.loads(path.read_text().splitlines()[-1])
    print(path.name, {k: r.get(k) for k in ("step", "stage", "micro", "grad_norm_fp32",
          "grad_norm_fp64", "max_abs_after_clip", "local_nonfinite")})
    for layer in r["layers"]:
        print(layer["layer"], layer["micro"], layer["ftle"].get("max"),
              layer["max_abs"], layer["location"].get("adjoint"))
PY
```

- 每步检查初始或上一步更新后的参数和 Adam 状态。每微批次在反传前检查损失和闭环前向张量，在反传后检查内部伴随、扫描梯度和累计参数梯度。裁剪后再次检查梯度和原生 `clip_grad_norm_` 返回的裁剪前范数。任意进程出现非有限值均触发同步停机。
- `stage=clip` 且 `grad_norm_fp64` 有限、`grad_norm_fp32="inf"`、`max_abs_after_clip=0` 支持 FP32 范数归约溢出。此时会在优化器更新前停止。若 `stage=backward` 已异常，检查各层 `adjoint`、`dCL/dCR`、`dqL/dqR`、`dgen` 和参数梯度。若 `stage=update`，检查 `param.*` 和 `adam.*`。
- 层号从 1 开始。微批次和 `location` 中的样本、时间、旋转块、可选分量下标从 0 开始。有限张量记录绝对值最大处，非有限张量按扫描方向记录首个异常位置。`adjoint` 是该步传向上一标架的左右四元数八个分量的最大绝对值。反向时间从大到小。`bad_forward` 记录前向异常位置。
- 几何统计在真实轨迹上固定各 token 输入，计算标架子系统的切空间导数。单步指标包括反馈绝对值、生成元谱范数、κ、体积倍率 J、最大奇异值及其对数。FTLE 对完整 6×6 切映射依次左乘，每步用共同的 Frobenius 范数归一化，最后恢复累计对数尺度并求最大奇异值。`gap` 为平均单步对数拉伸减 FTLE。局部上界可以很松，FTLE 也不能单独证明整网 NaN 的原因。
- `at_adjoint` 对准伴随峰值或首个非有限位置，给出该 token 的局部几何量、同一样本和旋转块的全序列 FTLE。优先查看这组数据，避免把来自不同样本的两个最大值直接关联。
- `valid_tok_s` 仅累计通过全部检查的训练步，计入数据读取、快照、观测和同步检查，排除定期几何报告与失败步。它反映诊断运行的开销，不能直接与未插桩吞吐比较。诊断期间主进程会额外保留一份更新前的模型和优化器张量。

### 回放失败的单步

仅在 `failure/` 含完整快照和四个 rank 文件时执行。使用自己产生的可信快照。回放复用同一批次、RNG 与优化器状态，只尝试出错的那一步，结果写入 `runs/v7_phase1/replay/`。重新建立的 DDP 梯度桶、归约顺序和硬件环境可能导致浮点差异。

```bash
python scripts/run_v7_phase1.py --replay runs/v7_phase1/closed_c/failure
```

## Phase 3　分开测短程拟合与外推

可在 Phase 1 结束或捕获异常后单独启动。先运行 12 个新任务，再按需要运行 24 个混合长度对照。两组均使用 tiny、每个任务 2000 步、batch 64、8 个常规评估批次。若只想训练闭环 C，将两条命令中的 `--archs` 参数组改为 `--archs C`。

```bash
python scripts/run_v7_phase3.py --courses 1 2 4 --archs A C --seeds 42
python scripts/run_v7_phase3.py --courses mix --archs A B C C0 --seeds 42 43 44
```

每个固定长度独立初始化训练，课程之间不继承权重。mix 在每四个批次内随机排列 L=1、2、3、4，各出现一次。相同 seed 下，A/B/C/C0 的全部共享权重与 A 一致，B/C/C0 的额外投影复用另一条确定的随机序列。C0 保留零反馈偏置。即使只训练 C，也会在 CPU 构造 A 的初始权重供拷贝，不运行 A 的训练。

输出在 `runs/v7_phase3/tiny_cuda_<指纹>/`。每个 `train_<课程>/` 有独立的 JSON 与日志，`summary_*.md` 用于对比，`summary_*.json` 保存完整统计。相同代码、配置、输出路径和 seed 的成功任务会命中缓存。可以扩大 seed 或架构集合，已完成的同配置任务自动跳过。

1. 先看 L=1 的末态完全匹配率与逐查询准确率。短程样本空间有限，训练和评估可能覆盖同一语义，优先把它当作拟合与读出检查。L=2、4 再检验操作组合，L=8、16 检验外推。
2. `dyn_alias_quad` 需要先绑定别名再触发条件，L=1 的四联 EM 为 N/A，仍报告普通查询和末态 EM。
3. `cond_a5` 在固定训练长度和 L=4、8 上做干预，混合课程覆盖 L=1、2、4、8。C/C0 测关闭反馈、单位标架、同条件交换和反条件交换。报告干净样本命中数和两种交换后的反事实翻转率。分母为零时标记 N/A，跨 seed 均值只计有效 seed，并报告样本标准差。
4. 闭环几何统计覆盖每个长度的全部常规评估批次，按样本数池化，方向相容性按有效生成元数加权。干预样本独立计分。结合末态 EM、四联 EM 与反事实翻转率判断功能性，避免仅凭几何相容性得出结论。
