# V7 Phase 2A 与 2C 服务器实验

本轮保留原始 V7-C、精确反传、AdamW 衰减分组和全局梯度裁剪，不做 κ 限幅。只启动两个新的学习率对照。请使用独立入口 `scripts/run_v7_phase2.py`，旧的 `run_v7_abc.sh` 会重新计算历史任务的缓存指纹。

| 组别 | 反馈参数的峰值学习率 | 来源 |
|---|---|---|
| C-Exact | 全部 6e-4 | 读取 [Phase 1 的 400 步记录](../results/exp_v7_phase1/closed_c/phase1_summary.json) |
| gamma | 仅 `cl_gamma_proj.weight` 和 `bias` 为 6e-5，其余为 6e-4 | 新训练 |
| feedback | `cl_gamma_proj`、`cl_u_proj`、`cl_p_proj` 全部为 6e-5，其余为 6e-4 | 新训练 |
| A、B | 沿用已有训练结果 | 读取 [ID 和 Wiki 评估](../results/exp_v7_abc_part1) |

每个低学习率组在整个预热和余弦调度期间保持 0.1 倍。沿用原来的权重衰减系数，AdamW 的实际衰减步长也随该组学习率缩小。两个新组各自从 seed 42 开始，互不继承参数。Phase 2C 的观测和快照随两组训练同时执行。

## 1. 先检查前 400 步

在服务器仓库根目录、原实验 Python 环境中运行。卡号沿用上轮，可换成其他四张空闲卡。确认数据缓存可用，并为两组检查点与日志预留约 12 GB 以上的空间。多次异常回放可能需要额外空间。

```bash
git pull --ff-only origin master
export CUDA_VISIBLE_DEVICES=0,3,6,7
mkdir -p runs
set -o pipefail
python scripts/run_v7_phase2.py --stop-at-step 400 --dry-run
python scripts/run_v7_phase2.py --stop-at-step 400 2>&1 | tee runs/phase2_400.log
```

- 预演仅打印计划。正式运行时按范围、参数、数据、代码和检查点校验缓存。两个实验按顺序各用四卡 DDP。只跑一组可加 `--arms gamma` 或 `--arms feedback`。
- 默认训练分片在 `data_cache/general_code_mix_disjoint_150m_bpe`，入口核对文档去重、GPT-2 分词器、词表大小和原始 train/val 摘要。路径可通过 `--data-dir` 指定。若使用自定义路径或 `--diag-v7-every`，续训时保持一致。
- 每卡微批 8，梯度累积 2 次，序长 1024，BF16，每步 65,536 tokens。截停不改变 2200 步计划和 110 步预热。Phase 1 已做 T=1024 核验，入口不再启动旧训练或测试套件。
- 读 `runs/v7_phase2/summary.md` 和 `summary.json`。表中 CE 是该步所有 rank 的训练均值，ΔCE 只对齐 C-Exact 已经记录的同一步。只有 2200 步完成后的独立评估才进入 PPL 表。

## 2. 从第 401 步继续

```bash
python scripts/run_v7_phase2.py 2>&1 | tee runs/phase2_full.log
```

不带截停参数时，入口会将未完成的组训练至 2200 步。可直接从头执行这一条，也可先按第 1 节截停。完成组自动跳过。入口检查 `phase2_progress.json` 与 `base_latest.pt` 的一致性，恢复模型、Adam、调度器、各进程 RNG 和训练数据偏移。例行截停与正常完成时才写这份更新后检查点。已有异常、不兼容或残缺证据会保留，禁止自动覆盖。若任一训练分支出现非有限值，入口记录失败并继续处理另一组，最终返回非零状态。

训练结束后自动评估新组，ID 用 64 批、batch 4、长度 512/1024/2048/4096，Wiki 用 128 批、batch 2、长度 1024/4096。默认 Wiki 路径为 `data_cache/wikitext103_bpe`，可用 `--wiki-dir` 指定。加 `--skip-eval` 可暂缓两项评估。稍后去掉该参数再次运行，入口复用训练结果并仅补缺失的评估。不要删除或改名既有实验目录。

## 3. 对同一步做配对干预

每组在第 180、260、340、360、380 步更新前保存快照。以 gamma 组第 380 步为例，目录中有第 379 步更新后的模型、Adam 和调度器，以及各 rank 第 380 步的真实微批次与 RNG。该快照用于单步回放。Phase 1 只归档了指标与文本日志，无法用这些文件恢复当时的 C-Exact 权重。

```bash
python scripts/run_v7_phase2.py --replay runs/v7_phase2/gamma/checkpoints/step_000380
python scripts/run_v7_phase2.py --replay runs/v7_phase2/feedback/checkpoints/step_000380
```

每次独立载入同一个模型和优化器。默认运行 clean、关闭 L3 n20、关闭 L3 n21、关闭 L7 n23、关闭 L7 n22。n21 和 n22 是同一旋转头中的相邻对照。层号从 1 起，块编号从 0 起。可用 `--masks 3:20 7:23 3:20,7:23` 追加联合干预，clean 自动纳入，已经完成的相同分支跳过。非有限训练步也可把训练组的 `failure/` 传给 `--replay`。仅加载可信的本地快照。

干预仅在回放时把指定投影输出的 γ 设为零，覆盖该微批所有 token，保留原始旋转和扫描核的精确求导。关闭某行反馈会切断该行对损失的梯度，已有 Adam 动量与权重衰减仍可更新该行。各分支的单步更新不会写回训练检查点。重建 DDP 时，浮点归约顺序可能略有变化。

查看 `runs/v7_phase2/paired/gamma_step_000380/summary.md` 和相应的 JSON，比较原始与关闭反馈时的 CE、裁剪前范数、目标块伴随峰值和层更新量。单步干预能检验局部敏感性，不能单独说明长期稳定性或原实验的 NaN 成因。

## 4. 诊断文件与解释

| 每个训练组的文件 | 含义 |
|---|---|
| `updates.jsonl` | 每个有效步的多卡平均 CE、参数组实际 LR、裁剪前 FP32/FP64 范数、各层真实更新量。微批次明细来自 rank 0。 |
| `metrics.rank*.jsonl` | 首步、每 20 步、快照步、末步、异常步的逐微批记录。L3 与 L7 各 24 个旋转块。 |
| `phase2_summary.json` | 最近报告步、状态、范围和有效吞吐。同步检查、诊断与快照有开销。 |
| `checkpoints/step_XXXXXX/` | `pre_step.pt`、各 `rank_*.pt` 和 `manifest.json`，用于单步回放。 |
| `base_latest.pt`、`phase2_progress.json` | 正常截停或完成后的可续训状态与摘要。 |
| `failure/` | 任意进程触发非有限值检查时保留的更新前证据。 |
| `eval_disjoint_id64.json`、`eval_zeroshot_wiki128.json` | 2200 步完成后的独立 PPL 评估。 |

- `layer_updates` 用更新前后的真实参数张量计算 ΔW 范数和 ΔW/W。分母为零时写 null。各投影项已包含在所属层总量中，绑定权重只计一次。
- `layers[].blocks[]` 中每个 n 单独统计 FTLE、伴随、γ、生成元谱范数及 κ。看 `at_adjoint` 和 `at_gamma` 可回到对应的样本与 token。全局最大 FTLE 可能来自另一条轨迹。
- `projection` 为更新前的无偏投影 W·h，另报 bias、权重行范数、输入范数与扫描实际使用的 γ。诊断投影使用 FP32 输入，低精度训练和回放干预都可能使两者不完全一致。
- `dC_max_trajectory` 与 `dq_max_trajectory` 限定到同一样本和块。即使在同一轨迹上，两个峰值之比也不能直接解释为单一输入梯度的增益。

只重新生成报告时运行 `python scripts/v7_phase2_report.py runs/v7_phase2`。对配对回放报告使用 `python scripts/v7_phase2_report.py runs/v7_phase2/paired/gamma_step_000380 --replay`。
