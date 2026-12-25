# Holonomy-LM V6 路线图与灵感备忘录（美学大收敛 × Atlas 世界模型启发）

> **当前执行纪律**：**343M `medium` × 2B-Token V5 实验正在 4×RTX 3090 上运行，务必先跑彻底、拿到完整 350M 实证数据后再动代码！**
> 本文档用于系统沉淀 V5.1 美学体检发现的 5 处待收敛补丁，以及研读 World Labs **Atlas** ([arXiv:2612.12474](https://arxiv.org/abs/2612.12474)) 获得的 4 大架构与世界模型级启发，防止遗忘，待 350M 验收后逐项攻坚。

---

## 一、V6 架构极简大收敛（目标：从 8.2/10 工程成型期 → 9.8/10 麦克斯韦级极简）

基于 [HOLONOMY_LM_V5_ARCHITECTURE_AND_LOSS.md](HOLONOMY_LM_V5_ARCHITECTURE_AND_LOSS.md) 的第一性原理美学体检，V6 核心任务是**做减法与数学统一**，消灭 V5.1 残留的 5 处"补丁感"：

1. **【P0 · 统一 SWA 外挂】Gauge-RoPE（规范不变相对和乐注意力）** ← *直接来自 Atlas `RICE` 启发！*
   - **现状痛点**：每 4 层插的 512 滑窗注意力（`CausalAttentionMixer`）目前仅使用普通 1D 位置 RoPE，在纯几何视角下像块"外挂保险"。
   - **V6 解法**：借鉴 Atlas 的 **RICE（Rigid Invariant Camera Encoding）**——不依赖绝对坐标，而是把上游规范记忆层累积的局部四元数标架 $Q_t^{L/R}$ 直接绑定到每个 Token 上，在 SWA 层中用局部标架变换 $q_i, k_j$：
     $$\langle \mathcal{T}(Q_i)^{-1} q_i,\; \mathcal{T}(Q_j)^{-1} k_j \rangle = q_i^\top \,\mathcal{T}\big(Q_i Q_j^{-1}\big)\, k_j$$
   - **物理意义**：任意两词的注意力打分不仅编码了相对位置距离，还**直接编码了它们之间经历的相对和乐群变换**（嵌套括号层级、否定反转次数、变量作用域切换），把局域 SWA 彻底融进统一规范场几何！
   - **同步消融**：在 350M 验证后测试纯规范无注意力版（`holonomy_pure`）扩容键维 $d_k = 32$ 能否单靠纯 $O(T)$ 追平混合版。

2. **【P0 · 统一两套 TTT】V5.2 动量元塑性（阻尼哈密顿流 Meta-Curvature-TTT）**
   - **现状痛点**：V4.7 Adam 版持续 16 块 OOD 最强（WikiText `45.26`、DSL `1.26`）但占 3× 快权重显存且 ID 略漂；V5.1 零动量纯元塑性版拿下了 ID `L8192 = 34.19` 全历史 #1、C6 恢复 `11.15` #1、未见 DSL 代码生成 `4/6` #1 且零漂移零 Adam 显存，但因缺少跨块一阶动量积累，在持续长 OOD 流上（WikiText `48.44`）比 Adam 慢半拍。
   - **V6 解法**：在 V5.1 的 `MetaGaugePlasticity` 里仅新增 **1 个可学标量动量 $\beta_m(\phi) \in (0, 0.9)$**（或按 4 物理角色各学 1 个 $\beta_r(\phi)$），把快权重演化写成规范流形上的**阻尼二阶动量流**；同时把 **Friston 噪声免疫护盾阈值**（当前硬写 `0.60 * log(V)`、陡度 `2.5`）做成 **2 个可微标量**并入元控制器端到端学出。
   - **目标**：一套公式、几乎零额外显存，同时通吃 **ID 零漂移 #1 + 持续长 OOD #1 + 抗污染 #1 + 未见代码生成 #1**，彻底淘汰手调的 V4.7 Adam TTT 引擎！

3. **【P1 · 门控瘦身】`NonAbelianGaugeMixer` 4 外挂严格消融**
   - 对 `short_conv`、`macro_gate_proj`、`fb_norm/fb_weight`、`fiber_router` 在 350M 尺度做一次干净的逐项减法消融，果断删掉收益微弱的组件，保持核心算子极度清爽。

4. **【P1 · 消灭魔数】用统一自由能变分原理替代经验防塌缩常数**
   - 审视并替换 $\mathcal{L}_{\text{Wilson}}$ 中的 `0.9 / 0.1`、$\mathcal{L}_{\text{ponder}}$ 中的目标均值 `0.65`、以及思考门中的 `1.5 * tanh(·/1.5)` 和 `+ 0.8` 护栏，使其尽量从统一的最小自由能 / 变分信息瓶颈原理自然导出。

---

## 二、来自 World Labs Atlas ([arXiv:2612.12474](https://arxiv.org/abs/2612.12474)) 的 4 大前瞻启发

| 编号 | Atlas 原论文机制 | 对 Holonomy-LM V6 / 下一代 AGI 底座的具体启发 | 优先级 / 阶段 |
| :---: | :--- | :--- | :---: |
| **1** | **RICE（局部 $\mathrm{SE}(3)$ 标架相对变换注意力）** | 外部强力印证「抛弃绝对全局坐标、用局部李群标架做规范不变相对交互」是 OOD 外推的唯一正解；直接催生 V6 **Gauge-RoPE / 相对和乐 SWA** | **V6 立刻落地** |
| **2** | **Hierarchical Rollout（先稀疏关键帧骨架，再并行填细节）** | 升级我们的 **MERA 金字塔（16/64/128）**：从"自底向上被动报警器"进化为**自顶向下（Top-Down）主动隐骨架规划器**——让中央 `Core^K` 先在粗尺度立住段落/推理骨架锚点，再指导细粒度 Token 生成，压制长程自回归漂移 | **V6 重点探索** |
| **3** | **重建↔生成连续谱 + Double-Sequence + Scale Anchors** | 印证我们 V4.7「保留 100% 无损锚点 `e`、严禁污染原始条件」的铁律；启发我们在语言里显式打通**高约束精确检索（Static Fiber 主导）↔ 低约束开放推演生成（Holonomy Fiber + 深 $K$ 主导）**的连续约束谱训练 | **V6 训练范式** |
| **4** | **Atlas 死穴：460K KV Cache 显存墙 + 3D 回环闭合（Loop Closure）累积漂移** | **Holonomy 降维打击多模态 3D 世界模型的历史级机会！** 相机绕圈回原点严丝合缝 $\iff$ **闭合路径和乐 $= I$ $\iff$ 威尔逊环曲率 $\kappa = 0$**！将双四元数 $\mathrm{Spin}(4)$ 推广为**对偶四元数（Dual Quaternions $\cong \mathrm{SE}(3)$）**，直接复用 V5 四元数直算 Triton 核，打造**恒定 $O(1)$ 显存 + 内生回环闭合曲率监督的统一语言/代码/3D 物理世界模型底座** | **V7 / 多模态世界模型** |

---

## 三、当前里程碑进度追踪

- [x] **V1–V4.7（135M × 600M tokens）**：非阿贝尔 $O(16)$ 双纤维 + MERA 曲率金字塔 + 对称 `5–2×K–5` 不可绕过递归核心，全长度 Base PPL / SFT / Zero-CoT $K=1\to 6$ / 5-Way Arena / MERA 异常雷达全部拿第一。
- [x] **V5 Pillar A（算子突破）**：四元数直算零矩阵 Triton 核实测提速 **2.11×**，仅比 DeltaNet 慢 18%–31%，零 `R`/`dR` HBM 显存，精确度 `1.43e-06`。
- [x] **V5.1 Pillar B（活流形验证）**：零漂移纯元塑性 `Meta-Curvature-TTT`（229 元参数，0 Adam 显存），拿下 `L8192 = 34.19` 全历史 #1、C6 抗污染恢复 `11.15` #1、未见 DSL 代码生成 `4/6` #1，且元梯度主动拉高 `w_wilson` (`0.050→0.057`) 并把 `gauge_connection` 学成最可塑角色。
- [ ] **【进行中】343M `medium` × 2B-Token V5 规模化决战**：完整跑完 Base + SFT + Showcase + V5.1 Meta-TTT + Curvature-TTT + Arena，拿到 350M 尺度硬核 scaling 实证！
- [ ] **【下一阶段】Holonomy-LM V6 极简大收敛**：合并实施本备忘录「一、二」中的 Gauge-RoPE、动量 Meta-TTT、Top-Down MERA 骨架与门控瘦身。
