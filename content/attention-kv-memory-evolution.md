---
title: 注意力机制的内存演进：从 MHA 痛点到 GQA、稀疏索引与 GDN 混合架构
date: 2026-12-17
tags: [llm-infra, attention, kv-cache, gqa, gdn, qsa]
---

在自回归大语言模型推理中，注意力机制的 KV Cache 是制约上下文长度与服务并发上限的核心瓶颈。标准 Transformer 采用的多头注意力（MHA）要求每个 Query 头配备独立的 Key 与 Value 头（$H_{kv} = H_q$），在长上下文与高并发下同时触发显存容量与 HBM 带宽双重受限。

围绕降低 KV Cache 占用与单步访存量，模型架构沿着**头共享压缩、稀疏预算封顶、定长状态压缩**三条路径持续演进，并在 `Qwen3`、`DeepSeek-V3.2-Exp` 与 `Qwen4-35B-A3B` 等模型中落地为不同的组合结构（见图 1）。

![图 1：从标准 MHA 痛点出发的三条注意力演进路径](../../assets/attention-memory-evolution.svg)

## 1. 痛点根源：标准 MHA 的显存与带宽双瓶颈

在标准 MHA 中，单个 Token 在全网 $L_{\text{attn}}$ 个注意力层产生的 KV Cache 字节数为：

$$
\mathrm{Bytes}_{\text{kv/tok}} = 2 \cdot L_{\text{attn}} \cdot H_{kv} \cdot d_{\text{head}} \cdot b_{\text{kv}}
$$

其中 $b_{\text{kv}}$ 为 KV 精度字节数（例如 `BF16` 为 `2` 字节）。该公式在推理期直接导出两重限制：

1. **显存容量随 $C \times L$ 线性膨胀**：在途并发数 $C$ 与平均上下文长度 $L$ 的乘积直接决定 KV Cache 总占用，挤压推理引擎的可调度并发上限 $C_{\text{kv}}$。
2. **Decode 阶段强访存受限**：生成每 1 个新 Token 时，注意力层必须把当前请求全部历史 KV Cache 从 HBM 搬运至片上缓存，而每个 KV 元素仅参与 1 次点积与 1 次加权和，算术强度极低，导致 TPOT 延迟随上下文线性恶化。

## 2. 路径一：KV 头共享压缩（MQA → GQA）

最早的工程压缩方案直接削减 Key/Value 头数 $H_{kv}$：

- **MQA（Multi-Query Attention）**：所有 $H_q$ 个 Query 头共享 1 组 KV 头（$H_{kv} = 1$），将 KV 显存与单步搬运量压缩为 MHA 的 $1 / H_q$，但单组 KV 在复杂语义任务上的表征能力容易受损。
- **GQA（Grouped-Query Attention，`arXiv:2305.13245`）**：将 $H_q$ 个 Query 头划分为 $H_{kv}$ 个分组，每组 $r = H_q / H_{kv}$ 个 Q 头共享 1 组 KV 头。以 `Qwen3-32B-Dense`（`64:8`）与 `Qwen4-35B-A3B` 的 QSA 层（`16:2`）为例，两者均采用 `8:1` 分组，直接将 KV 显存与 Decode 搬运量压缩为 MHA 的 **1/8**（节省 `87.5%`）。在硬件执行时，1 份 KV 读入片上缓存后广播给组内 8 个 Q 头复用，同步提升了算术强度。

## 3. 路径二：稀疏筛选与预算封顶（DSA / QSA Sparse Indexer）

GQA 仅按固定倍率缩小 KV 规模，单步读取量与计算量仍随上下文长度 $L$ 线性增长，在 128K 至 1M 上下文中依然过高。为此，`DeepSeek-V3.2-Exp`（DeepSeek Sparse Attention, DSA）与 `Qwen4-35B-A3B`（QSA）在主注意力前引入无 Value 的轻量级 **Sparse Indexer**。

其核心机制分为两阶段：

1. **压缩索引打分与 Top-$K$ 筛选**：历史索引 Key 按时间压缩比 $C_{\text{idx}}$（`Qwen4` 中为 `4×`）压缩为 Group Key 存入索引缓存（无 V）。计算当前查询位置 $t$ 与各压缩组 $s \in [1, \lceil L / C_{\text{idx}} \rceil]$ 的非负相关性并筛选预算上限为 $B_{\text{idx}}$（如 `2048` 个原始 token）的索引子集 $\mathcal{I}_t$：
   $$
   I_{t,s} = \sum_{h=1}^{H_I} w_{t,h} \cdot \mathrm{ReLU}\!\left(\mathbf{q}_{I,t,h}^\top \mathbf{k}_{I,s}\right), \qquad \mathcal{I}_t = \mathrm{TopK}_{B_{\text{idx}}}\!\left(\{I_{t,s}\}\right)
   $$
2. **主注意力预算封顶**：主注意力仅从 Paged KV Cache 拉取 $\mathcal{I}_t$ 对应的 $L_{\text{eff}} = \min(L, B_{\text{idx}})$ 个 token 的完整 KV 完成计算，使主注意力计算量锁死在 $4 H_q d_{\text{head}} \min(L, B_{\text{idx}})$，在 $L > B_{\text{idx}}$ 后退化为 $O(1)$ 常数项，仅剩轻量的 $4\times$ 压缩索引扫描随 $L$ 线性增长。

## 4. 路径三：定长状态压缩与混合骨干（Linear Attention / GDN）

要彻底消除随 $L$ 增长的 KV Cache，必须放弃保存全量历史 token，改为将历史信息压缩进固定维度的递归状态矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$。

早期线性注意力通过直接累加外积（$\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$）更新状态，容易因相同或相近键反复写入而发生记忆饱和。**Gated DeltaNet（GDN，`arXiv:2412.06464`）** 将数据依赖遗忘门 $\alpha_t \in (0,1)$ 与 Delta Rule 覆写门 $\beta_t \in (0,1)$ 结合：

$$
\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + \beta_t \left(\mathbf{v}_t - \alpha_t \mathbf{S}_{t-1} \mathbf{k}_t\right) \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathrm{RMSNorm}\!\left(\mathbf{S}_t \mathbf{q}_t\right) \odot \mathrm{SiLU}(\mathbf{z}_t)
$$

在写入新值前，先用当前键 $\mathbf{k}_t$ 从衰减后的旧状态 $\alpha_t \mathbf{S}_{t-1}$ 中读出旧值，仅将差值写回对应子空间，实现可控遗忘与精准覆写。

由于纯线性状态在长程精确召回上仍存在压缩信息损耗，现代长上下文模型往往采用**混合骨干（Hybrid Backbone）**。例如 `Qwen4-35B-A3B` 以 `10 × (3×GDN → 1×QSA)` 的 `3:1` 比例堆叠：75% 的 GDN 层（30 层）负责 $O(L)$ 长程压缩记忆，每请求固定占用 `60 MiB` `fp32` State；25% 的 QSA 层（10 层）结合 GQA 与 Sparse Indexer 保底全局精确检索。

## 5. 结构对比与工程取舍

| 结构方案 | 状态 / KV 显存复杂度 | 单步计算与读取封顶 | 代表模型 | 工程代价与约束 |
| :--- | :--- | :--- | :--- | :--- |
| **MHA** | $O(L)$，全量 $H_q$ 头 | $O(L)$，全量读取 | 早期 Transformer | 显存与 Decode 带宽均随 $L$ 线性恶化 |
| **GQA** | $O(L)$，缩减至 $H_{kv}/H_q$ | $O(L)$，按组缩减 | `Qwen3-32B-Dense`（`8:1`） | 仅常数倍缩减，百万上下文下仍线性膨胀 |
| **Sparse Indexer (DSA / QSA)** | 主 KV 仍为 $O(L)$，索引为 $O(L/C_{\text{idx}})$ | 主注意力封顶 $O(\min(L, B_{\text{idx}}))$ | `DeepSeek-V3.2-Exp`、`Qwen4` QSA 层 | 静态显存未减少，主要削减动态读取与计算；依赖离散分页拉取 |
| **GDN + QSA 混合** | 75% 层为 $O(1)$ 固定状态，25% 层为 $O(L)$ | 主体 $O(1)$ 递推，25% 层封顶 | `Qwen4-35B-A3B`（`3:1`） | 低并发 Decode 需每步固定读写 `60 MiB` State，引擎需同时管理两套状态生命周期 |
