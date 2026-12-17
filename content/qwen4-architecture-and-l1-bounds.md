---
title: Qwen4-35B-A3B 模型结构解析：3:1 混合注意力、多流残差与 L1 计算边界
date: 2026-12-17
tags: [llm-infra, qwen4, architecture, gdn, moe]
---

在长上下文（最高 1M）与高并发推理场景下，传统稠密全注意力模型面临两个刚性瓶颈：KV Cache 显存与解码搬运量随上下文长度线性增长，且全参数激活导致单步访存带宽吃紧。

`Qwen4-35B-A3B`（模型类 `Qwen4ExpForConditionalGeneration`）通过组合五项子系统给出了一种面向长序列与稀疏激活的解法：以 **30 层 GDN 线性注意力 + 10 层 QSA 稀疏全注意力** 构成 3:1 周期骨干，叠加 **4 路 Hyper-Connections 残差**、浅层 **Engram 条件记忆** 与全层 **256 选 8 细粒度 MoE**（见图 1）。

![图 1：Qwen4-35B-A3B 10×(3×GDN → 1×QSA) 混合架构与多流残差](../../assets/qwen4-architecture.svg)

## 1. 宏观拓扑与参数对账

依据 `ursi-ai-infra` 中对 `/model/config.json` 与 `ModelSpec` 的核对，模型主干共 `40` 层（`hidden_size = 2048`，Untied 词表 `vocab_size = 248,320`），按 `10 × (3×GDN → 1×QSA)` 周期排布。主干总参约 `34.49 B`（不含约 `20 B` 的浅层 Engram PLE 查表权重与约 `2 B` 的 MTP 头），单步文本推理激活主干权重约 `2.77 B`（计入 Indexer、Conv1d、Norm 与 Hyper-Connections 路由后约 `3.0 B`）：

| 模块 | 层数 / 关键配置 | 总参数量 | 单步激活参数 |
| :--- | :--- | :--- | :--- |
| **Embedding + LM Head** | Untied，$V = 248,320, d_{\text{model}} = 2048$ | `1.017 B` | `0.509 B`（仅 LM Head GEMM） |
| **GDN 线性注意力** | `30` 层，$H_k=16, H_v=32, d=128$ | `0.923 B` | `0.923 B` |
| **QSA 全注意力** | `10` 层，GQA `16:2`，$d_{\text{head}}=256$ | `0.189 B` | `0.189 B` |
| **细粒度 MoE + 共享专家** | `40` 层，`256` 选 `8` + `1` 共享，$d_{\text{ffn}}=512$ | `32.359 B` | `1.153 B`（激活率 `3.56%`） |
| **主干合计** | `40` 层混合骨干 | **`34.49 B`** | **`2.77 B`**（全计入约 `~3.0 B`） |

## 2. 注意力骨干：3:1 混合结构与长上下文封顶

### 2.1 GDN（Gated DeltaNet，30 层）

每 4 层的前 3 层采用 GDN 线性注意力，承担 $O(L)$ 线性复杂度的长程压缩记忆。传统累加式线性注意力（$S_t = S_{t-1} + v_t k_t^\top$）易发生新旧记忆混叠，GDN 引入门控遗忘因子 $\alpha_t$ 与 Delta Rule 纠错系数 $\beta_t$（`arXiv:2412.06464`）：

$$
S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top = \alpha_t S_{t-1} + \beta_t (v_t - \alpha_t S_{t-1} k_t) k_t^\top
$$

$$
o_t = \sigma(g_t) \odot \mathrm{RMSNorm}(S_t q_t)
$$

写入前先用当前键 $k_t$ 检索历史状态 $S_{t-1} k_t$，再将差值 $(v_t - \alpha_t S_{t-1} k_t)$ 写回，避免同一键反复写入造成数值污染。在 `vllm-ascend` 实现中，每请求每层维护固定形状 `[32, 128, 128]` 的 `fp32` SSM State（单层 `2 MiB`），30 层合计固定占用 **`60 MiB/请求`**，不随上下文长度膨胀。

### 2.2 QSA（GQA + Partial MRoPE + Sparse Indexer，10 层）

每 4 层的第 4 层为 QSA 全注意力，负责精确的全局信息检索。基础结构采用 `8:1` 分组查询注意力（`16` 个 Query 头共享 `2` 个 KV 头，$d_{\text{head}} = 256$），位置编码采用 `partial_rotary_factor = 0.25` 的 Partial MRoPE（仅对 256 维中的 64 维旋转）。

为支撑 1M 上下文并限制主注意力计算量，QSA 在主注意力之前挂载轻量级 **Sparse Indexer**（`4` 个 Query 头共享 `1` 个 `128` 维 KV 头，只有 Q/K 而无 V）：

1. 历史索引 Key 按 `4×` 压缩（每 4 个 token 压缩为 1 个 128 维 Group Key）。
2. 解码或 Prefill 时先由 Indexer 对压缩索引打分，筛选预算封顶为 `budget = 2048` 个原始 token（对应最多 512 个压缩组）。
3. 主注意力随后只从 Paged KV Cache 中拉取被选中的 `<= 2048` 个 token 计算完整 256 维注意力，将主注意力算力上限锁死在 `<= 16.8M FLOPs/token/层`。

## 3. 多流残差、条件记忆与细粒度 MoE

1. **Hyper-Connections 多流残差（`hc = 4`）**：将单流残差扩展为 4 条并行流 $\mathbf{X}_\ell \in \mathbb{R}^{4 \times 2048}$。子层前经行向量 $\mathbf{H}_{\text{pre}}^{(\ell)} \in \mathbb{R}^{1 \times 4}$ 聚合为单流输入；子层计算后经列向量 $\mathbf{H}_{\text{post}}^{(\ell)} \in \mathbb{R}^{4 \times 1}$ 分发，并与 $\mathbf{H}_{\text{res}}^{(\ell)} \in \mathbb{R}^{4 \times 4}$ 完成流间混合。该设计缓解了深层表征坍缩，但带来了约 $3.5\times \sim 4.7\times$ 的残差读写带宽放大。
2. **Engram 条件记忆（N-gram PLE）**：在浅层（`ple_layers = 1`）按 $N = 3$ 元词后缀（2-gram 与 3-gram）经 Tokenizer 压缩与乘法-异或哈希完成确定性 $O(1)$ 查表，并经上下文门控融合进残差流。静态表规模约 `20 B`，工程上支持 `cpu_offload`，且不随序列长度增加动态计算量。
3. **细粒度 MoE + 共享专家（40 层 SwiGLU）**：每层包含 `256` 个细粒度路由专家（每次激活 `top_k = 8`，单专家中间维 `512`）与 `1` 个常驻共享专家（中间维 `512`）。路由与共享专家合计贡献了全网 `93.8%` 的总参数量（`32.359 B`），但单步仅激活 `1.153 B`。

## 4. L1 计算与访存边界

从 `ursi-ai-infra` 的 Roofline 与 L1 数学模型出发，该架构的硬件执行呈现两阶段差异：

- **Prefill 阶段**：GDN 与 MoE 计算量随输入长度 $L$ 呈 $O(L)$ 线性增长；QSA 主注意力在 $L > 2048$ 后被 Sparse Indexer 截断为 $O(1)$ 常数项，仅剩轻量级 $4\times$ 压缩 Indexer 扫描呈 $O(L/4)$ 线性增长。
- **Decode 阶段**：单请求每步除读取约 `3.0 B` 激活权重外，还需完整读写 `60 MiB`（`120 MiB` 读写）GDN State 及封顶 `2048` 个 token 的 QSA KV Cache，呈典型的**权重与状态双瓶颈访存受限**。其中，大词表 LM Head（`[2048, 248320]`）在 $M = 1$ 时算术强度 $\mathrm{AI} \approx 1.0\text{ FLOP/B}$；而当开启 `MTP = 3`（单步同时验证 4 个 token）时，Sparse Indexer 的 4 个 Query 头构成 `[16, 128] @ [128, N_g]` 的小矩阵乘法，可将 1 次历史索引缓存的 HBM 读取分摊到 16 个查询上，缓解 Decode 访存瓶颈。
