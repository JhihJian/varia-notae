---
title: GLM-5.3-Flash 模型结构解析：KDA 与 KPool-DSA 混合骨干、mHC 及原生多模态
date: 2026-12-17
tags: [llm-infra, glm-5.3-flash, architecture, kda, mla, moe]
---

`GLM-5.3-Flash`（模型类 `Glm5NextForConditionalGeneration`，`model_type: "glm5_next"`）是 Z.ai 发布的原生多模态 MoE 模型，总参数量约 `320 B`，单步激活参数量约 `18 B`，原生支持 `1,048,576`（1M）上下文窗口。

该模型没有采用单一的注意力范式，而是将 **Kimi Delta Attention（KDA）线性状态层** 与 **KPool-DSA / MLA 稀疏潜注意力层** 按固定周期混合，并结合 4 路流形约束超连接（mHC）与细粒度 MoE，以控制百万上下文下的 KV 显存基线（见图 1）。

![图 1：GLM-5.3-Flash (glm5_next) 45层混合注意力与多模态骨干](../../assets/glm-5-3-flash-architecture.svg)

## 1. 宏观配置与原生多模态前端

在 `glm5_next` 配置体系中，语言骨干与视觉塔通过嵌套配置统一管理（`text_config` 与 `vision_config`）：

| 组件 | 关键配置字段与取值 | 作用 |
| :--- | :--- | :--- |
| **文本主干** | `hidden_size = 4096`，`num_hidden_layers = 45`，`vocab_size = 154,880` | 承载语言表征与 1M 上下文推理 |
| **参数规模** | 总参约 `320 B`，激活约 `18 B` | 平衡大容量知识存储与低推理算力开销 |
| **视觉编码器** | `24-block` Vision Encoder + Patch Merger | 将图像与视频特征投影至 `4096` 维语言隐藏空间 |

## 2. 45 层混合注意力骨干：34 层 KDA + 11 层 KPool-DSA / MLA

`GLM-5.3-Flash` 的 45 层文本解码器采用 **`3 × KDA → 1 × KPool-DSA/MLA`** 的周期交错布局（末尾追加 1 层 KDA），其中稀疏潜注意力层的显式索引为 `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]`：

1. **34 层 KDA（Kimi Delta Attention，占 75.6%）**：采用基于 Delta 规则的线性/递归状态注意力。该类层不保存全量历史 KV Cache，而是维护固定大小的递归状态缓存，使绝大部分网络层的显存占用不再随上下文长度线性增长。
2. **11 层 KPool-DSA / MLA（占 24.4%）**：在周期末位保留全注意力层以保底长程精确检索。为控制这 11 层的 KV 占用与单步读取量，模型同时叠加了两重压缩：
   - **MLA（Multi-head Latent Attention）**：通过低秩潜向量压缩（`kv_lora_rank = 512`）显著缩小 KV Cache 存储体积。
   - **KPool-DSA（DeepSeek Sparse Attention）**：通过 4-token 池化索引机制对历史位置打分，将主注意力单步读取的 Token 预算封顶在 `2048` 个以内，避免长序列扫描退化。

## 3. 稠密前导层、细粒度 MoE 与 mHC 多流残差

### 3.1 前 3 层稠密 + 后 42 层 MoE

在 FFN 子层排布上，`GLM-5.3-Flash` 设置 `first_k_dense_replace = 3`：前 `3` 层采用标准稠密 FFN 以稳定浅层特征提取，其余 `42` 层全部采用细粒度 MoE（共 `288` 个路由专家，单 Token 激活 `top-8` 路由专家，并固定配属 `1` 个常驻共享专家）。

### 3.2 mHC（Manifold-Constrained Hyper-Connections）

为改善 320B 规模深层网络的梯度流与表征容量，模型将标准单流残差替换为 4 路并行残差流（`hc_mult = 4`），并在配置中显式指定流形约束参数（`hc_eps = 1e-6`，`hc_sinkhorn_iters = 20`），通过 20 步 Sinkhorn 迭代将残差流间的混合矩阵投影至双随机流形，避免多流累加引发数值发散。
