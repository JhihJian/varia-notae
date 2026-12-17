---
title: DeepSeek-V4 模型结构解析：CSA/HCA 混合稀疏注意力、mHC 与 Engram 记忆
date: 2026-12-17
tags: [llm-infra, deepseek-v4, architecture, sparse-attention, moe]
---

在原生支持 1M（`1,048,576`）上下文与万亿级稀疏扩展的约束下，单纯依靠 DeepSeek-V3 的纯多头潜注意力（MLA）仍面临长序列计算二次膨胀与超大规模深层残差训练不稳定的双重压力。

基于公开技术资料与模型配置（`DeepseekV4ForCausalLM` / `model_type: "deepseek_v4"`），`DeepSeek-V4` 系列（涵盖 `DeepSeek-V4-Pro` 与 `DeepSeek-V4-Flash` 两个主力变体）在延续 MLA 低秩压缩底座的同时，引入了 **CSA/HCA 交替混合稀疏注意力、流形约束超连接（mHC）、Engram 条件记忆** 与 **FP4/FP8 原生混合精度 MoE**（见图 1）。

![图 1：DeepSeek-V4 混合稀疏注意力、mHC 与 Engram 架构](../../assets/deepseek-v4-architecture.svg)

## 1. 宏观规模与定位差异

`DeepSeek-V4` 面向不同算力预算提供两档稀疏参数规模，均原生支持 `1,048,576` 上下文窗口（词表规模 `129,280`）：

- **DeepSeek-V4-Pro**：总参数量约 `1.6 T`，单步激活参数量约 `49 B`，面向高复杂推理与超大规模集群部署。
- **DeepSeek-V4-Flash**：总参数量约 `284 B`，单步激活参数量约 `13 B`，面向高吞吐低延迟推理服务。

## 2. 混合稀疏注意力：MLA 底座与 CSA / HCA 交替

为消除百万上下文下的注意力算力爆炸，`DeepSeek-V4` 在延续 MLA 共享 KV 潜空间压缩与局部旋转位置编码（Partial RoPE）的基础上，将标准全注意力替换为**交错混合稀疏注意力**：

1. **引导层（Bootstrap Layers）**：网络起始若干层采用滑动窗口注意力处理局部邻域上下文。
2. **CSA（Compressed Sparse Attention）**：使用低压缩率池化（$m = 4$）构建重叠窗口，并前置 **Lightning Indexer**（DeepSeek Sparse Attention 的演化索引器）。索引器先对压缩池打分并动态选取 Top-$k$ 关键块，主注意力仅对选中块执行精确计算。
3. **HCA（Heavily Compressed Attention）**：与 CSA 交替排布，采用高压缩率池化（$m' = 128$）的非重叠窗口。由于池化后条目数量已大幅缩减，HCA 无需经过索引器筛选，所有高压缩条目直接参与全局注意力聚合。

通过 `CSA`（细粒度动态稀疏检索）与 `HCA`（极高压缩率全局概览）交替，模型在 1M 长度下同时保留了局部细节召回与全局语境感知，同时避免了全序列二次计算开销。

## 3. mHC 流形约束超连接与 Engram 条件记忆

### 3.1 mHC（Manifold-Constrained Hyper-Connections）

传统 Hyper-Connections 将单条残差流扩展为多路并行流以缓解深层表征坍缩，但在万亿级参数规模下，不受约束的流间混合矩阵容易引发梯度爆炸或信号发散。`DeepSeek-V4` 采用 **mHC**，通过 Sinkhorn 迭代算法将残差流间的混合矩阵约束至双随机流形（Birkhoff 多面体），保证多流残差信号在深层前向与反向传播中的范数稳定。

### 3.2 Engram 条件记忆模块

对于高频静态实体、词组搭配与常规知识，`DeepSeek-V4` 引入 **Engram** 条件记忆模块，通过确定性 $O(1)$ 哈希查表将静态 Token 序列映射至独立记忆槽位。该机制把静态事实回忆从动态计算中剥离，使稀疏 MoE 层的算力集中用于逻辑推理与上下文规划。

## 4. 细粒度 MoE 与原生混合精度量化

在 FFN 层，`DeepSeek-V4` 延续细粒度多专家路由设计（典型配置包含 `384+` 路由专家、单 Token 激活 `top-6` 专家并配属 `1` 个常驻共享专家）。

针对推理部署的访存瓶颈，`quantization_config` 原生支持分层混合精度：将参数量占比最高的 MoE 专家权重压缩至 **FP4 / NVFP4**（大幅降低 Decode 阶段的权重读取带宽），而将对数值敏感的注意力层与稠密投影保持在 **FP8** 精度，在极低量化损耗下换取吞吐提升。
