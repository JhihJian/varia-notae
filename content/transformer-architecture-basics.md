---
title: Transformer 基础结构解析：自注意力、残差连接与计算复杂度边界
date: 2026-12-17
tags: [llm-infra, transformer, architecture, attention]
---

在 Transformer（`arXiv:1706.03762`）提出之前，序列建模长期依赖循环神经网络（RNN/LSTM）。循环架构必须按时间步 $t = 1, 2, \dots, L$ 串行计算隐藏状态 $h_t$，无法在训练阶段沿序列维度并行，同时远距离依赖需要经过 $O(L)$ 次步长传递，导致长程梯度信号衰减。

Transformer 彻底移除了循环连接，以**自注意力机制（Self-Attention）**直接建立序列任意两个位置之间的 $O(1)$ 路径连接，并依靠位置编码、多头注意力、残差归一化与逐位置前馈网络构成可深度堆叠的基础模块。现代大语言模型普遍采用其中的 **Decoder-only** 变体（见图 1）。

![图 1：Decoder-only Transformer 单层前向结构与注意力机制](../../assets/transformer-architecture.svg)

## 1. 输入表征与位置信息注入

离散的 Token 序列首先通过词嵌入矩阵 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 映射为连续向量序列 $\mathbf{X} \in \mathbb{R}^{B \times L \times d}$，其中 $V$ 为词表大小，$B$ 为批大小，$L$ 为序列长度，$d$ 为模型隐藏维度。

由于自注意力运算本身对输入顺序具有置换不变性（Permutation Equivariance），模型必须显式注入位置信息：

- **绝对位置编码（Sinusoidal / Learnable）**：在原始 Transformer 中，将不同频率的正余弦位置向量直接加到词嵌入 $\mathbf{X}$ 上。
- **旋转位置编码（RoPE，`arXiv:2104.09864`）**：现代大模型普遍改为在注意力层的 Query 与 Key 向量上施加位置相关的复数旋转矩阵 $\mathbf{R}_{\Theta, m}$，使内积 $\langle \mathbf{R}_{\Theta, m}\mathbf{q}_m, \mathbf{R}_{\Theta, n}\mathbf{k}_n \rangle$ 仅依赖于相对位置差 $m - n$。

## 2. 核心双子层：多头注意力与前馈网络

每个 Transformer Block 由**注意力子层**与**前馈网络子层**串联组成，现代模型多采用 **Pre-Norm** 布局（先归一化再进入子层，最后相加残差），以提升深层网络的训练稳定性：

$$
\mathbf{X}' = \mathbf{X} + \mathrm{MHA}(\mathrm{Norm}(\mathbf{X})), \qquad \mathbf{Y} = \mathbf{X}' + \mathrm{FFN}(\mathrm{Norm}(\mathbf{X}'))
$$

### 2.1 缩放点积注意力与多头机制（MHA）

给定归一化后的输入 $\tilde{\mathbf{X}} \in \mathbb{R}^{L \times d}$，通过三组线性投影矩阵生成查询（Query）、键（Key）与值（Value）：

$$
\mathbf{Q} = \tilde{\mathbf{X}}\mathbf{W}_Q, \quad \mathbf{K} = \tilde{\mathbf{X}}\mathbf{W}_K, \quad \mathbf{V} = \tilde{\mathbf{X}}\mathbf{W}_V
$$

多头注意力将隐藏维 $d$ 均分为 $H$ 个独立的子空间（每头维度 $d_k = d / H$），分别计算缩放点积注意力后再拼接输出：

$$
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{Softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}
$$

- **缩放因子 $\frac{1}{\sqrt{d_k}}$**：当 $d_k$ 较大时，点积结果的方差随 $d_k$ 线性放大，除以 $\sqrt{d_k}$ 可避免输入落入 Softmax 梯度饱和区。
- **因果掩码（Causal Mask $\mathbf{M}$）**：在自回归文本生成任务中，将上三角区域（$j > i$）设为 $-\infty$，阻止位置 $i$ 提前看到未来位置的 Token。

### 2.2 逐位置前馈网络（FFN）

注意力层完成跨 Token 的信息聚合，而 FFN 对每个 Token 独立执行特征变换与非线性映射。原始 Transformer 采用两层线性变换加 ReLU：

$$
\mathrm{FFN}(\mathbf{x}) = \max(0, \mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2
$$

其中间隐藏维通常为 $d_{\text{ffn}} = 4d$。现代模型多将激活函数替换为无偏置的门控线性单元 **SwiGLU**（`arXiv:2002.05202`），将升维拆分为门控分支与值分支后逐元素相乘，再降维输出。

### 2.3 残差连接与归一化

残差连接为深层梯度提供直通路径，防止网络退化。归一化层在原始论文中为 LayerNorm（减均值、除标准差并做仿射变换）；现代推理架构普遍简化为 **RMSNorm**（`arXiv:1910.07467`），省略均值中心化步骤，仅按均方根缩放向量，在保持等效收敛性的同时减少访存与归约开销。

## 3. 架构演进与复杂度边界

- **Encoder-Decoder 与 Decoder-only**：原始 Transformer 包含双向编码器与交叉注意力解码器，面向机器翻译等序列到序列任务；现代通用大语言模型统一收敛为单栈 **Decoder-only** 结构，所有上下文均通过因果掩码下的自回归方式统一建模。
- **序列长度的二次计算上界**：在训练与推理 Prefill 阶段，自注意力需计算全序列 $\mathbf{Q}\mathbf{K}^\top \in \mathbb{R}^{L \times L}$，单层计算复杂度为 $O(L^2 d + L d^2)$。当上下文长度 $L$ 远大于隐藏维 $d$ 时，$O(L^2 d)$ 项成为算力主导。
- **自回归推理的 KV Cache 约束**：Decode 阶段每次仅生成 1 个新 Token。为避免重复计算历史位置的特征，推理引擎将每层的 $(\mathbf{K}, \mathbf{V})$ 缓存在显存中（KV Cache）。这使得单步计算降至 $O(L d)$，但也使每步解码必须搬运全部历史 KV 状态，成为后续 GQA、稀疏注意力与线性状态混合架构演进的直接动因。
