---
title: NM22 Qwen4-35B-A3B 启动参数调优：机制推导与实测边界
date: 2026-12-17
tags: [llm-infra, vllm-ascend, qwen4, tuning, nm22]
---

在 NM22 节点（`8 × Ascend 910B4 64 GiB HBM`）上部署 `Qwen4-35B-A3B-w4a8`（推理镜像 `quay.io/ascend/vllm-ascend:qwen4-35b-a3b`，路由镜像 `vllm/vllm-router:v0.1.17`）的过程中，启动配置经历了从 `DP8 + EP` 基线（`PRAC-001`）到 `8 × 独立 TP1` 拓扑重构（`PRAC-005`），再到 `opt_v1` 参数调优（`run_id=48`）的三阶段演进（见图 1）。本文逐项拆解各调优参数的含义、机制推导与预期收益，并严格限定流量特征给出实测提升；缺乏单变量对照或流量口径未对齐的项明确留空。

![图 1：NM22 Qwen4-35B-A3B 三阶段部署拓扑与调优参数作用面](../../assets/nm22-qwen4-tuning-evolution.svg)

## 1. 并行拓扑与跨卡通信参数

### 1.1 `--tensor-parallel-size 1`（移除 `DP=8` 与 `--enable-expert-parallel`）

- **参数含义**：取消 vLLM 引擎内部的 `--data-parallel-size 8`、`--data-parallel-size-local 8`、`--data-parallel-multi-port-external-lb`、`--data-parallel-supervisor-port 18020` 与 `--enable-expert-parallel`（EP），将 8 张 NPU 拆分为 8 个完全独立的单卡 `TP1` 实例（监听 `18011` 至 `18018`），仅由外置 `vllm-router`（`4000` 端口）做请求分发。
- **机制推导与预期提升**：`Qwen4-35B-A3B-w4a8` 单卡权重占用约 `22.01 GiB`（开启 Engram CPU 卸载后），单卡 `64 GiB` HBM 可独立容纳整套权重与约 `29.48 GiB` KV Cache。在 `DP8 + EP` 模式下，每层 256 选 8 MoE 均需执行跨 8 卡 All-to-All 专家通信与 DP 步调同步，任意卡处理长 Prefill 都会阻塞其余卡的 Decode 步（木桶效应）。改为 `8 × 独立 TP1` 后，单卡内部闭环前向计算，消除跨卡同步与集合通信开销，预期同时降低单流延迟并大幅抬升整机聚合吞吐；代价是单卡 KV 容量不再跨卡聚合，最大上下文受限于单卡显存（`≤ 128K`）。
- **实测性能提升**：
  - **受控 `8K/512` 冷缓存 QPS 爬坡**（`bench-limit`，`ISL=8192, OSL=512, P/O=16:1, hit_ratio=0%, MTP=on`）：`8 × TP1`（`PRAC-005`）对比原 `DP8 + EP`（`PRAC-003`），`TTFT P50` 从 `4.3 s` 降至 `1.06 s`（降幅 `75%`），`TPOT P50` 从 `81 ms` 降至 `15.3 ~ 16.5 ms`（降幅 `80%`），整机峰值 `OutTok/s` 从 `1000.09 tok/s` 升至 `2926.31 tok/s`（`2.93×`）。
  - **同算力 8 卡拓扑公平对照**（`PRAC-007`）：在 `bench-limit`（`8K/512, MTP=on`）下，`TP1×DP8` 峰值为 `2926.31 tok/s`（`365.79 tok/s/卡`），`TP2+EP×DP4` 为 `1484.82 tok/s`（`185.60 tok/s/卡`），`TP1×DP8` 为 `1.97×`。在 `aiperf 0.14.0`（`8K/512, hit_ratio=0%`）下，`C8` 并发窗口输出 `494.41 vs 422.11 tok/s`（`+17.1%`），`C64` 并发窗口输出 `1865.48 vs 1192.30 tok/s`（`+56.5%`）。

### 1.2 `--additional-config` 中的多卡通信开关清理

- **参数含义**：从 `TP1` 实例中移除 `enable_fused_mc2`、`enable_flashcomm1` 与 `multistream_overlap_shared_expert`（以及仅在 `TP2+EP` 文章配置中使用的 `enable_shared_expert_dp`）。
- **机制推导与预期提升**：上述开关分别用于 Ascend 多卡 MC2 通信融合、FlashComm1 通信切分与 EP 共享专家多流重叠。单卡 `TP1` 无跨卡通信需求，清理后可避免无效的控制流分支与额外流同步。
- **实测性能提升**：未做单变量剥离测试，留空。

## 2. 调度并发、批预算与显存参数

| 参数 | Stage 0 (`DP8+EP`) | Stage 1 (`tp1x8`) | Stage 2 (`opt_v1`) |
| :--- | :---: | :---: | :---: |
| `--max-model-len` | `65536` | `131072` | `131072` |
| `--max-num-seqs` | `16` | `32` | `64` |
| `--max-num-batched-tokens` | `4096` | `8192` | `16384` |
| `--gpu-memory-utilization` | `0.93` | `0.90` | `0.95` |

### 2.1 `--max-model-len`（`65536` → `131072`）

- **参数含义**：单请求允许的最大总 Token 长度（Prompt 与 Completion 之和）。
- **机制推导与预期提升**：由于 Qwen4 采用 `30` 层 GDN（固定每请求 `60 MiB` fp32 状态）与 `10` 层 QSA 混合结构，KV 显存随长度增速远低于纯全注意力模型。单卡 `29.48 GiB` 可用 KV 空间足以容纳 `128K` 上下文，满足长程多轮 Agent 轨迹需求，避免超长会话被截断。
- **实测性能提升**：完成功能容量边界扩展（`64K` → `128K`）；同负载下的吞吐影响未作单变量测试，留空。（注：已知缺陷边界为 `131070` token 长上下文叠加 `MTP=3` 曾触发 `aivec error 507035`。）

### 2.2 `--max-num-seqs`（`16` → `32` → `64`）

- **参数含义**：单卡单步 Decode 迭代允许同时调度的最大并发请求数（8 卡整机并发上限对应 `128` → `256` → `512`）。
- **机制推导与预期提升**：`Qwen4-35B-A3B` 单步激活主干权重约 `2.77 B`（全计入约 `~3.0 B`），Decode 阶段处于访存带宽受限（Memory-bound）区间。增大 `max-num-seqs` 直接扩大连续批处理的 Batch Size，将一次权重读取摊薄到更多序列上，预期线性抬升单卡峰值输出吞吐；若超过计算拐点或 KV 容量，则会导致单流 TPOT 上升或触发抢占。
- **实测性能提升**：Stage 1 将上限扩至 `32` 后（与取消 DP/EP 协同生效），`8K/512` 下整机吞吐提升至 `2926.31 tok/s`；Stage 2（`opt_v1`）扩至 `64` 时与批预算、显存、NUMA 与路由参数同步上线，单参数独立净收益留空。

### 2.3 `--max-num-batched-tokens`（`4096` → `8192` → `16384`）

- **参数含义**：单次调度迭代允许合批处理的 Token 数量上限（含 Chunked Prefill 切片与当前步 Decode Token）。
- **机制推导与预期提升**：在 `8K` 至 `32K` 长输入场景下，更大的批预算允许单步或更少步数消化完整 Prefill 块，减少长请求拆分带来的队列滞留，预期在高并发混合负载下压低 `TTFT P95/P99`；代价是单步激活值显存峰值增加，且大块 Prefill 会短暂抬高同批 Decode 步的 `TPOT P95`。
- **实测性能提升**：随 `opt_v1` 组合变更上线，单参数独立净收益留空。

### 2.4 `--gpu-memory-utilization`（`0.93` → `0.90` → `0.95`）

- **参数含义**：vLLM 进程允许预占的 NPU HBM 显存比例上限（`64 GiB` 卡上 `0.90` 对应 `57.6 GiB`，`0.95` 对应 `60.8 GiB`）。
- **机制推导与预期提升**：Stage 1 下调至 `0.90` 是为了给 `128K` 上下文激活峰值与图编译预留余量；`opt_v1` 在确认激活安全边界后上调至 `0.95`，释放约 `3.2 GiB` HBM 并入 KV Cache 块池，用以承接 `--max-num-seqs 64` 下的并发 KV 需求与更大规模前缀缓存，避免请求抢占（Preemption）。
- **实测性能提升**：`opt_v1`（`run_id=48`）在 `C64` 下保持 `preemptions_delta = 0`；单参数独立吞吐贡献留空。

### 2.5 `--enable-prefix-caching`

- **参数含义**：启用服务端自动前缀缓存（APC），对相同前缀的 KV Cache 块实施跨轮次、跨请求物理复用。
- **机制推导与预期提升**：多轮 Agent 会话具有强增量前缀特征，命中后可跳过已缓存前缀的 Prefill 计算，直接削减 TTFT，并将 Prefill 占用释放给 Decode 阶段。
- **实测性能提升**：
  - **真实 SWE-agent 轨迹回放**（`PRAC-008`，`bench-replay`, `8 × TP1 + Router`, `C=32`, 32 条会话 / 289 轮，`avg_in=3269.8 ~ 3747.9`, `avg_out=140.9 ~ 170.8`, `MTP=on`）：开启前缀复用（`cache_mode=none`）对比逐轮加盐破坏缓存（`cache_mode=turn`），服务端缓存命中率从 `0.00%` 升至 `64.57%`，`OutTok/s` 从 `509.61 tok/s` 升至 `689.53 tok/s`（**`+35.3%`**），`TTFT P50` 从 `1026.22 ms` 降至 `846.89 ms`（`-17.5%`）；在 `T7+` 轮次（`avg_in=4974.4`）下 `TTFT P50` 降至 `593.18 ms`。
  - **合成定长缓存扫频**（`PRAC-004`，`DP8+EP`, `MTP=off`, `ISL=8192/OSL=512`, `target_qps=1.6`）：服务端真实命中率由 `0%` 升至 `56.2%` 时，`TTFT P50` 从 `4055.66 ms` 降至 `1881.04 ms`（`-53.6%`）。

### 2.6 `--engram-config '{"cpu_offload":true,"dp_shared_memory":false}'` 与 `--async-scheduling`

- **参数含义**：`cpu_offload: true` 将约 `20 B` 浅层 Engram PLE 查表权重卸载至主机内存，`dp_shared_memory: false` 禁用跨 DP 共享；`--async-scheduling` 使 CPU 侧下一轮调度与 NPU 侧当前步计算流水重叠。
- **机制推导与预期提升**：关闭 `cpu_offload` 会在单卡 `64 GiB` 权重转置时直接 OOM，因此属于功能刚性约束；开启异步调度可掩盖 Python 调度与采样后处理开销，降低 Decode 步间空泡。
- **实测性能提升**：`cpu_offload=false` 已验证触发 OOM 无法启动；两者正常态下的吞吐差值未做对照，留空。

## 3. 图编译、算子与投机解码参数

### 3.1 `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`

- **参数含义**：启用 Multi-Token Prediction（MTP）投机解码，每步 Decode 额外预测 `3` 个草稿 Token 并于单步内并行验证（单步最多产出 `4` 个 Token）。
- **机制推导与预期提升**：在访存带宽受限的 Decode 阶段，验证 `1+3` 个 Token 的主干权重搬运量与验证 `1` 个 Token 接近。当真实语料的逐步接受率带来平均接受长度 $\tau = 1 + \sum_{k=1}^{3} \prod_{i=1}^{k} \alpha_i$ 显著高于 `1` 时，可成倍降低 `TPOT`；但高并发接近算力上限时，草稿头与并行验证计算会引入额外算力竞争。
- **实测性能提升**：
  - **真实 SWE-agent 轨迹**（`PRAC-008`，`8 × TP1`, `C=8..64`, `avg_in=3202 ~ 3757`, `avg_out=147 ~ 179`）：MTP 接受率稳定在 `52.29% ~ 56.95%`，`C8` 单请求 `TPOT P50` 低至 `10.60 ms`。
  - **中低负载 vs 饱和区边界**（`PRAC-003` vs `PRAC-004`，`DP8+EP`, `ISL=8192/OSL=512`）：在 `hit_ratio=0%, target_qps=1.6` 低负载下，关闭 MTP 时 `TPOT P50` 为 `69.24 ms`；但在高 QPS 饱和爬坡下，关闭 MTP 在 `w4_qps4.3904` 仍稳定输出 `1151.44 tok/s`，高于同拓扑开启 MTP 时的熔断前峰值 `1000.09 tok/s`（`w3_qps3.136` 熔断）。

### 3.2 `--compilation-config` 与 `--additional-config` 编译项

- **参数含义**：`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` 仅对 Decode 阶段捕获全量计算图；`--additional-config` 中开启 `enable_cpu_binding: true` 与 `ascend_compilation_config.enable_npugraph_ex: true`，同时保持 `fuse_norm_quant: false`、`enable_static_kernel: false`、`enable_super_kernel: false`。
- **机制推导与预期提升**：Decode 步算子多且单算子耗时短，全量图捕获与 `npugraph_ex` 扩展图编译可消除 Host 侧逐算子下发延迟，降低 `TPOT`；Prefill 长度离散度大，不捕获图可避免海量形状编译的内存与冷启动开销。关闭 `static_kernel` 与 `super_kernel` 则是以少量算子融合潜力换取服务可用性（脚本注释实测开启静态/超级核启动编译耗时约 `85 min`）。
- **实测性能提升**：未做单开关消融实验，留空。

## 4. 宿主机 CPU/NUMA 绑核与环境变量（`opt_v1` 新增）

### 4.1 Docker `--cpuset-cpus` 与 `--cpuset-mems`

- **参数含义**：依据 `npu-smi info -t topo` 与 `numactl -H` 获取的物理亲和拓扑，在 Docker 启动层面将每个单卡容器的 CPU 核与内存节点硬绑定至直连 NUMA 节点：

| NPU 编号 | 容器实例 | 绑定 CPU 核 (`--cpuset-cpus`) | 绑定 NUMA 节点 (`--cpuset-mems`) |
| :---: | :--- | :---: | :---: |
| `0, 1` | `tp1-0`, `tp1-1` | `144-167` | `node 6` |
| `2, 3` | `tp1-2`, `tp1-3` | `96-119` | `node 4` |
| `4, 5` | `tp1-4`, `tp1-5` | `0-23` | `node 0` |
| `6, 7` | `tp1-6`, `tp1-7` | `48-71` | `node 2` |

- **机制推导与预期提升**：容器内直接调用 `set_mempolicy` 绑定 NUMA 会触发 `EPERM` 权限拒绝，需通过 Docker `--cpuset-cpus/mems` 在宿主机层面实施隔离。由于当前部署开启了 `engram cpu_offload: true`（约 `20 B` 权重常驻主机内存）及 `enable_cpu_binding: true`，将容器线程与内存锁定在 NPU 直连 NUMA 节点，可消除跨 NUMA 互连总线的远端访存延迟与 8 容器间的 CPU 核争抢，预期降低 Engram H2D 传输抖动与调度长尾。
- **实测性能提升**：随 `opt_v1` 一并部署，单变量净收益留空。

### 4.2 关键环境变量

- `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`OMP_PROC_BIND=false`：限制单 Worker 的 OpenMP/BLAS 线程数为 `1`，避免 8 个容器同时拉起数十个计算线程导致 CPU 上下文切换过载。
- `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`：启用 NPU 可扩展显存段分配器，缓解动态长度请求下的显存碎片与 OOM 风险。
- `TASK_QUEUE_ENABLE=1`：开启 CANN 任务队列异步下发，减少 Host-Device 同步等待。
- `VLLM_USE_V2_MODEL_RUNNER=1`：启用 vLLM v2 ModelRunner 执行路径。
- `ASCEND_RT_VISIBLE_DEVICES=0`：与 `--device /dev/davinci${i}` 配合实现 8 个单卡容器完全同构。
- `HCCL_BUFFSIZE=1024`、`HCCL_OP_EXPANSION_MODE=AIV`：保留集合通信缓冲区与 AIV 扩展模式配置（`TP1` 独立实例下不触发跨卡集合通信）。
- **实测性能提升**：未做逐项环境变量消融，留空。

## 5. `vllm-router` 路由策略参数（`opt_v1` 重点调优）

| Router 参数 | Stage 0 / 1 基线 | Stage 2 (`opt_v1`) |
| :--- | :---: | :---: |
| `--policy` | `cache_aware` | `cache_aware` |
| `--cache-threshold` | `0.3` | `0.9` |
| `--balance-abs-threshold` | 未设（默认） | `1000000` |
| `--balance-rel-threshold` | 未设（默认） | `1000` |
| `--eviction-interval` | `600` | `3600` |
| `--max-tree-size` | `268435456` | `268435456` |

- **参数含义与机制推导**：
  1. **`--cache-threshold`（`0.3` → `0.9`）**：判定“命中前缀足够高、走缓存亲和”的匹配阈值。提高至 `0.9` 可避免低重合度请求被错误锁死在少数热卡上，仅对高度重合前缀触发强亲和。
  2. **`--balance-abs-threshold 1000000` 与 `--balance-rel-threshold 1000`**：触发“放弃缓存亲和、强制转入负载均衡”的绝对队列差与相对负载比阈值。设为极大值后，在正常并发区间等效于禁止负载漂移，避免长多轮会话因瞬时队列波动被漂移到冷卡而丢失全部已建 KV Cache。
  3. **`--eviction-interval`（`600` → `3600`）**：Router 内部近似前缀树（容量上限 `268,435,456`）的过期清理周期从 `10 min` 延长至 `1 h`，使路由层索引生命周期覆盖更长的多轮会话，减少“服务端 HBM 仍有缓存、路由层已遗忘索引”导致的假性未命中。
- **实测性能提升**：随 `opt_v1` 组合变更部署，单参数独立净收益留空。

## 6. `opt_v1` 实测数据与基线对比的严谨边界

`perf-web` 中已入库 `tp1x8` 基线真实回放（`run_id=44`，2026-12-14）与 `opt_v1` 真实回放（`run_id=48`，2026-12-16）两组 `bench-replay` 数据（均为 `8 × TP1`, `cache_mode=none`, `routing_mode=session_header`, `mtp_on`），具体指标如下：

| 对比维度 | `tp1x8` 基线 (`run_id=44`) | `opt_v1` (`run_id=48`) |
| :--- | :--- | :--- |
| **输入流量特征** | `64` 会话 / `1422` 轮，`avg_in = 2942.9 ~ 3659.0`，`avg_out = 104.5 ~ 113.2` | `64` 会话 / `840` 轮，`avg_in = 683.9 ~ 901.1`，`avg_out = 172.3 ~ 200.2` |
| **服务端 Cache 命中 / MTP** | `63.99% ~ 73.31%` / `51.94% ~ 52.55%` | `10.20% ~ 60.91%` / `45.68% ~ 48.88%` |
| **`w1_c8` (`C=8`)** | `455.38 tok/s` (`56.92/卡`), `TTFT P50/P95 = 471.0 / 867.26 ms`, `TPOT P50 = 10.67 ms` | `36.83 tok/s` (`ok=20`), `TTFT P50/P95 = 567.81 / 88492.74 ms`, `TPOT P50 = 13.17 ms` |
| **`w2_c16` (`C=16`)** | `633.09 tok/s` (`79.14/卡`), `TTFT P50/P95 = 574.4 / 1274.04 ms`, `TPOT P50 = 13.58 ms` | `370.36 tok/s` (`ok=92`), `TTFT P50/P95 = 575.47 / 22611.14 ms`, `TPOT P50 = 16.31 ms` |
| **`w3_c32` (`C=32`)** | `873.62 tok/s` (`109.20/卡`), `TTFT P50/P95 = 921.25 / 1424.13 ms`, `TPOT P50 = 22.86 ms` | `1211.92 tok/s` (`151.49/卡`), `TTFT P50/P95 = 566.55 / 1150.41 ms`, `TPOT P50 = 20.94 ms` |
| **`w4_c64` (`C=64`)** | `1215.11 tok/s` (`151.89/卡`), `TTFT P50/P95 = 981.53 / 1513.22 ms`, `TPOT P50 = 36.10 ms` | `1723.16 tok/s` (`215.40/卡`), `TTFT P50/P95 = 613.08 / 1510.08 ms`, `TPOT P50 = 31.17 ms` |

基于上述观测事实，对 `opt_v1` 实测提升作如下严谨界定：

1. **不可直接折算为同口径净提升**：`run_id=48` 的平均输入长度（`~900` tokens）显著短于 `run_id=44`（`~3343` tokens），而平均输出长度（`~199` vs `~109` tokens）更长，两者 `P/O` 比例不同，短输入长输出天然有利于提高 `OutTok/s` 并压低 `TTFT`。
2. **首两窗冷启动长尾**：`run_id=48` 在 `C8` 与 `C16` 窗口出现 `TTFT P95 = 88.49 s / 22.61 s` 的极端长尾，导致前两窗有效吞吐低于基线；进入 `C32 / C64` 稳态后，`TPOT P95` 稳定在 `27.40 ms / 42.04 ms`（低于 `run_id=44` 的 `42.24 ms / 69.69 ms`），且全程 `preemptions_delta = 0`。
3. **当前结论边界**：截至目前，仅拓扑重构（`DP8+EP` → `8 × TP1`）、`Prefix Cache` 与 `MTP` 拥有严格控制变量的实测提升数据；`opt_v1` 相较 `tp1x8` 基线在“严格同轨迹子集、同预热状态”下的净提升尚无对齐对照数据，对应净提升结论**留空**，需在相同流量特征与预热后复测补齐。
