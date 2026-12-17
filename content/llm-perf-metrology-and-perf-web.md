---
title: 模型推理性能测试：从受控流量特征到 perf-web 指标闭环
date: 2026-12-17
tags: [llm-infra, benchmark, metrology, perf-web]
---

模型推理服务的性能测评常出现两类失效：一类是脱离流量前提谈论指标，例如将低并发下的 TTFT 与高并发下的吞吐拼凑在同一张摘要卡片中；另一类是用合成随机序列评估投机解码（MTP），导致接受率虚高或剧烈波动，掩盖了真实业务负载下的性能边界。

在 `ursi-ai-infra` 仓库中，性能测评被定义为一个**受控因果闭环**：在锁定被测服务启动参数指纹（`launch_profile`）与流量特征前提下，采集客户端逐请求时间线与服务端遥测，并在分析台 `perf-web` 中以统一口径完成指标归因与并发上限推导（见图 1）。

![图 1：受控流量特征、输出指标与服务端遥测的闭环度量架构](../../assets/perf-web-metrology.svg)

## 1. 流量特征前提：为什么不能脱离输入谈性能

推理引擎在不同请求形态下的瓶颈截然不同：短输入、高输出受限于显存带宽，长输入、冷缓存受限于 Prefill 算力，高并发多轮对话则受限于 KV Cache 容量与多 DP 路由均衡度。因此，`perf-web` 在左侧输入区强制以逐请求连续时间轴（`HH:MM:SS`）记录并展示 **5 项输入流量特征**：

| 输入流量特征 | 实测口径与字段 | 物理意义 |
| :--- | :--- | :--- |
| **1. 上下文大小** | `prompt_tokens`（ISL）与 `completion_tokens`（OSL） | 决定单请求 KV 显存占用与 Prefill 计算量 |
| **2. P/O 比例** | $\text{sum}(\text{uncached\_tokens}) / \text{sum}(\text{completion\_tokens})$ | 区分负载偏向算力密集（Prefill-bound）还是访存密集（Decode-bound） |
| **3. KV Cache 命中率** | 客户端 `cached_tokens / prompt_tokens` 与服务端 `/metrics` 互证 | 衡量前缀复用比例，直接决定实际执行 Prefill 的净输入 Token 数 |
| **4. QPS 负载** | 时间窗口目标到达率与瞬时到达速率 | 衡量开环场景下外部请求施加到系统的到达压力 |
| **5. 服务并发与多 DP 负载** | `avg_inflight_concurrency`、`peak_running` 与各 DP 实例运行队列 `dp_running` | 衡量实际在途并发数及多卡实例间的负载倾斜 |

围绕这组特征，`ursi-ai-infra` 将压测严格划分为两类受控方法：

1. **实验室四维单变量扫频（`bench-limit`）**：每次仅改变一个自变量，其余三项锁定为常量。执行顺序固定为**先运行 `qps` 爬坡**，从 `60s` 递增窗口中提取峰值 `QPS_peak`，再以 `QPS_anchor = 0.65 × QPS_peak` 定锚后续 `context`、`cache_hit` 与 `po_ratio` 三组扫频，防止低 QPS 造成短上下文欠载。在合成负载下，门禁强制禁用 MTP，因为随机词表序列会导致投机解码接受率在 `41% ~ 68%` 之间剧烈失真。
2. **真实 Agent 会话轨迹重放（`bench-replay`）**：读取脱敏后的多轮对话 JSONL，同一 `session_id` 内的轮次严格串行接续，真实还原 `prompt_tokens` 跨轮增长。通过交叉切换缓存破坏模式（`cache_mode`: `none` / `session` / `turn`）与路由头策略（`routing_mode`: `session_header` / `no_header`），隔离测算 Prefix Cache 收益、多 DP 路由粘性以及 MTP 真实加速比。

## 2. 结果关注哪些指标：5 项输出与 I/O TPS 双切面

对应左侧的流量特征，`perf-web` 右侧输出区在同一时间轴上对齐展示 **5 项核心性能指标**，所有计算口径由 `libs/infra-core` 的 `RequestRecord` 与 `summarize_records` 统一提供：

1. **TTFT（首字延迟，ms）**：定义为 `first_token_ts - start_ts`，计时终点为首个有效生成 chunk（包含 `reasoning_content` 与 `tool_calls`），反映响应启动速度。
2. **TPOT（单步解码延迟，ms）**：定义为 `(last_token_ts - first_token_ts) / (completion_tokens - 1)`，仅统计 `completion_tokens > 1` 的请求，反映生成流畅度。
3. **E2E 耗时（端到端总耗时，ms）**：定义为 `end_ts - start_ts`，涵盖客户端发包后的排队、Prefill 与 Decode 全过程。
4. **Output TPS（输出吞吐，tok/s）**：在 `perf-web` 中拆分为**双切面**并列呈现：
   - **系统供给吞吐**：窗口聚合 $\text{sum}(\text{completion\_tokens}) / \text{wall\_s}$ 及其每卡均值（`out_tok_s_per_card`），衡量硬件产出效率。
   - **单用户体验速率**：单流端到端输出速度 $\text{completion\_tokens} / \text{e2e\_s}$ 的分位数（`single_e2e_out_tps_p50/p95`），与纯解码速率 $1000 / \text{TPOT\_ms}$ 严格区分，禁止混用。
5. **Input TPS（输入处理吞吐，tok/s）**：同样分为**双切面**：
   - **扣缓存净算力吞吐（`uncached_in_tok_s`）**：基于 `uncached_tokens = max(0, prompt_tokens - cached_tokens)` 统计，衡量模型真实执行 Prefill 计算的算力消耗。
   - **含缓存总输入吞吐（`total_in_tok_s`）**：基于完整 `prompt_tokens` 统计，衡量业务侧总输入消化速率与 Prefix Cache 带来的放大收益。

在汇总统计层面，任何窗口若要报告可信的 P95 延迟，常规档位样本数需满足 $N \ge 60$（长上下文极限档位不少于 $N \ge 32$）。

## 3. 从曲线到工程决策：三方互证与并发上限推导

只看客户端延迟与吞吐曲线，无法区分“算力打满”“显存耗尽”与“多卡路由倾斜”。`perf-web` 将客户端采样、服务端 Prometheus `/metrics` 增量与多轮轨迹预期模型放在同一时间窗内互证，直接导出三项工程判定：

### 3.1 并发上限三要素

在 `launch_profile.py` 的 `compute_concurrency_bounds` 中，服务安全并发上限由显存容量、SLO 延迟与引擎调度配额三者取最小值决定：

$$
C_{\max} = \min(C_{\text{kv}}, C_{\text{slo}}, C_{\text{sched}})
$$

- $C_{\text{kv}}$：由健康切片实测并发与 KV Cache 峰值占用反推（`obs_concurrency / peak_kv_pct`）；
- $C_{\text{slo}}$：无抢占（`preemptions_delta == 0`）且同时满足 `TTFT P95 <= slo_ttft_ms` 与 `TPOT P95 <= slo_tpot_ms` 的最高实测并发；
- $C_{\text{sched}}$：引擎调度硬上限 `dp_size × max_num_seqs`。

结合利特尔法则 $C_{\text{inflight}} = \text{QPS} \times \text{E2E(s)}$，即可反推出不同上下文长度下服务可持续承接的最大可达 QPS，一旦需求在途并发超过 $C_{\max}$，系统必然进入排队或抢占退化。

### 3.2 显存级击穿与路由级击穿的归因

当高并发下 Prefix Cache 命中率下跌或延迟突然恶化时，`perf-web` 结合 `peak_kv_usage_perc`、`preemptions_delta` 与 `dp_running` 区分两类击穿：

- **显存级缓存击穿**：`peak_kv_usage_perc >= 90%` 且出现 `preemptions_delta > 0`，表明单实例 KV 空间已满，触发驱逐或抢占。
- **路由级缓存击穿**：`peak_kv_usage_perc < 85%` 且 `preemptions_delta = 0`，但 `server_hit_rate` 相对前一阶梯明显下跌或各 DP 队列严重倾斜，表明问题出在网关 `cache_aware` 路由漂移或粘性失效，而非显存容量不足。

### 3.3 多轮轨迹的预期 KV 命中率基线

针对多轮 Agent 会话，不能只看绝对命中率数字，而需对照上下文增长规律判断缓存是否真正生效。`replay_eval.py` 按会话历史递推每轮的理论可复用前缀上限：

$$
\text{Hit}_{\text{exp}} = \frac{\sum_{k} \min(P_k, P_{k-1} + O_{k-1})}{\sum_{k} P_k}
$$

其中 $P_k$ 与 $O_{k-1}$ 分别为第 $k$ 轮输入 Token 数与上一轮输出 Token 数（`turn` 清零模式或首轮取 $0$）。将服务端实测 `server_hit_rate` 与 $\text{Hit}_{\text{exp}}$ 对比，即可定量评估前缀缓存机制与粘性路由的真实达成率。

## 4. 边界与取舍

- **压测方案版本隔离（`bench_version`）**：只要请求构造、缓存模拟、爬坡策略或指标统计口径发生变更，入库记录必须递增 `bench_version`，`perf-web` 严禁将不同方案版本的历史数据混同对比。
- **启动参数严格指纹化**：每次压测必须持久化完整的 `launch_profile`（并行拓扑、精度、调度参数、路由与环境变量），跨组对比仅在同一 `profile_key` 或显式声明的参数矩阵内进行。
- **不以静态理论值替代实测**：`perf-web` 数据库虽预留了 `model_specs` 与 `hardware_specs` 表用于对接 L1 理论天花板估算，但所有吞吐与并发边界结论均以受控实测切片为最终准绳。
