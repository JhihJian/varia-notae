---
title: CodeIndex 的架构取舍：不可变快照、隐含拓扑与按需语义升级
date: 2026-12-17
tags: [codeindex, architecture, static-analysis]
---

代码索引工具通常面临两难：只做正则或词法检索，无法回答“谁调用了它”“调用链下游是什么”；若在建库期运行全量类型检查（如 `tsc`），大型仓库的内存与耗时往往失控，甚至因缺少预构建产物而直接失败。

`CodeIndex` 的解法是**将轻重计算分层**：构建期只做纯语法提取、`ursi-id` 隐含关系拓扑压缩与不可变快照固化；查询期提供堆栈定位与调用链原语、两阶段扩散精排、宿主侧伴随注入，并把昂贵的语义消歧推迟到需要时按需触发（见图 1）。

![图 1：CodeIndex 的分层按需计算与快照绑定架构](../../assets/codeindex-architecture.svg)

## 1. 纯语法建库、隐含拓扑与不可变快照

在构建期（`index` / `update`），`CodeIndex` 放弃全量编译，对不同语言采用各自最轻量的语法后端：JS/TS 使用 TypeScript AST，Python 使用 CPython 3.14+ AST，C/C++ 与 Java/Go/PHP/Rust 使用 Universal Ctags 5.9 结合块区间与词法导入提取。所有源码以 SHA-256 内容寻址保存，形成不可变快照。

- **内存可控**：在 12 GiB 内存上限、禁用 swap 的约束下，0.4 版本在冻结的 CPython、VS Code、LLVM 仓库上建库中位数分别为 11.47 秒、11.96 秒与 115.40 秒。
- **隐含关系拓扑（`buildFileTopology`）**：在落盘阶段汇总真实 `.git` 近 200 次共变更、`fts5vocab`（`doc 2..32`）稀有符号/契约边与跨目录源码/测试配对，生成 `ursi-id` 坐标与可解释原因 `file_topology.reasons_json`。在 `tailscale`、`vllm-ascend`、`codex` 等真实 `.git` 大仓库上，该拓扑将 `R@5` 提升 `+10.0% ~ +33.3%`、`MRR` 提升 `+12.3% ~ +24.5%`，额外耗时仅 `0.28 ~ 0.55` 秒。
- **证据绑定**：查询先检索 SQLite 与 FTS5 元数据，再按需读取少量源码切片，每条返回结果严格绑定 `snapshotId`、路径、起止行号、字节范围与内容摘要。

## 2. 查询期定位原语、两阶段融合与伴随注入

面向 Agent 代码定位与故障排查，查询层将精确结构原语、隐含邻域扩散与宿主侧辅助解耦：

- **堆栈定位与跨文件调用链原语（`query / outline / slice / ranges`）**：先以 `query` 与 `outline` 锁定符号及文件结构，再用 `slice` 读取最小必要代码片段，最后通过 `ranges` / `ranges-batch` 沿调用图双向追踪。在 `ARB v2_trace2code` 基准上，该原语组合将 Agent `R@5` 从 `0.7500` 提升至 `0.9500`（`+20%`），`MRR` 升至 `0.8750`，同时 `read_file` 调用次数减少 `27.6%`。
- **两阶段分工与 RRF 融合（`expandFromSeeds` + `fuseRankings`）**：Stage 1 由 Agent 使用精简工具做语义探索并锁定种子文件；Stage 2 由 `expandFromSeeds` 保护种子不被挤出并扩散 `ursi-id` 隐含邻域，再经 `fuseRankings`（`0.8 / 1.2` RRF）融合精排。在 16 题万级文件大仓库评测中取得 `R@10 = 0.5208`、`R@20 = 0.6042`（高于 Plain 基线的 `0.4792 / 0.5417`），Token 消耗节省 `21.7%`。
- **宿主侧按需伴随注入（`getImplicitCompanion` / `formatImplicitCompanion`）**：作为零额外轮次的轻量辅助原语，绑定在锚点文件或已确认关键文件的读取动作上，直接输出 Top-3 隐式邻居与 `reasons_json` 原因。

## 3. 按需语义增强（Lazy Semantic Escalation）

纯语法调用提取在遇到接收者方法调用（如 `this.storage.withLock()`）或 Monorepo 跨包别名（`tsconfig.json` `paths`、`package.json` `exports`）时会中断，记为 `unresolved`。

`CodeIndex` 不在建库期预先跑全仓类型推导，而是在 `ranges` / `ranges-batch` 开启 `--semantic` 且遇到 JS/TS `unresolved` 调用时，才在内存中拉起局部 `ts.Program`：

- **虚拟快照 `CompilerHost`**：所有仓内文件均从 CodeIndex 快照 blob 读取，工作区的未提交修改不会污染已发布快照的查询一致性。
- **跳过 `.d.ts` 与构建依赖**：默认禁用标准库类型加载与 `/node_modules/` 爬取，直接基于快照内的 `tsconfig.json` 与 `package.json` 解析工作区源码，绕开 `TS6305` 预构建报错。
- **局部缓存与全局预过滤**：先过滤 `console.log` 等已知全局/外部调用（标记为 `external`），仅将含未解析调用的文件加入 `rootNames`，按 `snapshotId + tsconfig` 复用 `oldProgram`。

在 10,761 文件的 `affine` 仓库（55 个 `tsconfig.json`）实测中，单包 `tsc` 耗时 9.07 到 13.61 秒且因 `TS6305` 失败；`CodeIndex --semantic` 成功跨包解析，耗时 2.83 秒（提速 3.2 到 4.8 倍），内存降至 608 MB（减少 55% 到 59%）。

## 4. 确定性边界与批内计量

面向 AI Agent 与批量分析场景，`CodeIndex` 在 `ranges-batch` 中将失败与边界显式化，而不是静默吞掉不确定性：

- **诚实暴露断点**：遇到动态函数指针、循环递归、深度/节点上限或原生 Cscope 截断时，停止继续展开并在 `unresolved` 中保留调用位置与原因。
- **同快照批内复用**：整批请求校验同一 `snapshotId` 与解析器版本，在单进程有界串行调度内复用源码、符号与原生关系缓存（Cscope 默认缓存 32 条）。
- **细粒度相位计量**：每条输出记录 `timing.phases`（入口解析、遍历、间接目标推断、Cscope、语义消歧耗时）与 `resource`（原生查询与磁盘读取次数），使查询成本可审计。

## 边界与取舍

- **不追求全知静态分析**：动态反射、未捕获的运行时依赖或跨仓未索引外部库不会强行猜测，统一保留为 `unresolved` 或 `external`。
- **同步快照与批内缓存**：`ranges-batch` 缓存仅在单次批量调用生命周期内有效，源码读取仍核对字节数与摘要，不跨快照共享。
