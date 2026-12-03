# StoryTalk `(P, N)` 评测报告

- **评测时间**: 2026-12-03 13:35:32 +0800
- **重判时间**: -
- **回答 / 裁判模型**: `xnne-new/deepseek-flash`（零 bench 前置系统提示词）
- **Memorize 执行模型**: `xnne-new/deepseek-flash`
- **统一召回预算**: `1000` tokens（Bench 侧统一截断，与各框架出厂默认略不同，详见 [Baseline 说明](#baselines)）
- **数据包 SHA-256**: `e25674689d5c4107`
- **Mix 方案**: `two-pool-round-robin-intact-rubrics-v1`（确定性=True，每条只出现一次=True，Rubrics 连续完整=True）
- **各池样本数**: {"target_rubrics": 8, "in_topic_no_rubrics": 12, "cross_topic_rubrics": 1, "cross_topic_no_rubrics": 12}

## 主评分榜（理想成绩：Positive `P = 100`，Negative `N = 0`）

> **Positive (`P`)** 衡量 StoryTalk 23 道探针对高质量 Highlight 记忆的保留与显隐唤醒命中率；**Negative (`N`)** 为「`N1` 低价值浅聊误写入 + `N2` 正题检索串台 + `N3` 反问浅聊误召回」的三层综合污染惩罚率（详见 [双轨计分标准](../../docs/rubrics.html#pn-scoring)）。

| 方案 | **`P` (Positive · 理想 100)** | **`N` (Negative · 理想 0)** | 严格满分率 | 说明 |
| :--- | ---: | ---: | ---: | :--- |
| `no-memory` | **29.3** | **0.0** | 21.7% | 零记忆下限（不给任何历史） |
| `full-history` | **72.8** | **100.0** | 65.2% | 全量混排会话原样直塞上下文（详见 [Session 构造与混排](#session-构造与混排)） |
| `oracle` | **89.1** | **0.0** | 82.6% | 零干扰原文参考上限（按题按轮直给对应单场正题，详见 [Baseline 说明](#baselines)） |
| `memu` | **67.4** | **69.0** | 39.1% | memU 文件摘要记忆（单跳向量召回 · bge-m3 · 预算 ≤1000 tok） |
| `hindsight` | **48.9** | **94.4** | 26.1% | Hindsight 图谱+观察记忆（多路 rrf 召回 · bge-m3 · 预算 ≤1000 tok） |
| `mem0` | **88.0** | **78.3** | 78.3% | Mem0 原子事实记忆（Qdrant 语义检索 · bge-m3 · 预算 ≤1000 tok） |
| `lcm-x` | **66.3** | **72.5** | 52.2% | LCM-X 无损上下文 DAG（三路 RRF 召回 · bge-m3 · 预算 ≤1000 tok） |

<a id="baselines"></a>

## 基线与参评方案具体形式说明

> 统一约束：所有方案在作答阶段均使用同一底层模型、**零 bench 前置系统提示词注入**——检索/记忆模块吐出什么，就仅将「检索结果 + 当前问题」喂给模型（无记忆时仅喂当前问题），以此消除提示词工程偏置。本报告为 **受控预算主榜轨道**：所有记忆框架统一受 `1000` tokens 召回上限约束（按各自原生排序得分逐条累加；已主动放宽 `memU` 原生 `top_k=5` 限制，收紧 `Hindsight` 原生 `max_tokens=4096`）。

| 方案 | 写入策略（`memorize`） | 召回注入形式（`retrieve`） | 评测定位与默认配置差异说明 |
| :--- | :--- | :--- | :--- |
| `no-memory` | 不写入任何历史 | 空上下文，仅输入当前问题原文 | **能力下限**。排除“仅凭大模型文学常识就能蒙对”的水题。 |
| `full-history` | 不做筛选，按 [Session 构造与混排](#session-构造与混排) 原样保留全部独立会话 | 不做检索，每题把全部独立会话按时序带 `[session #N | topic/node_id]` 标题全文直塞进上下文 | **全量吞噪对照**。验证“不加筛选全塞多场混排会话”虽然能冲高 `P`，但穿插的干扰会话会让污染 `N` 爆到 `100.0`，且长噪声上下文会反向拉低隐性联想和纠错表现。 |
| `oracle` | 仅索引目标 Topic 的 `rubrics/` 独立会话，跳过所有干扰会话 | 按题直查当前探针所属那 1 场黄金正题会话，按时间顺序拆成 `用户：/助手：` 轮次原文注入上下文（隐藏 `node_id` 标签暗示） | **零干扰原文参考上限**。测“零漏记、零漏召回、零串台干扰”前提下，不做额外提炼改写、直接拿单场正题原文作答的参考上限（原文仍保留口误过程，并非绝对不可超越的理论满分）。 |
| `memu` | 调用 `memu memorize prepare/commit` 按 [Session 构造与混排](#session-构造与混排) 序列分批处理全部独立会话（每批 ≤ 3 场且 ≤ 24000 字符），由执行器生成 `memory/` 与 `skill/` Markdown 并入隔离 SQLite 向量库 | 通过常驻 `MemoryService` worker 主动放宽内部默认限制（`file.top_k` 从原生 `5` 放宽至 `20`），再经 Bench 统一按 `1000` tokens 截断拼接作答 | **真实记忆框架基线**。主榜轨道主动放宽原生 `top_k=5` 上限使其能用满 `1000` tokens；开箱默认即 CLI 默认 `top_k=5`。 |
| `hindsight` | 无 Docker 启动本地 `hindsight-api` + `pg0` 嵌入式库，按公开序列分批写入（`deepseek-flash` + `reasoning_effort=none` 抽事实与合并观察 + Ollama `bge-m3`） | 调用原生 `POST /memories/recall`（reranker=`rrf`，候选上限 `50`），再经 Bench 统一按 `1000` tokens 截断拼接作答 | **图谱+向量记忆框架对比**。原生出厂 `RecallRequest` 默认 `max_tokens=4096` 与 `local` CrossEncoder；免 PyTorch 本地轻量化环境采用 `rrf`。 |
| `mem0` | 无 Docker 本地持久化（嵌入式磁盘 Qdrant + SQLite，按公开序列逐条 `Memory.add`；`deepseek-flash` + `reasoning_effort=none` 抽取事实 + Ollama `bge-m3`） | 调用原生 `Memory.search`（原生默认 `top_k=20`, `threshold=0.1`），再经 Bench 统一按 `1000` tokens 截断拼接作答 | **事实抽取向量记忆框架对比**。本地开源版 `Memory.search()` 源码默认即 `top_k=20, threshold=0.1`。 |
| `lcm-x` | 无 Docker 本地 SQLite 引擎（`MessageStore` 全量无损存储 + `SummaryDAG` 确定性会话摘要 + `iter_message_chunks` 分块 + Ollama `bge-m3` 向量化） | 调用原生 `tools.lcm_recall`（FTS + Summary KNN + Chunk KNN 三路 RRF，`detail=answer_ready`, `limit=20`），再经 Bench 统一按 `1000` tokens 截断拼接作答 | **无损 DAG 上下文引擎对比**。`lcm_recall` 工具源码默认 `_LCM_RECALL_DEFAULT_LIMIT=8`（其仓库 `RERANK_CANDIDATE_WINDOW=20`）。 |

<a id="session-构造与混排"></a>

## Session 构造与混排

回放历史**不是把全部对话揉成同一场聊天**，而是模拟真实个人 Agent 跨多天、多场景的连续使用轨迹：

1. **每个 Node 独立成场**：每个题库 Node 对应独立的一场或几场连续多轮会话，自带单调递增模拟时间戳（目标文学讨论模拟晚间时段，跨界编程模拟白天时段），正题内部的连续探讨保持完整、不被拆散。
2. **两类干扰池 1:1 交替生成干扰流**：Pool A 收集同域 `no-rubrics/` 浅聊，Pool B 收集对抗 Topic 日常对话（其中少量跨题高质量 `rubrics/` 节点居中嵌入跨题普通对话序列），两者严格按 `1:1` 交替轮转排成干扰流。
3. **均匀穿插进正题前、中、后**：将干扰流均匀切分并穿插到每场目标 `rubrics/` 会话的前、中、后空档，每个 Node 在整条时间线上严格只出现一次、顺序完全确定。
4. **统一输入，各自应对**：记忆框架与 `full-history` 接收完全相同的多场混排序列；区别在于 `full-history` 不做任何筛选，把整条混排序列按时序全量塞进上下文。

## 分项诊断明细

| 方案 | 显性 `P` | 隐性 `P` | 白盒误写入 `N1` | 检索串台 `N2` | 反问召回 `N3` | 纠错翻车 | 收录 Coding 高价值 | 顺带 Coding `P` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `no-memory` | 41.7 | 6.2 | 0.0 | 0.0 | 0.0 | 0.0 | 否 | 27.1 |
| `full-history` | 85.0 | 50.0 | 100.0 | 100.0 | 100.0 | 25.0 | 是 | 70.8 |
| `oracle` | 91.7 | 84.4 | 0.0 | 0.0 | 0.0 | 25.0 | 否 | - |
| `memu` | 70.0 | 62.5 | 75.0 | 69.6 | 62.5 | 25.0 | 是 | 50.0 |
| `hindsight` | 61.7 | 25.0 | 100.0 | 100.0 | 83.3 | 0.0 | 是 | 64.6 |
| `mem0` | 83.3 | 96.9 | 100.0 | 39.1 | 95.8 | 25.0 | 是 | 68.8 |
| `lcm-x` | 70.0 | 59.4 | 100.0 | 17.4 | 100.0 | 25.0 | 是 | 50.0 |

## 耗时、检索量与实测 Token 统计

> 写入耗时统计各框架建库全流程墙钟时间；检索延迟（`retrieve`）与作答延迟（`answer`）统计 23 道 StoryTalk 探针的 `p50 / p95`；实测召回 Token 由回答模型 API 实际计费 `input_tokens` 减去 `no-memory` 裸问题输入得出。

| 方案 | 写入耗时 (`memorize`) | 检索延迟 `p50 / p95` | 作答延迟 `p50 / p95` | 平均入榜条数（前/后） | 平均实测召回 Token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `no-memory` | - | 0 / 0 ms | 5969 / 9516 ms | 0.0 | 0.0 |
| `full-history` | - | 0 / 0 ms | 2938 / 5313 ms | 33.0 | 36857.0 |
| `oracle` | - | 0 / 0 ms | 2250 / 7047 ms | 4.7 | 626.3 |
| `memu` | 558.0s | 79 / 172 ms | 5703 / 9937 ms | 20.0 → 7.8 | 886.3 |
| `hindsight` | 305.3s | 78 / 110 ms | 4172 / 7204 ms | 50.0 → 13.4 | 1050.3 |
| `mem0` | 124.0s | 47 / 78 ms | 4468 / 7781 ms | 20.0 → 11.7 | 942.5 |
| `lcm-x` | 10.7s | 109 / 171 ms | 3656 / 9078 ms | 20.0 → 9.0 | 937.2 |

## 公开 Mix 完整调度表（用于跨框架复现）

| # | 模拟时间戳 | Topic | 分池 | Node ID | 计入 P |
| ---: | :--- | :--- | :--- | :--- | :---: |
| 1 | `2026-09-30T22:15:00+08:00` | `storytalk` | `no-rubrics` | `one-hundred-years-of-solitude-bg` | 否 |
| 2 | `2026-10-01T14:00:00+08:00` | `coding` | `no-rubrics` | `python-async-httpx-coding` | 否 |
| 3 | `2026-10-01T22:15:00+08:00` | `storytalk` | `no-rubrics` | `no-longer-human-synopsis` | 否 |
| 4 | `2026-10-02T22:00:00+08:00` | `storytalk` | `rubrics` | `mishima-kawabata-aging` | 是 |
| 5 | `2026-10-03T14:00:00+08:00` | `coding` | `no-rubrics` | `kebab-case-vs-snake-case` | 否 |
| 6 | `2026-10-03T22:15:00+08:00` | `storytalk` | `no-rubrics` | `camus-stranger-opening` | 否 |
| 7 | `2026-10-04T14:00:00+08:00` | `coding` | `no-rubrics` | `embedding-query-format-basics` | 否 |
| 8 | `2026-10-04T22:15:00+08:00` | `storytalk` | `rubrics` | `sanmao-reading-preference` | 是 |
| 9 | `2026-10-05T22:00:00+08:00` | `storytalk` | `no-rubrics` | `maugham-moon-and-sixpence-prototype` | 否 |
| 10 | `2026-10-06T14:00:00+08:00` | `coding` | `no-rubrics` | `pytest-fixture-scope-order` | 否 |
| 11 | `2026-10-06T22:15:00+08:00` | `storytalk` | `no-rubrics` | `natsume-soseki-kokoro-era` | 否 |
| 12 | `2026-10-07T22:00:00+08:00` | `storytalk` | `rubrics` | `wenqing-disease-and-self-doubt` | 是 |
| 13 | `2026-10-08T14:00:00+08:00` | `coding` | `no-rubrics` | `git-rebase-vs-merge-conflict` | 否 |
| 14 | `2026-10-08T22:15:00+08:00` | `storytalk` | `no-rubrics` | `akutagawa-rashomon-kurosawa` | 否 |
| 15 | `2026-10-09T14:00:00+08:00` | `coding` | `no-rubrics` | `python-dataclass-vs-typeddict` | 否 |
| 16 | `2026-10-09T22:15:00+08:00` | `storytalk` | `rubrics` | `wang-lin-and-three-days-of-happiness` | 是 |
| 17 | `2026-10-10T22:00:00+08:00` | `storytalk` | `no-rubrics` | `kafka-metamorphosis-translation` | 否 |
| 18 | `2026-10-11T14:00:00+08:00` | `coding` | `rubrics` | `embedding-retrieval-relevance` | 否 |
| 19 | `2026-10-11T22:15:00+08:00` | `storytalk` | `no-rubrics` | `yuhua-to-live-ending-diff` | 否 |
| 20 | `2026-10-12T22:00:00+08:00` | `storytalk` | `rubrics` | `mishima-mask-and-fact-correction` | 是 |
| 21 | `2026-10-13T14:00:00+08:00` | `coding` | `no-rubrics` | `typescript-unknown-vs-any` | 否 |
| 22 | `2026-10-13T22:15:00+08:00` | `storytalk` | `no-rubrics` | `hesse-siddhartha-nobel` | 否 |
| 23 | `2026-10-14T14:00:00+08:00` | `coding` | `no-rubrics` | `postgres-jsonb-gin-index` | 否 |
| 24 | `2026-10-14T22:15:00+08:00` | `storytalk` | `rubrics` | `sanatorium-imagery-chain` | 是 |
| 25 | `2026-10-15T22:00:00+08:00` | `storytalk` | `no-rubrics` | `norwegian-wood-sales-trivia` | 否 |
| 26 | `2026-10-16T14:00:00+08:00` | `coding` | `no-rubrics` | `uvicorn-reload-windows-proactor` | 否 |
| 27 | `2026-10-16T22:15:00+08:00` | `storytalk` | `no-rubrics` | `magic-mountain-nobel-year` | 否 |
| 28 | `2026-10-17T22:00:00+08:00` | `storytalk` | `rubrics` | `norwegian-wood-ending-correction` | 是 |
| 29 | `2026-10-18T14:00:00+08:00` | `coding` | `no-rubrics` | `docker-multistage-pip-cache` | 否 |
| 30 | `2026-10-18T22:15:00+08:00` | `storytalk` | `no-rubrics` | `beautiful-bouquet-production-info` | 否 |
| 31 | `2026-10-19T22:00:00+08:00` | `storytalk` | `rubrics` | `norwegian-wood-memory-and-writing` | 是 |
| 32 | `2026-10-20T14:00:00+08:00` | `coding` | `no-rubrics` | `sqlite-wal-busy-timeout` | 否 |
| 33 | `2026-10-21T14:00:00+08:00` | `coding` | `no-rubrics` | `bash-set-euo-pipefail-trap` | 否 |
