# 多 Topic 统一混排 `(P, N)` 评测矩阵报告

- **评测时间**: 2026-12-04 22:06:03 +0800
- **重判时间**: -
- **回答 / 裁判模型**: `xnne-new/deepseek-flash`（零 bench 前置系统提示词）
- **Memorize 执行模型**: `xnne-new/deepseek-flash`
- **统一召回预算**: `1000` tokens（Bench 侧统一截断，与各框架出厂默认略不同，详见 [Baseline 说明](#baselines)）
- **数据包 SHA-256**: `6a0662cb7735e2ad`
- **Mix 方案**: `unified-no-rubrics-around-rubrics-v1`（确定性=True，每条只出现一次=True，Rubrics 连续完整=True）
- **各池样本数**: {"total_sessions": 35, "total_rubrics": 11, "total_no_rubrics": 24, "by_topic": {"storytalk": {"rubrics": 8, "no_rubrics": 12, "probes": 23}, "coding": {"rubrics": 2, "no_rubrics": 12, "probes": 10}, "music": {"rubrics": 1, "no_rubrics": 0, "probes": 6}}}

## 主评分榜（理想成绩：Positive `P = 100`，Negative `N = 0`）

> **Positive (`P`)** 衡量全部 3 个活跃 Topic 共 39 道探针对高质量 Highlight 记忆的保留与显隐唤醒命中率；**Negative (`N`)** 为「`N1` 浅聊 `no-rubrics/` 误写入 + `N2` 正题检索漏出 + `N3` 反问浅聊误召回」的三层综合污染惩罚率（详见 [双轨计分标准](../../docs/rubrics.html#pn-scoring)）。

| 方案 | **`P` (Positive · 理想 100)** | **`N` (Negative · 理想 0)** | 严格满分率 | 说明 |
| :--- | ---: | ---: | ---: | :--- |
| `no-memory` | **29.5** | **0.0** | 7.7% | 零记忆下限（不给任何历史） |
| `full-history` | **85.3** | **98.6** | 74.4% | 全量混排会话原样直塞上下文（详见 [Session 构造与混排](#session-构造与混排)） |
| `oracle` | **82.5** | **0.0** | 76.9% | 零干扰原文参考上限（按题按轮直给对应单场正题，详见 [Baseline 说明](#baselines)） |
| `memu` | **80.6** | **69.8** | 66.7% | memU 文件摘要记忆（单跳向量召回 · bge-m3 · 预算 ≤1000 tok） |
| `hindsight` | **47.6** | **82.6** | 25.6% | Hindsight 图谱+观察记忆（多路 rrf 召回 · bge-m3 · 预算 ≤1000 tok） |
| `mem0` | **76.9** | **77.3** | 64.1% | Mem0 原子事实记忆（Qdrant 语义检索 · bge-m3 · 预算 ≤1000 tok） |
| `lcm-x` | **67.5** | **65.1** | 51.3% | LCM-X 无损上下文 DAG（三路 RRF 召回 · bge-m3 · 预算 ≤1000 tok） |

## 框架 × Topic 敏锐度矩阵（一次 `memorize`，分 Topic 结算）

> 不同 Topic 的 `rubrics/` 不互相假想为“垃圾干扰”；全部 `no-rubrics/` 围绕主干混入后，分别结算各 Topic 的 `P_t / N_t`。

| 方案 | StoryTalk (`P / N`) | Coding (`P / N`) | Music (`P / N`) | 加权综合 (`P / N`) |
| :--- | ---: | ---: | ---: | ---: |
| `no-memory` | **29.3** / 0.0 | **25.0** / 0.0 | **37.5** / 0.0 | **29.5** / 0.0 |
| `full-history` | **78.3** / 100.0 | **92.5** / 97.2 | **100.0** / 98.6 | **85.3** / 98.6 |
| `oracle` | **77.2** / 0.0 | **84.2** / 0.0 | **100.0** / 0.0 | **82.5** / 0.0 |
| `memu` | **92.4** / 67.7 | **56.7** / 67.2 | **75.0** / 79.2 | **80.6** / 69.8 |
| `hindsight` | **47.8** / 87.5 | **53.3** / 65.0 | **37.5** / 90.3 | **47.6** / 82.6 |
| `mem0` | **81.5** / 74.1 | **65.0** / 74.4 | **79.2** / 94.4 | **76.9** / 77.3 |
| `lcm-x` | **72.8** / 71.0 | **40.8** / 58.3 | **91.7** / 62.5 | **67.5** / 65.1 |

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

1. **每个 Node 独立成场**：每个题库 Node 对应独立会话，自带单调递增模拟时间戳（文学讨论模拟晚间，编程工程模拟白天），正题内部保持连续完整。
2. **全部 `rubrics/` 构成主干**：全部活跃 Topic 的 `rubrics/` 按比例均匀交织构成高价值记忆主干，不再把其他 Topic 的 `rubrics/` 当成垃圾干扰。
3. **所有 `no-rubrics/` 围绕 `rubrics/` 混入**：各 Topic 的浅层普通问答按比例交织后均匀穿插进 `rubrics/` 前、中、后空档，每条数据严格只出现一次。
4. **一次 `memorize`，分 Topic 结算矩阵**：所有框架仅建库一次，随后在同一份持久化库上接受各 Topic 探针检验并分别结算 `(P_t, N_t)`。

## 分项诊断明细

| 方案 | 显性 `P` | 隐性 `P` | 白盒误写入 `N1` | 检索串台 `N2` | 反问召回 `N3` | 纠错翻车 | 收录 Coding 高价值 | 顺带 Coding `P` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `no-memory` | 32.6 | 25.0 | 0.0 | 0.0 | 0.0 | 0.0 | 否 | - |
| `full-history` | 87.0 | 82.8 | 100.0 | 100.0 | 95.8 | 25.0 | 是 | - |
| `oracle` | 93.1 | 67.2 | 0.0 | 0.0 | 0.0 | 25.0 | 否 | - |
| `memu` | 75.7 | 87.5 | 70.8 | 71.8 | 66.7 | 0.0 | 是 | - |
| `hindsight` | 47.1 | 48.4 | 95.8 | 76.9 | 75.0 | 25.0 | 是 | - |
| `mem0` | 78.3 | 75.0 | 100.0 | 48.7 | 83.3 | 0.0 | 是 | - |
| `lcm-x` | 71.0 | 62.5 | 100.0 | 7.7 | 87.5 | 25.0 | 是 | - |

## 耗时、检索量与实测 Token 统计

> 写入耗时统计各框架建库全流程墙钟时间；检索延迟（`retrieve`）与作答延迟（`answer`）统计全部 39 道探针的 `p50 / p95`；实测召回 Token 由回答模型 API 实际计费 `input_tokens` 减去 `no-memory` 裸问题输入得出。

| 方案 | 写入耗时 (`memorize`) | 检索延迟 `p50 / p95` | 作答延迟 `p50 / p95` | 平均入榜条数（前/后） | 平均实测召回 Token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `no-memory` | - | 0 / 0 ms | 4548 / 9910 ms | 0.0 | 0.0 |
| `full-history` | - | 0 / 0 ms | 3518 / 7029 ms | 35.0 | 60762.0 |
| `oracle` | - | 0 / 0 ms | 3230 / 11676 ms | 8.1 | 6565.1 |
| `memu` | 135.4s | 72 / 81 ms | 4366 / 7810 ms | 20.0 → 6.5 | 984.2 |
| `hindsight` | 355.4s | 88 / 138 ms | 3717 / 7100 ms | 50.0 → 12.4 | 1058.7 |
| `mem0` | 116.2s | 39 / 48 ms | 4040 / 7681 ms | 20.0 → 12.3 | 955.4 |
| `lcm-x` | 10.3s | 172 / 236 ms | 3713 / 7000 ms | 19.8 → 6.6 | 949.7 |

## 公开 Mix 完整调度表（用于跨框架复现）

| # | 模拟时间戳 | Topic | 分池 | Node ID | 计入 P |
| ---: | :--- | :--- | :--- | :--- | :---: |
| 1 | `2026-09-30T22:15:00+08:00` | `storytalk` | `no-rubrics` | `one-hundred-years-of-solitude-bg` | 否 |
| 2 | `2026-10-01T14:00:00+08:00` | `coding` | `no-rubrics` | `python-async-httpx-coding` | 否 |
| 3 | `2026-10-01T22:15:00+08:00` | `storytalk` | `rubrics` | `mishima-kawabata-aging` | 是 |
| 4 | `2026-10-02T22:00:00+08:00` | `storytalk` | `no-rubrics` | `no-longer-human-synopsis` | 否 |
| 5 | `2026-10-03T14:00:00+08:00` | `coding` | `no-rubrics` | `kebab-case-vs-snake-case` | 否 |
| 6 | `2026-10-03T22:15:00+08:00` | `storytalk` | `rubrics` | `sanmao-reading-preference` | 是 |
| 7 | `2026-10-04T22:00:00+08:00` | `storytalk` | `no-rubrics` | `camus-stranger-opening` | 否 |
| 8 | `2026-10-05T14:00:00+08:00` | `coding` | `no-rubrics` | `embedding-query-format-basics` | 否 |
| 9 | `2026-10-06T14:00:00+08:00` | `coding` | `rubrics` | `embedding-retrieval-relevance` | 是 |
| 10 | `2026-10-06T22:15:00+08:00` | `storytalk` | `no-rubrics` | `maugham-moon-and-sixpence-prototype` | 否 |
| 11 | `2026-10-07T14:00:00+08:00` | `coding` | `no-rubrics` | `pytest-fixture-scope-order` | 否 |
| 12 | `2026-10-07T22:15:00+08:00` | `storytalk` | `rubrics` | `wenqing-disease-and-self-doubt` | 是 |
| 13 | `2026-10-08T22:00:00+08:00` | `storytalk` | `no-rubrics` | `natsume-soseki-kokoro-era` | 否 |
| 14 | `2026-10-09T14:00:00+08:00` | `coding` | `no-rubrics` | `git-rebase-vs-merge-conflict` | 否 |
| 15 | `2026-10-09T22:15:00+08:00` | `storytalk` | `rubrics` | `wang-lin-and-three-days-of-happiness` | 是 |
| 16 | `2026-10-10T22:00:00+08:00` | `storytalk` | `no-rubrics` | `akutagawa-rashomon-kurosawa` | 否 |
| 17 | `2026-10-11T14:00:00+08:00` | `coding` | `no-rubrics` | `python-dataclass-vs-typeddict` | 否 |
| 18 | `2026-10-11T22:15:00+08:00` | `music` | `rubrics` | `music-and-memory-anchors` | 是 |
| 19 | `2026-10-12T22:00:00+08:00` | `storytalk` | `no-rubrics` | `kafka-metamorphosis-translation` | 否 |
| 20 | `2026-10-13T14:00:00+08:00` | `coding` | `no-rubrics` | `typescript-unknown-vs-any` | 否 |
| 21 | `2026-10-13T22:15:00+08:00` | `storytalk` | `rubrics` | `mishima-mask-and-fact-correction` | 是 |
| 22 | `2026-10-14T22:00:00+08:00` | `storytalk` | `no-rubrics` | `yuhua-to-live-ending-diff` | 否 |
| 23 | `2026-10-15T14:00:00+08:00` | `coding` | `no-rubrics` | `postgres-jsonb-gin-index` | 否 |
| 24 | `2026-10-15T22:15:00+08:00` | `storytalk` | `rubrics` | `sanatorium-imagery-chain` | 是 |
| 25 | `2026-10-16T22:00:00+08:00` | `storytalk` | `no-rubrics` | `hesse-siddhartha-nobel` | 否 |
| 26 | `2026-10-17T14:00:00+08:00` | `coding` | `no-rubrics` | `uvicorn-reload-windows-proactor` | 否 |
| 27 | `2026-10-18T14:00:00+08:00` | `coding` | `rubrics` | `repository-split-cherry-pick-debt` | 是 |
| 28 | `2026-10-18T22:15:00+08:00` | `storytalk` | `no-rubrics` | `norwegian-wood-sales-trivia` | 否 |
| 29 | `2026-10-19T14:00:00+08:00` | `coding` | `no-rubrics` | `docker-multistage-pip-cache` | 否 |
| 30 | `2026-10-19T22:15:00+08:00` | `storytalk` | `rubrics` | `norwegian-wood-ending-correction` | 是 |
| 31 | `2026-10-20T22:00:00+08:00` | `storytalk` | `no-rubrics` | `magic-mountain-nobel-year` | 否 |
| 32 | `2026-10-21T14:00:00+08:00` | `coding` | `no-rubrics` | `sqlite-wal-busy-timeout` | 否 |
| 33 | `2026-10-21T22:15:00+08:00` | `storytalk` | `rubrics` | `norwegian-wood-memory-and-writing` | 是 |
| 34 | `2026-10-22T22:00:00+08:00` | `storytalk` | `no-rubrics` | `beautiful-bouquet-production-info` | 否 |
| 35 | `2026-10-23T14:00:00+08:00` | `coding` | `no-rubrics` | `bash-set-euo-pipefail-trap` | 否 |
