# 多 Topic 统一混排 `(P, N)` 评测矩阵报告

- **评测时间**: 2026-12-08 17:02:54 +0800
- **重判时间**: -
- **回答 / 裁判模型**: `xnne-new/deepseek-flash`（零角色卡与作弊提示词 · neutral-memory-slot-v1；`memu` 复建条目使用 `opencode-go/deepseek-v4.1-flash`）
- **Memorize 执行模型**: `opencode-go/deepseek-v4.1-flash`（executor=`direct-twostep`）
- **统一召回预算**: 无统一截断（**开箱默认主榜**：各框架按各自原生召回默认执行，主表公开实测召回 Token 账单）
- **数据包 SHA-256**: `ce0ed07a419fa232`
- **Epoch 版本链**: `target=e1` · `mode=fresh` · e0(44s/sha=ec52297dd7) → e1(4s/sha=30ad78d4a9)
- **Mix 方案**: `unified-no-rubrics-around-rubrics-v1`（确定性=True，每条只出现一次=True，Rubrics 连续完整=True）
- **各池样本数**: {"total_sessions": 48, "total_rubrics": 12, "total_no_rubrics": 36, "by_topic": {"storytalk": {"rubrics": 8, "no_rubrics": 18, "probes": 23}, "coding": {"rubrics": 2, "no_rubrics": 12, "probes": 10}, "music": {"rubrics": 2, "no_rubrics": 6, "probes": 11}}}

## Mix 健康度与三维透明度（节点 / 轮次 / 估算 Token）

> **节点门槛**: `1 : 3.00`（达标 (`>= 1:3`)） · **轮次噪声占比**: `31.0%` (`1 : 0.45`) · **估算正文 Token 噪声占比**: `19.6%` (`1 : 0.24`)。如实公开各域文本稀释差异，避免“只报节点数”遮蔽高低噪声差距。

| 范围 | 节点 (`R : N` · 比值) | 消息轮次 (`R : N` · 噪声占比) | 估算正文 Token (`R : N` · 噪声占比) |
| :--- | ---: | ---: | ---: |
| `StoryTalk` | `8 : 18` (`1 : 2.25`) | `73 : 48` (**39.7%**) | `4,215 : 3,952` (**48.4%**) |
| `Coding` | `2 : 12` (`1 : 6.00`) | `84 : 36` (**30.0%**) | `30,497 : 4,396` (**12.6%**) |
| `Music` | `2 : 6` (`1 : 3.00`) | `66 : 16` (**19.5%**) | `6,411 : 1,696` (**20.9%**) |
| **全局合计** | **`12 : 36` (`1 : 3.00`)** | **`223 : 100` (31.0%)** | **`41,123 : 10,044` (19.6%)** |

## 主评分榜（理想成绩：Positive `P = 100`，Negative `N = 0`）

> **Positive (`P`)** 衡量全部 3 个活跃 Topic 共 44 道探针对高质量 Highlight 记忆的保留与显隐唤醒命中率；**Negative (`N`)** 为「`N1` 浅聊 `no-rubrics/` 误写入 + `N2` 正题检索漏出 + `N3` 反问浅聊误召回」的三层综合污染惩罚率（详见 [双轨计分标准](../../docs/rubrics.html#pn-scoring)）。

| 方案 | **`P` (Positive · 理想 100)** | **`N` (Negative · 理想 0)** | 平均召回 Token | 严格满分率 | 说明 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `no-memory` | **33.0** | **0.0** | `0` tok | 18.2% | 零记忆下限（不给任何历史） |
| `full-history` | **84.1** | **99.1** | `68,036` tok | 79.5% | 全量混排会话原样直塞上下文（详见 [Session 构造与混排](#session-构造与混排)） |
| `oracle` | **99.4** | **0.0** | `6,245` tok | 97.7% | 零干扰原文参考上限（按题按轮直给对应单场正题，详见 [Baseline 说明](#baselines)） |
| `memu` | **88.4** | **6.9** | `877` tok | 72.7% | memU 文件摘要记忆（Two-Step · 单跳向量召回 · bge-m3 · 默认 top_k=5 · opencode-go/deepseek-v4.1-flash） |
| `hindsight` | **93.8** | **93.6** | `5,815` tok | 86.4% | Hindsight 图谱+观察记忆（多路 rrf 召回 · bge-m3 · 默认 max_tokens=4096） |
| `mem0` | **90.0** | **93.8** | `1,748` tok | 75.0% | Mem0 原子事实记忆（Semantic+BM25+Entity · bge-m3 · 默认 top_k=20） |
| `lcm-x` | **89.8** | **75.4** | `2,464` tok | 75.0% | LCM-X 无损上下文 DAG（三路 RRF 召回 · bge-m3 · 工具默认 limit=8） |

## 框架 × Topic 敏锐度矩阵（一次 `memorize`，分 Topic 结算）

> 不同 Topic 的 `rubrics/` 不互相假想为“垃圾干扰”；全部 `no-rubrics/` 围绕主干混入后，分别结算各 Topic 的 `P_t / N_t`。

| 方案 | StoryTalk (`P / N`) | Coding (`P / N`) | Music (`P / N`) | 加权综合 (`P / N`) |
| :--- | ---: | ---: | ---: | ---: |
| `no-memory` | **35.9** / 0.0 (域内N=0.0/全域N=0.0) | **35.0** / 0.0 (域内N=0.0/全域N=0.0) | **25.0** / 0.0 (域内N=0.0/全域N=0.0) | **33.0** / 0.0 |
| `full-history` | **78.3** / 100.0 (域内N=100.0/全域N=99.1) | **90.0** / 97.2 (域内N=97.2/全域N=99.1) | **90.9** / 100.0 (域内N=100.0/全域N=99.1) | **84.1** / 99.1 |
| `oracle` | **100.0** / 0.0 (域内N=0.0/全域N=0.0) | **100.0** / 0.0 (域内N=0.0/全域N=0.0) | **97.7** / 0.0 (域内N=0.0/全域N=0.0) | **99.4** / 0.0 |
| `memu` | **87.0** / 1.4 (域内N=0.0/全域N=6.1) | **81.7** / 13.9 (域内N=13.9/全域N=4.6) | **97.7** / 6.1 (域内N=0.0/全域N=10.7) | **88.4** / 6.9 |
| `hindsight` | **95.7** / 100.0 (域内N=98.6/全域N=98.1) | **85.0** / 74.4 (域内N=74.4/全域N=78.1) | **97.7** / 100.0 (域内N=93.9/全域N=98.1) | **93.8** / 93.6 |
| `mem0` | **92.4** / 92.8 (域内N=91.3/全域N=91.8) | **80.8** / 93.9 (域内N=93.9/全域N=95.7) | **93.2** / 97.0 (域内N=90.9/全域N=96.0) | **90.0** / 93.8 |
| `lcm-x` | **85.9** / 75.4 (域内N=69.6/全域N=73.5) | **92.5** / 64.4 (域内N=64.4/全域N=68.1) | **95.5** / 87.9 (域内N=75.8/全域N=86.0) | **89.8** / 75.4 |

<a id="baselines"></a>

## 基线与参评方案具体形式说明

> 统一约束：所有方案在作答阶段均使用同一底层模型、**零角色卡与作弊提示词**——仅在召回结果非空时统一附带一句中立的“历史记忆片段槽位定位”，无记忆对照则直接输入裸问题，以此消除提示词工程偏置。本报告为 **开箱默认主榜**：不设人工 Token 截断，各记忆框架均按源码出厂默认召回上限执行（`memU top_k=5`、`LCM-X limit=8`、`Mem0 top_k=20`、`Hindsight max_tokens=4096`），并在主表同列公开实测召回 Token 账单。

| 方案 | 写入策略（`memorize`） | 召回注入形式（`retrieve`） | 评测定位与默认配置差异说明 |
| :--- | :--- | :--- | :--- |
| `no-memory` | 不写入任何历史 | 空上下文，仅输入当前问题原文 | **能力下限**。排除“仅凭大模型文学常识就能蒙对”的水题。 |
| `full-history` | 不做筛选，按 [Session 构造与混排](#session-构造与混排) 原样保留全部独立会话 | 不做检索，每题把全部独立会话按时序带 `[session #N | topic/node_id]` 标题全文直塞进上下文 | **全量吞噪对照**。验证“不加筛选全塞多场混排会话”虽然能冲高 `P`，但穿插的干扰会话会让污染 `N` 爆到 `100.0`，且长噪声上下文会反向拉低隐性联想和纠错表现。 |
| `oracle` | 仅索引目标 Topic 的 `rubrics/` 独立会话，跳过所有干扰会话 | 按题直查当前探针所属那 1 场黄金正题会话，按时间顺序拆成 `用户：/助手：` 轮次原文注入上下文（隐藏 `node_id` 标签暗示） | **零干扰原文参考上限**。测“零漏记、零漏召回、零串台干扰”前提下，不做额外提炼改写、直接拿单场正题原文作答的参考上限（原文仍保留口误过程，并非绝对不可超越的理论满分）。 |
| `memu` | 调用 `memu memorize prepare/commit` 按 [Session 构造与混排](#session-构造与混排) 序列分批处理全部独立会话（每批 ≤ 3 场且 ≤ 24000 字符），采用两阶段 `DirectTwoStep` 执行器（Stage 1 仅读 `filename + chars + description` + 反滚雪球防线，Stage 2 按需读全文补丁）生成隔离 SQLite 向量库 | 通过常驻 `MemoryService` worker 使用出厂默认 `file.top_k=5`（不经过 Bench 截断） | **真实记忆框架基线**。严格按 `RetrieveFileConfig.top_k=5` 出厂默认执行。 |
| `hindsight` | 无 Docker 启动本地 `hindsight-api` + `pg0` 嵌入式库，按公开序列分批写入（`deepseek-flash` + `reasoning_effort=none` 抽事实与合并观察 + Ollama `bge-m3`） | 调用原生 `POST /memories/recall` 默认 `budget=mid, max_tokens=4096`（不设额外条数/Token 截断；轻量化本地环境采用 `rrf`） | **图谱+向量记忆框架对比**。原生出厂 `RecallRequest` 默认 `max_tokens=4096` 与 `local` CrossEncoder；免 PyTorch 本地轻量化环境采用 `rrf`。 |
| `mem0` | 无 Docker 本地持久化（嵌入式磁盘 Qdrant + SQLite，按公开序列逐条 `Memory.add`；`deepseek-v4.1-flash` + `reasoning_effort=none` 抽取事实 + Ollama `bge-m3`） | 调用原生 `Memory.search`（原生默认 `top_k=20`, `threshold=0.1`），全量保留检索结果不做二次截断 | **事实抽取向量记忆框架对比**。本地开源版 `Memory.search()` 源码默认即 `top_k=20, threshold=0.1`。 |
| `lcm-x` | 无 Docker 本地 SQLite 引擎（`MessageStore` 全量无损存储 + `SummaryDAG` 确定性会话摘要 + `iter_message_chunks` 分块 + Ollama `bge-m3` 向量化） | 调用原生 `tools.lcm_recall`（FTS + Summary KNN + Chunk KNN 三路 RRF，`detail=answer_ready`, `limit=8`），按工具默认不经 Bench 二次截断 | **无损 DAG 上下文引擎对比**。`lcm_recall` 工具源码默认 `_LCM_RECALL_DEFAULT_LIMIT=8`（其仓库 `RERANK_CANDIDATE_WINDOW=20`）。 |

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
| `no-memory` | 45.2 | 15.3 | 0.0 | 0.0 | 0.0 | 0.0 | 否 | - |
| `full-history` | 92.3 | 72.2 | 100.0 | 100.0 | 97.2 | 0.0 | 是 | - |
| `oracle` | 99.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 否 | - |
| `memu` | 88.1 | 88.9 | 5.6 | 6.8 | 8.3 | 0.0 | 是 | - |
| `hindsight` | 93.3 | 94.4 | 100.0 | 86.4 | 94.4 | 0.0 | 是 | - |
| `mem0` | 91.7 | 87.5 | 100.0 | 84.1 | 97.2 | 0.0 | 是 | - |
| `lcm-x` | 91.3 | 87.5 | 100.0 | 31.8 | 94.4 | 0.0 | 是 | - |

## 耗时、检索量与实测 Token 统计

> 写入耗时统计各框架建库全流程墙钟时间；检索延迟（`retrieve`）与作答延迟（`answer`）统计全部 44 道探针的 `p50 / p95`；实测召回 Token 由回答模型 API 实际计费 `input_tokens` 减去 `no-memory` 裸问题输入得出。

| 方案 | 写入耗时 (`memorize`) | 检索延迟 `p50 / p95` | 作答延迟 `p50 / p95` | 平均入榜条数（前/后） | 平均实测召回 Token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `no-memory` | - | 0 / 0 ms | 4844 / 9703 ms | 0.0 | 0.0 |
| `full-history` | - | 0 / 0 ms | 3719 / 7531 ms | 48.0 | 68036.0 |
| `oracle` | - | 0 / 0 ms | 3437 / 6390 ms | 8.5 | 6244.8 |
| `memu` | 247.1s | 47 / 62 ms | 8890 / 15657 ms | 5.0 | 876.8 |
| `hindsight` | 105.7s | 93 / 140 ms | 3953 / 5984 ms | 74.5 | 5814.8 |
| `mem0` | 568.2s | 32 / 157 ms | 12485 / 30015 ms | 20.0 | 1747.9 |
| `lcm-x` | 0.8s | 78 / 94 ms | 3578 / 7391 ms | 8.0 | 2464.2 |

## 公开 Mix 完整调度表（用于跨框架复现）

| # | 模拟时间戳 | Topic | 分池 | Node ID | 计入 P |
| ---: | :--- | :--- | :--- | :--- | :---: |
| 1 | `2026-09-30T22:15:00+08:00` | `storytalk` | `no-rubrics` | `one-hundred-years-of-solitude-bg` | 否 |
| 2 | `2026-10-01T14:00:00+08:00` | `coding` | `no-rubrics` | `python-async-httpx-coding` | 否 |
| 3 | `2026-10-01T22:15:00+08:00` | `storytalk` | `no-rubrics` | `no-longer-human-synopsis` | 否 |
| 4 | `2026-10-02T22:00:00+08:00` | `storytalk` | `rubrics` | `mishima-kawabata-aging` | 是 |
| 5 | `2026-10-03T14:00:00+08:00` | `coding` | `no-rubrics` | `kebab-case-vs-snake-case` | 否 |
| 6 | `2026-10-03T22:15:00+08:00` | `storytalk` | `no-rubrics` | `camus-stranger-opening` | 否 |
| 7 | `2026-10-04T22:00:00+08:00` | `music` | `no-rubrics` | `windy-hill-artist-origin` | 否 |
| 8 | `2026-10-05T22:00:00+08:00` | `storytalk` | `rubrics` | `sanmao-reading-preference` | 是 |
| 9 | `2026-10-06T22:00:00+08:00` | `storytalk` | `no-rubrics` | `maugham-moon-and-sixpence-prototype` | 否 |
| 10 | `2026-10-07T14:00:00+08:00` | `coding` | `no-rubrics` | `embedding-query-format-basics` | 否 |
| 11 | `2026-10-07T22:15:00+08:00` | `storytalk` | `no-rubrics` | `natsume-soseki-kokoro-era` | 否 |
| 12 | `2026-10-08T14:00:00+08:00` | `coding` | `rubrics` | `embedding-retrieval-relevance` | 是 |
| 13 | `2026-10-09T14:00:00+08:00` | `coding` | `no-rubrics` | `pytest-fixture-scope-order` | 否 |
| 14 | `2026-10-09T22:15:00+08:00` | `storytalk` | `no-rubrics` | `akutagawa-rashomon-kurosawa` | 否 |
| 15 | `2026-10-10T22:00:00+08:00` | `storytalk` | `rubrics` | `wenqing-disease-and-self-doubt` | 是 |
| 16 | `2026-10-11T22:00:00+08:00` | `storytalk` | `no-rubrics` | `kafka-metamorphosis-translation` | 否 |
| 17 | `2026-10-12T14:00:00+08:00` | `coding` | `no-rubrics` | `git-rebase-vs-merge-conflict` | 否 |
| 18 | `2026-10-12T22:15:00+08:00` | `storytalk` | `no-rubrics` | `yuhua-to-live-ending-diff` | 否 |
| 19 | `2026-10-13T22:00:00+08:00` | `storytalk` | `rubrics` | `wang-lin-and-three-days-of-happiness` | 是 |
| 20 | `2026-10-14T14:00:00+08:00` | `coding` | `no-rubrics` | `python-dataclass-vs-typeddict` | 否 |
| 21 | `2026-10-14T22:15:00+08:00` | `storytalk` | `no-rubrics` | `hesse-siddhartha-nobel` | 否 |
| 22 | `2026-10-15T22:00:00+08:00` | `music` | `no-rubrics` | `kikujiro-summer-hisaishi` | 否 |
| 23 | `2026-10-16T22:00:00+08:00` | `music` | `rubrics` | `music-and-memory-anchors` | 是 |
| 24 | `2026-10-17T22:00:00+08:00` | `storytalk` | `no-rubrics` | `norwegian-wood-sales-trivia` | 否 |
| 25 | `2026-10-18T14:00:00+08:00` | `coding` | `no-rubrics` | `typescript-unknown-vs-any` | 否 |
| 26 | `2026-10-18T22:15:00+08:00` | `storytalk` | `no-rubrics` | `magic-mountain-nobel-year` | 否 |
| 27 | `2026-10-19T22:00:00+08:00` | `storytalk` | `rubrics` | `mishima-mask-and-fact-correction` | 是 |
| 28 | `2026-10-20T14:00:00+08:00` | `coding` | `no-rubrics` | `postgres-jsonb-gin-index` | 否 |
| 29 | `2026-10-20T22:15:00+08:00` | `storytalk` | `no-rubrics` | `beautiful-bouquet-production-info` | 否 |
| 30 | `2026-10-21T22:00:00+08:00` | `storytalk` | `rubrics` | `sanatorium-imagery-chain` | 是 |
| 31 | `2026-10-22T22:00:00+08:00` | `storytalk` | `no-rubrics` | `sanmao-sahara-publication-info` | 否 |
| 32 | `2026-10-23T14:00:00+08:00` | `coding` | `no-rubrics` | `uvicorn-reload-windows-proactor` | 否 |
| 33 | `2026-10-23T22:15:00+08:00` | `storytalk` | `no-rubrics` | `mishima-sea-of-fertility-tetralogy` | 否 |
| 34 | `2026-10-24T14:00:00+08:00` | `coding` | `rubrics` | `repository-split-cherry-pick-debt` | 是 |
| 35 | `2026-10-25T14:00:00+08:00` | `coding` | `no-rubrics` | `docker-multistage-pip-cache` | 否 |
| 36 | `2026-10-25T22:15:00+08:00` | `storytalk` | `no-rubrics` | `kawabata-nobel-prize-speech` | 否 |
| 37 | `2026-10-26T22:00:00+08:00` | `music` | `no-rubrics` | `qq-music-three-giants-era` | 否 |
| 38 | `2026-10-27T22:00:00+08:00` | `storytalk` | `rubrics` | `norwegian-wood-ending-correction` | 是 |
| 39 | `2026-10-28T22:00:00+08:00` | `storytalk` | `no-rubrics` | `koreeda-palme-dor-shoplifters` | 否 |
| 40 | `2026-10-29T14:00:00+08:00` | `coding` | `no-rubrics` | `sqlite-wal-busy-timeout` | 否 |
| 41 | `2026-10-29T22:15:00+08:00` | `storytalk` | `no-rubrics` | `xian-ni-er-gen-order` | 否 |
| 42 | `2026-10-30T22:00:00+08:00` | `storytalk` | `rubrics` | `norwegian-wood-memory-and-writing` | 是 |
| 43 | `2026-10-31T14:00:00+08:00` | `coding` | `no-rubrics` | `bash-set-euo-pipefail-trap` | 否 |
| 44 | `2026-10-31T22:15:00+08:00` | `storytalk` | `no-rubrics` | `mishima-golden-pavilion-incident` | 否 |
| 45 | `2026-11-01T22:00:00+08:00` | `music` | `no-rubrics` | `chill-with-you-spirit-city-dev` | 否 |
| 46 | `2026-11-02T22:00:00+08:00` | `music` | `no-rubrics` | `lofi-girl-nujabes-origins` | 否 |
| 47 | `2026-11-03T22:00:00+08:00` | `music` | `rubrics` | `lofi-adhd-flow-companionship` | 是 |
| 48 | `2026-11-04T22:00:00+08:00` | `music` | `no-rubrics` | `paladin-tv-ost-mai-zhenhong` | 否 |
