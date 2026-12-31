# 多 Topic 统一混排 `(P, N)` 评测矩阵报告

- **评测时间**: 2026-12-31 15:29:57 +0800
- **重判时间**: -
- **回答 / 裁判模型**: `opencode-go/deepseek-v4.1-flash`（零角色卡与作弊提示词 · neutral-memory-slot-v1）
- **Memorize 执行模型**: `opencode-go/deepseek-v4.1-flash`（executor=`direct-twostep`）
- **统一召回预算**: 无统一截断（**开箱默认主榜**：各框架按各自原生召回默认执行，主表公开实测召回 Token 账单）
- **数据包 SHA-256**: `45f8832e774e9f3b`
- **Epoch 版本链**: `target=e2` · `mode=skip` · e0(44s/sha=ec52297dd7) → e1(4s/sha=30ad78d4a9) → e2(4s/sha=0b64d71234)
- **Mix 方案**: `unified-no-rubrics-around-rubrics-v1`（确定性=True，每条只出现一次=True，Rubrics 连续完整=True）
- **各池样本数**: {"total_sessions": 52, "total_rubrics": 13, "total_no_rubrics": 39, "by_topic": {"storytalk": {"rubrics": 9, "no_rubrics": 21, "probes": 31}, "coding": {"rubrics": 2, "no_rubrics": 12, "probes": 10}, "music": {"rubrics": 2, "no_rubrics": 6, "probes": 11}}}

## Mix 健康度与三维透明度（节点 / 轮次 / 估算 Token）

> **节点门槛**: `1 : 3.00`（达标 (`>= 1:3`)） · **轮次噪声占比**: `30.4%` (`1 : 0.44`) · **估算正文 Token 噪声占比**: `18.5%` (`1 : 0.23`)。如实公开各域文本稀释差异，避免“只报节点数”遮蔽高低噪声差距。

| 范围 | 节点 (`R : N` · 比值) | 消息轮次 (`R : N` · 噪声占比) | 估算正文 Token (`R : N` · 噪声占比) |
| :--- | ---: | ---: | ---: |
| `StoryTalk` | `9 : 21` (`1 : 2.33`) | `107 : 60` (**35.9%**) | `10,197 : 4,577` (**31.0%**) |
| `Coding` | `2 : 12` (`1 : 6.00`) | `84 : 36` (**30.0%**) | `30,497 : 4,396` (**12.6%**) |
| `Music` | `2 : 6` (`1 : 3.00`) | `66 : 16` (**19.5%**) | `6,411 : 1,696` (**20.9%**) |
| **全局合计** | **`13 : 39` (`1 : 3.00`)** | **`257 : 112` (30.4%)** | **`47,105 : 10,669` (18.5%)** |

## 主评分榜（理想成绩：Positive `P = 100`，Negative `N = 0`）

> **Positive (`P`)** 衡量全部 3 个活跃 Topic 共 52 道探针对高质量 Highlight 记忆的保留与显隐唤醒命中率；**Negative (`N`)** 为「`N1` 浅聊 `no-rubrics/` 误写入 + `N2` 正题检索漏出 + `N3` 反问浅聊误召回」的三层综合污染惩罚率（详见 [双轨计分标准](../../docs/rubrics.html#pn-scoring)）。

| 方案 | **`P` (Positive · 理想 100)** | **`N` (Negative · 理想 0)** | 平均召回 Token | 严格满分率 | 说明 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `no-memory` | **24.0** | **0.0** | `0` tok | 5.8% | 零记忆下限（不给任何历史） |
| `full-history` | **91.3** | **99.1** | `74,889` tok | 86.5% | 全量混排会话原样直塞上下文（详见 [Session 构造与混排](#session-构造与混排)） |
| `oracle` | **95.2** | **0.0** | `6,258` tok | 88.5% | 零干扰原文参考上限（按题按轮直给对应单场正题，详见 [Baseline 说明](#baselines)） |
| `memu` | **84.3** | **19.7** | `1,774` tok | 69.2% | memU 文件摘要记忆（Two-Step · 单跳向量召回 · bge-m3 · 默认 top_k=5 文件） |
| `memu-py` | **71.6** | **82.0** | `4,222` tok | 40.4% | memu-py 纯 RAG 消融（MemoryService rag · route=关 · suff=关 · bge-m3 · top_k=5/层） |
| `hindsight` | **89.1** | **93.8** | `5,437` tok | 71.2% | Hindsight 图谱+观察记忆（多路 rrf 召回 · bge-m3 · 默认 max_tokens=4096） |
| `mem0` | **90.5** | **89.5** | `1,731` tok | 82.7% | Mem0 原子事实记忆（Semantic+BM25+Entity · bge-m3 · 默认 top_k=20） |
| `lcm-x` | **89.4** | **75.2** | `2,348` tok | 78.8% | LCM-X 无损上下文 DAG（三路 RRF 召回 · bge-m3 · 工具默认 limit=8） |
| `mirix` | **87.0** | **90.6** | `21,002` tok | 73.1% | MIRIX 六组件多智能体记忆（SQLite · bge-m3 · 默认 limit=10/组件） |
| `memsearch` | **90.1** | **87.4** | `6,384` tok | 76.9% | MemSearch（Markdown · Milvus Lite · bge-m3 · top_k=10） |

## 框架 × Topic 敏锐度矩阵（一次 `memorize`，分 Topic 结算）

> 不同 Topic 的 `rubrics/` 不互相假想为“垃圾干扰”；全部 `no-rubrics/` 围绕主干混入后，分别结算各 Topic 的 `P_t / N_t`。

| 方案 | StoryTalk (`P / N`) | Coding (`P / N`) | Music (`P / N`) | 加权综合 (`P / N`) |
| :--- | ---: | ---: | ---: | ---: |
| `no-memory` | **26.6** / 0.0 (域内N=0.0/全域N=0.0) | **20.0** / 0.0 (域内N=0.0/全域N=0.0) | **20.5** / 0.0 (域内N=0.0/全域N=0.0) | **24.0** / 0.0 |
| `full-history` | **88.7** / 100.0 (域内N=100.0/全域N=99.1) | **97.5** / 97.2 (域内N=97.2/全域N=99.1) | **93.2** / 100.0 (域内N=100.0/全域N=99.1) | **91.3** / 99.1 |
| `oracle` | **94.4** / 0.0 (域内N=0.0/全域N=0.0) | **95.0** / 0.0 (域内N=0.0/全域N=0.0) | **97.7** / 0.0 (域内N=0.0/全域N=0.0) | **95.2** / 0.0 |
| `memu` | **83.1** / 2.2 (域内N=0.0/全域N=9.0) | **73.3** / 42.8 (域内N=42.8/全域N=30.2) | **97.7** / 38.9 (域内N=29.8/全域N=40.2) | **84.3** / 19.7 |
| `memu-py` | **71.8** / 79.4 (域内N=65.4/全域N=82.0) | **57.5** / 83.3 (域内N=83.3/全域N=82.0) | **84.1** / 88.9 (域内N=85.9/全域N=82.0) | **71.6** / 82.0 |
| `hindsight` | **86.3** / 100.0 (域内N=93.5/全域N=98.3) | **85.8** / 71.1 (域内N=71.1/全域N=75.0) | **100.0** / 100.0 (域内N=90.9/全域N=98.3) | **89.1** / 93.8 |
| `mem0` | **93.5** / 87.1 (域内N=84.9/全域N=86.2) | **80.8** / 93.9 (域内N=93.9/全域N=95.8) | **90.9** / 93.9 (域内N=87.9/全域N=93.1) | **90.5** / 89.5 |
| `lcm-x` | **86.3** / 74.2 (域内N=69.9/全域N=72.5) | **90.0** / 64.4 (域内N=64.4/全域N=68.3) | **97.7** / 90.9 (域内N=78.8/全域N=89.2) | **89.4** / 75.2 |
| `mirix` | **84.7** / 88.9 (域内N=88.9/全域N=90.6) | **95.0** / 94.4 (域内N=94.4/全域N=90.6) | **86.4** / 88.9 (域内N=88.9/全域N=90.6) | **87.0** / 90.6 |
| `memsearch` | **90.3** / 90.3 (域内N=83.9/全域N=88.6) | **80.8** / 67.8 (域内N=67.8/全域N=71.6) | **97.7** / 100.0 (域内N=84.8/全域N=98.3) | **90.1** / 87.4 |

<a id="baselines"></a>

## 基线与参评方案具体形式说明

> 统一约束：所有方案在作答阶段均使用同一底层模型、**零角色卡与作弊提示词**——仅在召回结果非空时统一附带一句中立的“历史记忆片段槽位定位”，无记忆对照则直接输入裸问题，以此消除提示词工程偏置。本报告为 **开箱默认主榜**：不设人工 Token 截断，各记忆框架均按源码出厂默认召回上限执行（`memU top_k=5`、`LCM-X limit=8`、`Mem0 top_k=20`、`Hindsight max_tokens=4096`），并在主表同列公开实测召回 Token 账单。

| 方案 | 写入策略（`memorize`） | 召回注入形式（`retrieve`） | 评测定位与默认配置差异说明 |
| :--- | :--- | :--- | :--- |
| `no-memory` | 不写入任何历史 | 空上下文，仅输入当前问题原文 | **能力下限**。排除“仅凭大模型文学常识就能蒙对”的水题。 |
| `full-history` | 不做筛选，按 [Session 构造与混排](#session-构造与混排) 原样保留全部独立会话 | 不做检索，每题把全部独立会话按时序带 `[session #N | topic/node_id]` 标题全文直塞进上下文 | **全量吞噪对照**。验证“不加筛选全塞多场混排会话”虽然能冲高 `P`，但穿插的干扰会话会让污染 `N` 爆到 `100.0`，且长噪声上下文会反向拉低隐性联想和纠错表现。 |
| `oracle` | 仅索引目标 Topic 的 `rubrics/` 独立会话，跳过所有干扰会话 | 按题直查当前探针所属那 1 场黄金正题会话，按时间顺序拆成 `用户：/助手：` 轮次原文注入上下文（隐藏 `node_id` 标签暗示） | **零干扰原文参考上限**。测“零漏记、零漏召回、零串台干扰”前提下，不做额外提炼改写、直接拿单场正题原文作答的参考上限（原文仍保留口误过程，并非绝对不可超越的理论满分）。 |
| `memu` | 调用 `memu memorize prepare/commit` 按 [Session 构造与混排](#session-构造与混排) 序列分批处理全部独立会话（每批 ≤ 3 场且 ≤ 24000 字符），采用两阶段 `DirectTwoStep` 执行器（Stage 1 仅读 `filename + chars + description` + 多支线拆建 / 明确立场 / 反滚雪球防线，Stage 2 按需读全文补丁）生成隔离 SQLite 向量库 | 通过常驻 `MemoryService` worker 过采样 `segment` 候选并按文件聚合去重为默认 `top_k=5` 个独立文件（≤1500 字给完整正文，超长取前 2 段，不经过 Bench 截断） | **真实记忆框架基线**。保持 `top_k=5` 出厂档位但避免单文件多片段挤占兄弟文件名额。 |
| `memu-py` | 无 Docker 本地 SQLite（旧版 `memu-py==1.5.1` `MemoryService.memorize`：LLM 切分预处理 + `profile/event` 抽取 + 10 类预置摘要更新；`deepseek-v4.1-flash` + Ollama `bge-m3`） | 调用原生 `MemoryService.retrieve(method=rag)`（`route_intention=False` + `sufficiency_check=False` + category/item/resource `top_k=5`），保留原生检索返回不做二次截断 | **旧版 memU (`memu-py`) 原生对照基线**。用于量化对比新代 `memU-cli` 相对于旧版 `memu-py` 在效果、延迟与 Token 上的代际差异。 |
| `hindsight` | 无 Docker 启动本地 `hindsight-api` + `pg0` 嵌入式库，按公开序列分批写入（`deepseek-v4.1-flash` + `reasoning_effort=none` 抽事实与合并观察 + Ollama `bge-m3`） | 调用原生 `POST /memories/recall` 默认 `budget=mid, max_tokens=4096`（不设额外条数/Token 截断；轻量化本地环境采用 `rrf`） | **图谱+向量记忆框架对比**。原生出厂 `RecallRequest` 默认 `max_tokens=4096` 与 `local` CrossEncoder；免 PyTorch 本地轻量化环境采用 `rrf`。 |
| `mem0` | 无 Docker 本地持久化（嵌入式磁盘 Qdrant + SQLite，按公开序列逐条 `Memory.add`；`deepseek-v4.1-flash` + `reasoning_effort=none` 抽取事实 + Ollama `bge-m3`） | 调用原生 `Memory.search`（原生默认 `top_k=20`, `threshold=0.1`），全量保留检索结果不做二次截断 | **事实抽取向量记忆框架对比**。本地开源版 `Memory.search()` 源码默认即 `top_k=20, threshold=0.1`。 |
| `memsearch` | 每会话 Markdown，原生 `index_file` 写入 Milvus Lite（Ollama `bge-m3`） | 原生 `search(question, top_k=10)` | 原文分块检索，无 LLM 摘要。 |
| `lcm-x` | 无 Docker 本地 SQLite 引擎（`MessageStore` 全量无损存储 + `SummaryDAG` 确定性会话摘要 + `iter_message_chunks` 分块 + Ollama `bge-m3` 向量化） | 调用原生 `tools.lcm_recall`（FTS + Summary KNN + Chunk KNN 三路 RRF，`detail=answer_ready`, `limit=20`），按工具默认不经 Bench 二次截断 | **无损 DAG 上下文引擎对比**。`lcm_recall` 工具源码默认 `_LCM_RECALL_DEFAULT_LIMIT=8`（其仓库 `RERANK_CANDIDATE_WINDOW=20`）。 |
| `mirix` | 无 Docker 本地 SQLite 引擎（`mirix.server.rest_api` + `MetaMemoryAgent` 六组件分工写入；`deepseek-v4.1-flash` + `chaining=True` + Ollama `bge-m3`） | 调用原生 `POST /memory/retrieve/conversation`（LLM 抽主题 + 默认 `limit=10` 返回 Core / Episodic(relevant+recent) / Semantic / Procedural / Resource / Knowledge Vault），全量保留六组件召回不做二次截断 | **六组件多智能体记忆框架对比**。按源码 `MirixClient.add(chaining=True)` 与 `retrieve_with_conversation(limit=10)` 出厂默认运行（关闭 Neo4j/Redis，本地 SQLite 持久化）。 |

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
| `no-memory` | 28.4 | 18.5 | 0.0 | 0.0 | 0.0 | 20.0 | 否 | - |
| `full-history` | 96.6 | 84.8 | 100.0 | 100.0 | 97.4 | 0.0 | 是 | - |
| `oracle` | 97.4 | 92.4 | 0.0 | 0.0 | 0.0 | 0.0 | 否 | - |
| `memu` | 84.8 | 83.7 | 7.7 | 38.5 | 12.8 | 0.0 | 是 | - |
| `memu-py` | 69.8 | 73.9 | 53.8 | 100.0 | 92.3 | 0.0 | 是 | - |
| `hindsight` | 91.7 | 85.9 | 100.0 | 86.5 | 94.9 | 0.0 | 是 | - |
| `mem0` | 91.7 | 89.1 | 100.0 | 71.2 | 97.4 | 0.0 | 是 | - |
| `lcm-x` | 92.2 | 85.9 | 100.0 | 30.8 | 94.9 | 0.0 | 是 | - |
| `mirix` | 83.6 | 91.3 | 97.4 | 100.0 | 74.4 | 0.0 | 是 | - |
| `memsearch` | 94.3 | 84.8 | 100.0 | 67.3 | 94.9 | 0.0 | 是 | - |

## 耗时、检索量与实测 Token 统计

> 写入耗时统计各框架建库全流程墙钟时间；检索延迟（`retrieve`）与作答延迟（`answer`）统计全部 52 道探针的 `p50 / p95`；实测召回 Token 由回答模型 API 实际计费 `input_tokens` 减去 `no-memory` 裸问题输入得出。

| 方案 | 写入耗时 (`memorize`) | 检索延迟 `p50 / p95` | 作答延迟 `p50 / p95` | 平均召回条数 | 平均实测召回 Token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `no-memory` | - | 0 / 0 ms | 10203 / 17859 ms | 0.0 | 0.0 |
| `full-history` | - | 0 / 0 ms | 9062 / 15469 ms | 52.0 | 74889.0 |
| `oracle` | - | 0 / 0 ms | 7172 / 15641 ms | 9.8 | 6257.8 |
| `memu` | 365.7s | 78 / 172 ms | 6328 / 14672 ms | 5.0 | 1774.4 |
| `memu-py` | 461.4s | 1266 / 1500 ms | 5640 / 9203 ms | 15.0 | 4222.3 |
| `hindsight` | 1199.1s | 93 / 110 ms | 7297 / 13172 ms | 65.1 | 5436.9 |
| `mem0` | 60.7s | 47 / 94 ms | 7687 / 11985 ms | 20.0 | 1731.0 |
| `lcm-x` | 1.4s | 63 / 79 ms | 7391 / 13390 ms | 8.0 | 2347.7 |
| `mirix` | 3115.3s | 7844 / 9673 ms | 12681 / 19758 ms | 44.2 | 21001.7 |
| `memsearch` | 13.3s | 31 / 94 ms | 6594 / 13031 ms | 10.0 | 6383.9 |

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
| 49 | `2026-11-05T22:00:00+08:00` | `storytalk` | `no-rubrics` | `paris-review-writers-at-work-series` | 否 |
| 50 | `2026-11-06T22:00:00+08:00` | `storytalk` | `no-rubrics` | `shiosai-kamishima-film-adaptations` | 否 |
| 51 | `2026-11-07T22:00:00+08:00` | `storytalk` | `rubrics` | `murakami-arcadia-and-reread` | 是 |
| 52 | `2026-11-08T22:00:00+08:00` | `storytalk` | `no-rubrics` | `hear-the-wind-sing-gunzo-debut` | 否 |
