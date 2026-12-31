# Companion Memory · Roadmap

> 我们的核心目标一句话讲明白：**评测 Memory 框架对特定 Topic 的记忆保留与唤醒率（Positive `P`，理想 `100`），以及对非目标内容与浅层对话的综合污染惩罚（Negative `N`，理想 `0`）。**

## 数据观前置约定（三池 + 多 Topic 架构）

- 数据分为三池，**不存在绝对的“垃圾数据”**：
  1. **高质量单主轴（`rubrics/`）**：持续围绕同一垂直 Topic 深入、携带 Rubrics（`storytalk/`、`coding/`、`music/`）；即便含少量跨界亮点（情况 B），原文照样不拆留原池，仅在对应 Probe 上覆写 `"topic"` 引流归属。
  2. **普通浅聊（`no-rubrics/`）**：Simple Data，一问一答、一跳即止，用于检验场间抗写入与防串台能力（严格维持垂直池 `13R : 39N = 1:3.00`）。
  3. **混杂长会话池（`mixed/` · Epoch 3 新增，情况 C 专用）**：单场内天然跨线跳跃、废话流水账与真金决策共生的长会话（不制造模糊 `life/` Topic，也不强行切碎上下文），自带 `in_session_noise` 专测单场内去芜存菁与防废话写入（`N1_intra`）。
- **每条数据在混排时间线中严格只出现一次**；扩充压力靠增加原创样本本身与 Epoch 追加，不靠重复拷贝灌水。
- 面向无上下文新协作 Agent 的架构速览与红线详见 [AGENTS.md](AGENTS.md)。

---

## 分阶段路线图

### Phase 0 · 树骨架与示范 Topic（已完成）
- [x] 建立 `Tree -> Topic(Line) -> Node` 结构与 `scripts/check_bench.py` 校验工具
- [x] 落地首个高质量 Topic 样板 `StoryTalk`（8 个 Node、23 道显/隐性高价值探针）
- [x] 收入第一批编程排错对照样本

### Phase 1 · 口径收紧与 Rubrics 标准上线（已完成）
- [x] 消除“垃圾数据”等失准措辞，明确“高质量 vs 普通”二分法与跨 Topic 干扰定位
- [x] 上线 `docs/rubrics.html`（评分标准与 Rubrics 页面），确立 `Agent 金句结晶` 与 `User 话痨联想` 两类 Highlight 标注标准及 `(P, N)` 双轨计分逻辑

### Phase 2 · 双向对抗混排池、零提示词与基线校准（已完成）
- [x] 补入 `storytalk/no-rubrics/`（12 条）、`coding/no-rubrics/`（12 条）与首批 `coding/rubrics/` 节点
- [x] 落地 `two-pool-round-robin-intact-rubrics-v1` 确定性混排、反向探针 `N3` 与 `Prompt Injection = None` 口径（作答期停用角色卡注入）
- [x] 跑通 `no-memory` / `full-history` / `oracle` 三条基线及全量盲测准入校准

### Phase 3 · 四大真实记忆框架实测与双赛道榜单（基本完成 · v0.2 已上线）
- [x] 免 Docker 本地接入 `memU`、`Hindsight`、`Mem0`、`LCM-X` 四大框架，统一对齐 `Ollama bge-m3` 向量与 `deepseek-flash`
- [x] 上线 **统一 `1,000 tokens` 公平预算主榜** 与 **开箱默认对照榜** 双赛道机制，补全写入/检索/作答延迟与实测计费 Token 统计
- [x] 将网页看板拆分为 `leaderboard.html`（SVG 双赛道总览）、`qa-compare.html`（带过滤器的问答对照）、`whitebox.html` 与 `protocol.html`
- [x] **统一多 Topic 混排与矩阵计分架构升级**：改用“全部 `no-rubrics/` 围绕全部 `rubrics/`”单流混排（`multi-topic-replay.json`，35 场严格一次），一次 `memorize` 后按 Topic 独立结算 `(P_t, N_t)` 敏锐度矩阵
- [x] 首版 **`v0.3` 统一多 Topic 矩阵双赛道榜单** 已上线（`bench/results/v0.3/` & `bench/results/v0.3-default/`，覆盖 StoryTalk + Coding + Music 共 35 场 / 39 题）；接下来继续扩充 `music/no-rubrics/`、`coding/rubrics/` 与更多原创高混淆样本
- [x] 评测流水线 **方案 A（同方案内串行本地 `retrieve` + 并发云端 `answer/judge`）** 已上线；后续扩容的跨框架并行写入 **方案 B** 见 [CONCURRENCY.md](CONCURRENCY.md)

### Phase 3.5 · 严格 1:3 混排、Epoch 增量发榜与单场提纯演进（进行中）
- [x] **Epoch 0（`v0.4`）三域干净基线**：达成 `11R : 33N`（44 场 / 39 题）严格 `1:3.00` 混排，收拢开箱默认单一主榜、实测 Token 账单与三维含水量，冻结 Epoch 0 持久化快照
- [x] **Epoch 1（`v0.5`）+Music 心流声景与 `memU Two-Step` 公平重建**：增量追加 `lofi-adhd-flow-companionship` 与 3 条 `Music no-rubrics`（`12R : 36N` · 48 场 / 44 题），破除 `Music` 100 分同分上限；同时将 `memU` 从读全量正文的 `Direct Full` 重建为两阶段 `DirectTwoStep`（仅看 `filename + chars + description` + 反滚雪球防线，实测 `861 tok` 下 `P=85.2 / N=9.8`），并在网页看板/题库/路线图透明展示各 Epoch 分工
- [x] **Epoch 1 域命名升级（`v0.6`）+ 单遍重跑机制**：引入 `<domain>-<topic>-<anchor>` 前缀聚类、高保真反压扁拆分、显式因果链保持与原语种对齐，落地 `--memorize-only` 与分段存快照仅跑终版 1 次测试，`memU` 提升至 `P=88.4 / N=6.9`（隐性 `88.9` · Music `97.7/6.1` · `877 tok`）
- [x] **Epoch 2（`v0.7`）+StoryTalk 文学纵深对谈与重读纠偏**：增量追加 34 轮《挪威的森林》《雪国》《潮骚》虚无与地面、阿尔卡迪亚双层性及“凉席→坐垫/啤酒/吉他”纠偏（`+1R / +3N` → `13R : 39N = 52 场 / 52 题`），全 7 方案统一 `opencode-go/deepseek-v4.1-flash` 重评（`oracle 95.2/0.0`、`mem0 90.5/89.5`、`lcm-x 89.4/75.2`、`hindsight 89.1/93.8`、`memU 79.0/13.0`）
- [x] **Epoch 2 `memU` 多文件拆建与 5-File 聚合召回（`v0.7.1`）**：在 `memU` 写入侧强制多支线长会话拆分为 2–4 个聚焦同前缀文件并明确写出偏好/范围边界（同步上游 `memU` PR #862），检索侧通过 worker 过采样候选 `segment` 并按文件去重返回 5 个不重复文件，重建 Epoch 0→1→2 重跑全量 52 题：`memU` 从 `P=79.0` 恢复至 **`P=84.3 / N=19.7`**（严格满分率 `61.5% -> 69.2%` · `MAR-*` 由 `53.1%` 跃升至 `87.5%` · `SL-E1` 回 1.0 · 白盒误写入 `N1` 降至 `7.7%` · `1,774 tok`）
- [x] **Epoch 2 接入 `MIRIX` 六组件多智能体记忆框架（`v0.7.2`）**：免 Docker 本地 SQLite 模式接入 `MIRIX`（`MetaMemoryAgent` + Core / Episodic / Semantic / Procedural / Resource / Knowledge Vault），沿用 Epoch 2 同包同模型（`opencode-go/deepseek-v4.1-flash` + Ollama `bge-m3`）跑完 `Epoch 0→1→2` 52 场：`P=87.0`（Coding `95.0` 追平 Oracle · 隐性 `91.3`）、`N=90.6`（`N1=97.4` / `N2=100.0` / `N3=74.4` · `Core` 常驻块 4,423 字与按组件 `limit=10` 拼接致平均召回 `21,002 tok`，写入 `3,115.3s`，检索 `p50=7,844ms`），并上线 `whitebox.html` 六组件白盒拆解视图
- [x] **Epoch 2 接入 MemSearch（`v0.7.3`）**：在 `v0.7.2` 同一数据包上新增原生 Markdown 检索，沿用其余 8 组成绩。52 场会话按 `44 + 4 + 4` 写入，Milvus Lite 累计建库 13.3 秒；`bge-m3`、`top_k=10`、无额外截断，52 题实测 **P=90.1 / N=87.4**，严格满分 40 题，平均召回 6,384 tok。39 场 no-rubrics 全部保留，负向探测中 37 场被召回。见 [成绩摘要](bench/results/v0.7.3/multi_topic_eval_summary.md) 与 [白盒会话原文](docs/whitebox.html)。
- [x] **Epoch 2 接入旧版 `memu-py` 基线与检索策略消融（`v0.7.4`）**：在 `v0.7.3` 同数据包（52 场 / 52 题 · `opencode-go/deepseek-v4.1-flash` + `bge-m3`）补充旧版 `memu-py==1.5.1`（`MemoryService`，`N1=53.8%` / `175` 条原子记忆 / `10` 类固定摘要）合榜，并复用同一份 SQLite 快照完成两组无重写消融：默认基线 **P=36.5 / N=30.1**（`route_intention=True` 导致 `33/52` 题空召回、`N3=0.0%` 假干净、`retrieve p50=1,656 ms`）→ 关意图路由 `always-retrieve` **P=66.8 / N=59.0**（空召回归零、`p50=5,187 ms`、`N3=23.1%`）→ 全关路由与充分性 `pure-rag` **P=71.6 / N=82.0**（`N3=92.3%`、`4,222 tok`、`p50=1,266 ms`）；对比 `memU-cli`（**P=84.3 / N=19.7** · `p50=78 ms` · `1,774 tok`），既量化了默认意图路由导致的 `35.1` 分损失，也分离出结构化 Markdown 与低噪写入带来的 `12.7` 分与 `-62.3` 污染代际差距。见 [主榜摘要](bench/results/v0.7.4/multi_topic_eval_summary.md)、[关意图路由消融](bench/results/v0.7.4-always-retrieve/multi_topic_eval_summary.md) 与 [纯 RAG 消融](bench/results/v0.7.4-pure-rag/multi_topic_eval_summary.md)。
- [ ] **Epoch 3（`v0.8`）+Mixed 单场混杂长会话提纯（第三池语料已入库，待跑评测）**：保持 `StoryTalk / Coding / Music` 垂直 Topic 纯净度（`13R : 39N = 1:3.00`），在 `rubrics/` 与 `no-rubrics/` 之外新增独立第三池 `bench/mixed/`，收编 92 轮外设科普排错混杂消费心理与创作创伤溯源的真实语音长对话（累计 53 场 / 58 题），配套 `in_session_noise` 场内废话审计，专门考验单场高噪上下文内的去芜存菁能力

### Phase 4 · 锐评系列视频与 v1.0 冻结
- [ ] 结合双赛道实测经验与主流 Bench 拆解，发布“Memory Bench 锐评系列”视频
- [ ] 冻结 `v1.0` 数据集、评分规则与公开 Leaderboard
