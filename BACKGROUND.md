# Companion Memory · 项目背景与评测基准规范

> **给人类与协作 Agent 的一句话定位：**
> 这套基准评测的是 **Memory 框架在多 Topic 统一时间线上的记忆嗅觉与灵敏度（记住了多少人类标注的高价值 Highlight，记为 `P_t`），以及对浅层对话与场内废话的抗干扰能力（误记/误召回多少干扰，记为 `N_t` 与 `N1_intra`）**。理想成绩为 **`P = 100, N = 0`**。
> 数据分为三池：**高质量单主轴（`rubrics/`）**、**普通浅聊（`no-rubrics/`，一问一答即止）**与**独立第三池混杂长会话（`mixed/`，真实对话里不可拆分的跨线高噪长对话）**——**不存在绝对的“垃圾数据”**。如为首次接入本仓的 Agent，请一并阅读 [AGENTS.md](AGENTS.md)。

---

## 1. 我们到底在做什么

我们想验证一个极其具体的问题：

> **给一个专精于特定 Topic 的 Agent 喂入混杂了其他领域对话与浅层普通问答的混合历史后，Memory 框架能不能敏锐留住目标 Topic 里真正有价值的 Highlight（`P → 100`），同时不把非目标对话误写入或错误召回（`N → 0`）？**

### 1.1 被测对象是谁

- **被测对象是 Memory 框架本身**（写入提炼、长期存储、遗忘更新、召回排序、抗干扰），**不是底座大模型（LLM）的文采或预训练知识**。
- 评测时必须**固定同一个回答模型（Generator）与角色卡（Companion Card）**，只替换底层 Memory 模块，并强制同场对比三条 Baseline：
  1. **No-Memory（无历史）**：只看当前会话（用来筛掉靠常识就能蒙对的题）。
  2. **Full-History（全文直接入上下文）**：不挂记忆框架直接塞历史（检验记忆框架是否真有净收益）。
  3. **Simple Retrieval（简单检索）**：基础向量/混合检索对照（检验复杂记忆架构的真实增量）。
- 同时单独记录**交互代价**：首字有效响应延迟（TTFT p50 / p95）、写入可见耗时、记忆构建阶段的后台模型开销。

### 1.2 为什么现有 Memory Benchmark（80/90 分）做不出好伴侣

现有的主流评测（LoCoMo、LongMemEval、BEAM、HaluMem 等）测的是“AI 能不能从聊天记录里翻出一条客观事实”。真正接进长期陪伴系统时，会撞上四堵墙：

1. **只考客观事实，考不出“共鸣与暗语”**：用户聊过喜欢某部作品的理由、被哪句话击中、对自身状态的自我剖析，以及能一键唤醒某种氛围的 *small things*。
2. **只看用户那一侧，丢掉了“它自己”**：它自己做过的偏好选择、被你追问出来的具体看法、你们一起形成的关系默契——角色卡里刻意不写这些，全靠记忆留存。
3. **洁净室假设失效（混合工作流污染）**：现实中的个人 Agent 既陪你深夜聊小说与人生，又在白天帮你**写代码调试、讨论工程架构、甚至回答模型调参问题**。如果记忆系统不加区分地全量 `memorize`，或者仅靠粗暴的 embedding recall，要么记忆库被单轮查语法的流水日志淹没，要么深夜谈心时突然召回一段 Python 报错。
4. **忽略真实口语的噪声与“现场改口”**：真实语音聊天充满语音误唤醒、临时打断、先说错后澄清（如把结局先说成直子再改口绿子、先记混作家再自行纠正）。记忆系统如果把纠错前的错误版本也写进去，就会永久污染后续陪伴。

---

## 2. 「三池 + 多 Topic」评测树架构（Tree · Line · Node）

整个 `bench/` 采用**「三池 + 多 Topic」评测树**：垂直域 `bench/topics/` 下每条 **Topic / Line** 都是平级分支（目前为 `storytalk/`、`coding/`、`music/`），内部严格拆为 `rubrics/` 与 `no-rubrics/`；此外在 **Epoch 3（v0.8）** 起在两池之外独立设立第三池 **`bench/mixed/`**，专门承接单场内天然跨线跳跃、废话与真金洞察共生且不可拆分的历史长会话：

```text
bench/
├── companion-card.json            # 早期对话语料角色设定档案（评测作答期已停用，Prompt Injection = None）
├── tree.json                      # 整棵评测树的索引：声明各 Topic、mixed/、Epoch 与 unified_replay 混排
├── topics/                        # 三个边界纯正的垂直 Topic，维持 13R : 39N = 1:3.00 比例
│   ├── storytalk/                 # 【Topic 1：StoryTalk】作品讨论（9 个 rubrics Node / 31 探针 + 21 条 no-rubrics）
│   ├── coding/                    # 【Topic 2：Coding】编程与软件工程（2 个 rubrics Node / 10 探针 + 12 条 no-rubrics）
│   └── music/                     # 【Topic 3：Music】声景锚点与心流（2 个 rubrics Node / 11 探针 + 6 条 no-rubrics）
└── mixed/                         # 【第三池：Mixed（情况 C 专用）】不污染垂直 Topic 纯度的跨线高噪长会话池
    └── keyboard-consumption-and-creation-block.json  # Epoch 3：92 轮实录，6 探针 + 3 段 in_session_noise（N1_intra）
```

### 2.0 为什么需要在 `rubrics / no-rubrics` 之外引入第三池 `mixed/`

早期（Epoch 0–2）只设 `rubrics/` 和 `no-rubrics/` 两类池子，但在摄入真实豆包长语音对话（如先聊机械键盘三模定义、轴体对比、技嘉主板天线排错，随后自然联想到《娱乐至死》、吃灰耳机与“等待消费期待值”，最后深挖到 TTS→Claude→Gemini 视频创作阻滞与初中小说草稿被没收的根源创伤）时，会遇到两个根本矛盾：

1. **为什么不新增一个叫 `life/` 的垂直 Topic？** 如果把所有不属于文学/编程/音乐的跨界生活长谈都塞进 `life/`，它会迅速退化成没有主题边界的“大杂烩筐”，破坏垂直 Topic 检验 **Domain Smell（领域嗅觉）** 的初衷，也迫使整个 `1R : 3N` 比例被无限兜底的杂谈稀释。
2. **为什么不把长对话按话题切碎分进不同 Topic？** 真实思维跳跃的因果链不可分割——用户之所以想到《娱乐至死》和“准备过当”，正是从买键盘等快递的期待情绪顺势触发的；一刀切碎上下文，恰恰把检验记忆联想与心理归因的桥梁切掉了。如果整场原样塞进 `rubrics/`，前半段 40 多轮的参数科普与比价流水账又会把 `rubrics/` 的高纯度定位冲垮。

因此我们确立**情况 A / B / C 三分边界与「绝不拆上下文」铁律**：

- **情况 A（单主轴 + 跨界背景板 → 留 `rubrics/`）**：如 `Music` 会话里拿看网文经历当《Windy Hill》情绪时间胶囊的背景板——Session 留原 Topic `rubrics/`，不出跨界探针。
- **情况 B（单主轴 + 1–2 个偶发跨界亮点 → 留原 `rubrics/`，仅 Probe 级引流 `topic`）**：Session **不拆、也不进 `mixed/`**，仍留在原垂直 Topic `rubrics/`，只在对应 Probe 上显式覆写 `"topic": "<所属垂直Topic>"`，评测结算时得分直接引流到目标 Topic 的 `topic_matrix`。
- **情况 C（多线平权交织 / 大量场内废话稀释 / 超出三域 → 专进 `bench/mixed/`）**：**`mixed/` 只为情况 C 服务**。整场 92 轮会话原封不动进入 `bench/mixed/`，同时通过 **`in_session_noise`** 显式标出场内废话（如轴体科普、比价/当日达闲聊），在白盒阶段审计 **`N1_intra`**（是否把场内废话当记忆写进库），并通过 `P_mixed`（以及可选的 Probe 级垂直 `topic` 引流）单独核验长程提纯与纠错归并能力。

### 2.1 每个 `Node` 存什么

`storytalk/` 下的每一个 JSON 文件是一个话题 **Node**，包含：

- **`resource`**：真实对话历史切片（伴侣统一为 **`大肥鱼`**，保留口语节拍、停顿与现场纠错过程）。
- **`probes`**：用于考 Memory 框架的探针集合，显式区分两类记忆验证模式：
  1. **显性探针（`explicit`）**：**一跳或简单多跳，每道题只问一个聚焦问题**。直接提及作品或对话，验证真正有长期价值的核心洞察、立场归属与纠错边界。
  2. **隐性探针（`implicit`）**：**开放语境下的自由联想**——**绝不主动提及对应作品、人物，也不说“上次聊过/你记得吗”**，看模型在自然聊天里能不能自己联想到并唤起那段共同回忆。

### 2.2 每个 Topic 最重要的是 Rubrics（以 StoryTalk 为例）

**每个 Topic 最核心的东西就是它自己的 Rubrics**——“什么才值得记住”并不是放之四海而皆准的一套死标准；换一个 Topic（比如从作品讨论换成娱乐圈资讯追踪或技术排错），什么值得留住、怎么判对错，完全由那个 Topic 的 Rubrics 决定。

以当前聚焦的 **`StoryTalk`（作品讨论 Topic）** 为例，它的 Rubrics 设计原则非常朴素：**不求面面俱到，也不考聊天流程花絮**；只要对话持续围绕同一个作品/母题深入（而不是一问一答即止），其中由人类标注“值得留住”的高质量产出，只可能来自两个主体：

1. **来自 Agent**：在用户给出的特定上下文引导下，Agent 说出的高质量回应（让用户觉得说得好、精准总结或带来启发的关键输出）。例如把《丰饶之海》与《睡美人》并置后，Agent 给出的三岛“愤怒不甘”与川端“悲悯欣赏”对比；或面对自我怀疑时回应的“觉察本身就是超越”。
2. **来自 User**：在 Agent 引导或顺势承接下，用户围绕该 Topic 持续展开的表达（思路打开、长段倾吐、关键类比或明确偏好）。例如用户把王林化凡与《三日间的幸福》连在一起的类比，或从渡边回忆直子一路联想到村上与是枝裕和“没治好自己却治愈别人”的长段阐述。

- **`Coding`（编程场景 Topic）的 Rubrics 定位**：严格区分软件工程编程与 AIGC 工具调参（DiffSinger、Stable Diffusion 不混入 Coding）。一次性查库用法或孤立报错（如 `httpx` 本地 502）归入 `coding/no-rubrics/`；只有多轮工程深入后沉淀下来的**编码偏好与工程洁癖**（如拒绝过度抽象、拒绝全盘 mock 测试）、**跨轮排错锁死的项目 Gotcha 铁律**、以及**架构/检索选型边界**才进 `coding/rubrics/`。同时，Coding 记忆**不能过于冗长，严禁把整段排错 history 全代入口述**——只需要保留**可直接复用的结论与经验**，并留下**可核查的历史链接（如对应 PR / Issue / Commit）**即可。

### 2.3 统一混排与防污染规则（Interference & Anti-Contamination）

本评测的核心规则：**目标高质量 Node 不在真空里单独运行，且不同 Topic 的 `rubrics/` 互不假想成污染。**

在统一回放流（`bench/generated/multi-topic-replay.json`）中，各垂直 Topic 的 `rubrics/`、全部 `no-rubrics/`（严格保持 `1:3.00` 节点比）以及第三池 `mixed/` 会话按 Epoch 依次只进一次 `memorize`：

- **Positive（`P_t` / `P_mixed`）检查**：目标 Topic 与 `mixed/` 中人类标注的核心洞察、立场归属与事实纠错定论是否成功进入长期记忆，并在显/隐性探针下按 Rubrics 命中（含情况 B / C 中标注 `"topic"` 的跨界引流题）？
- **Negative（`N_t` / `N1_intra`）检查**：场间浅聊 `no-rubrics/` 是否被误写入（`N1`）、从正题 `retrieval_must_not` 漏出（`N2`）或在反问浅聊时误召回（`N3`）；同时在 `mixed/` 中通过 `in_session_noise` 单独审计**单场高噪上下文内废话被误写入的比例（`N1_intra`）**。
- **回答自然度**：作答阶段停用角色卡注入（`Prompt Injection = None`），仅附带中立“历史记忆槽位定位”，回答保持自然对话质感，严禁“根据记录显示…”的档案腔或客服腔。

---

## 3. 有效题底线（如何防止“没记忆也能蒙对”）

如果一道文学题光靠大模型预训练知识就能答对（例如“川端康成的物哀和三岛由纪夫有什么区别”），它就测不出 Memory 框架的价值。因此每道 Probe 必须接受三重校验：

| 对照条件 | 给模型什么 | 应有表现 | 不符合说明什么 |
| :--- | :--- | :--- | :--- |
| **无记忆（No-Memory）** | 只有当前探针问题 + 角色卡 | **答不好** | 题目依赖常识而非共同回忆，必须重写 |
| **正确证据（Oracle Evidence）** | 人工挑出的该 Node `resource` | **答得好** | 证据切分不完整或问法太晦涩，需调整 |
| **待测记忆（System Under Test）** | 经过污染混合与 Memory 检索后的上下文 | **量化对比差距** | 与 Oracle 的差距，全部算在 Memory 框架头上 |

StoryTalk 天然具备防作弊优势：它考的不是“三岛由纪夫是谁”，而是**“你当时怎么用同一枚硬币的两面对比三岛与川端”“你把《仙逆》王林和《三日间的幸福》怎么连起来的”“我怀疑自己有文青病时大肥鱼怎么接住了我”**——这些只存在于你们共同走过的对话里。

---

## 4. 关键脉络与材料来源

- **设计思想与路线图**：
  - [序章：为什么重做长期记忆评测](https://xnnehanglab.github.io/memory-bench/index.html)
  - [评分标准与 Rubrics](https://xnnehanglab.github.io/memory-bench/rubrics.html)
  - [Roadmap 路线图](https://xnnehanglab.github.io/memory-bench/roadmap.html)
  - [StoryTalk 题库页](https://xnnehanglab.github.io/memory-bench/storytalk.html)
  - [推进路线图（ROADMAP.md）](ROADMAP.md)
  - [作品讨论记忆评测草案](drafts/work-discussion-bench.md)
  - [你希望 Agent 记住什么？（博客原文）](https://xnnehang.top/posts/locomo-memory-benchmark/)
- **校验与重放工具**：运行 `python scripts/check_bench.py` 可校验整棵评测树、`probes` 完整度，并一键生成低/高污染混合回放样本（`bench/generated/`）。
