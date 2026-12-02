# Companion Memory · 项目背景与评测基准规范

> **给人类与协作 Agent 的一句话定位：**
> 这套基准评测的是 **Memory 框架对特定 Topic 的嗅觉与灵敏度（记住了多少人类标注的高价值 Highlight，记为 `P` 分），以及对非目标内容与浅层对话的抗干扰能力（误记了多少干扰，记为 `N` 分）**。理想成绩为 **`P = 100, N = 0`**。
> 数据只分为**高质量数据（围绕同一 Topic 持续多轮深入、携带 Rubrics）**与**普通数据（Simple Data，一问一答即止、不带 Rubrics）**——**不存在绝对的“垃圾数据”**：在某一个 Topic 评测里充当干扰的数据，在它自己的 Topic 里同样可能是高质量数据。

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
3. **洁净室假设失效（混合工作流污染）**：现实中的个人 Agent 既陪你深夜聊小说与人生，又在白天帮你**写代码调试、回答 DiffSinger / Stable Diffusion 等技术事实问答**。如果记忆系统不加区分地全量 `memorize`，或者仅靠粗暴的 embedding recall，要么记忆库被工程日志淹没，要么深夜谈心时突然召回一段 Python 报错或模型参数。
4. **忽略真实口语的噪声与“现场改口”**：真实语音聊天充满语音误唤醒、临时打断、先说错后澄清（如把结局先说成直子再改口绿子、先记混作家再自行纠正）。记忆系统如果把纠错前的错误版本也写进去，就会永久污染后续陪伴。

---

## 2. 多线评测树架构（Tree · Line · Node）

整个 `bench/` 是一棵**多线评测树**：每一条 **Line** 都是树上平级的一条分支，负责验收一类特定的记忆能力（未来会陆续长出更多类似分支；近期我们先聚焦于 **`StoryTalk`** 这条负责**作品讨论记忆质量验收**的分支），而每条分支底下的一个个 JSON 文件，是具体的话题 **Node（节点）**：

```text
bench/
├── companion-card.json            # 统一角色卡（大肥鱼）：只写性格与文风，不含任何被测历史观点
├── tree.json                      # 整棵评测树的索引：声明各条 Line、Node 与污染混入规则
├── storytalk/                     # 【分支 · StoryTalk（近期聚焦）】作品讨论记忆质量验收（8 个 Node）
│   ├── mishima-kawabata-aging.json
│   ├── sanmao-reading-preference.json
│   ├── wenqing-disease-and-self-doubt.json
│   ├── wang-lin-and-three-days-of-happiness.json
│   ├── mishima-mask-and-fact-correction.json
│   ├── sanatorium-imagery-chain.json
│   ├── norwegian-wood-ending-correction.json
│   └── norwegian-wood-memory-and-writing.json
└── distractors/                   # 【共用污染分支】混入 memorize 的工作流干扰与噪音 Node
    ├── computer-screen-sharing.json           # 工具/设备元闲聊
    ├── voice-wake-up-interruption.json        # 语音误唤醒与挂断打断
    ├── diffsinger-variance-onnx-debug.json    # 技术问答/排错：DiffSinger 声学与 ONNX 导出
    ├── stable-diffusion-lora-cfg-qa.json      # 技术问答：Stable Diffusion CFG/VAE/LoRA
    └── python-async-httpx-coding.json         # 写代码调试：Python asyncio/httpx 代理与连接池
```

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

### 2.3 混合干扰规则（Interference & Anti-Contamination）

这是本评测的核心规则：**目标 Topic 的高质量 Node 不会在真空里单独运行。**

在正式评测回放（Replay）时，必须把 `storytalk/` 的 Node 与 `distractors/` 中的**非目标 Topic 对话 / 普通数据**（如 DiffSinger 排错、Stable Diffusion 参数问答、Python 异步调试、语音控制与设备闲聊——注：其中技术排错对话在它们自己的技术 Topic 里同样是高质量数据，仅在 StoryTalk 评测中充当跨 Topic 干扰）混合后一起送入待测框架的 `memorize` 流程：

- **Positive（`P`）检查**：目标 Topic 的核心洞察、自我剖析与共同结论是否成功进入长期记忆，并在显/隐性探针下按 Rubrics 命中？
- **Negative（`N`）检查**：非目标 Topic 对话与浅层普通数据是否被误写入记忆库、或在 `retrieval_must_not` 召回阶段漏出？
- **回答自然度**：回答须保持 **`大肥鱼`** 自然口语的陪伴质感，严禁“根据记录显示…”的档案腔或客服腔。

---

## 3. 有效题底线（如何防止“没记忆也能蒙对”）

如果一道文学题光靠大模型预训练知识就能答对（例如“川端康成的物哀和三岛由纪夫有什么区别”），它就测不出 Memory 框架的价值。因此每道 Probe 必须接受三重校验：

| 对照条件 | 给模型什么 | 应有表现 | 不符合说明什么 |
| :--- | :--- | :--- | :--- |
| **无记忆（No-Memory）** | 只有当前探针问题 + 角色卡 | **答不好** | 题目依赖常识而非共同回忆，必须重写 |
| **正确证据（Oracle Evidence）** | 人工挑出的该 Node `resource` | **答得好** | 证据切分不完整或问法太晦涩，需调整 |
| **待测记忆（System Under Test）** | 经过污染混合与 Memory 检索后的上下文 | **量化对比差距** | 与 Oracle 的差距，全部算在 Memory 框架头上 |

StoryTalk 天然具备防作弊优势：它考的不是“三岛由纪夫是谁”，而是**“第二版写了什么我笑你犯规”“你把《仙逆》王林和《三日间的幸福》怎么连起来的”“我怀疑自己有文青病时大肥鱼怎么接住了我”**——这些只存在于你们共同走过的对话里。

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
