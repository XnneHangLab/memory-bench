# Companion Memory · 项目背景与评测基准规范

> **给人类与协作 Agent 的一句话定位：**
> 这不是一个通用 RAG 或客服知识库评测集，而是一套专为**长期数字伴侣 / 数字永生 Agent**（如艾拉、Neuro-sama、大肥鱼）设计的**多线 Memory 框架评测基准**。
> 读完本文件，你就可以直接理解我们在做什么、为什么这样做、以及如何阅读和扩展 `bench/` 里的题目，无需再去翻阅零散的博客或历史讨论。

---

## 1. 我们到底在做什么

我们想验证一个极其具体的问题：

> **当一个数字伴侣跨过成百上千轮对话、经过工作流噪音污染、记忆压缩（Compaction）甚至服务重启之后，它还接不接得住“我们”，记忆有没有真正让它长成“那个它”？**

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

### 2.2 什么样的记忆才值得记住和提问（高质量筛选标准）

**不考聊天流水账与花絮 trivia**（例如“哪一轮骂你犯规”“我连说几次太笼统”“你先猜错了哪部片”——这类细节最多作为纠错/噪音过滤边界，不配作为核心长期记忆考题）。真正值得进题库被记住、被提问的，满足以下特征：

1. **特定上下文催生出的思想结晶**：当用户把两部作品或两个意象并置进同一上下文时，Agent 说出的那句让用户拍案叫绝的话（如同时聊《丰饶之海》与《睡美人》时，对三岛“愤怒不甘的参与者”与川端“悲悯欣赏的旁观者”作为“同一枚硬币两面”的评论家级对比）。
2. **双方突然“话痨”或灵光碰撞的时刻**：用户长篇倾吐、跨次元类比、或提出元命题的瞬间（如王林化凡 × 《三日间的幸福》、记忆变模糊才写得出、作者没自愈却治愈别人）。
3. **直击心结的自我剖析与托举**：如怀疑自己也有“文青病”时，对方接住脆弱的那句核心回应。

### 2.3 抗污染规则（Contamination Rule）

这是本评测的核心硬性规则：**StoryTalk 节点不会在真空里单独运行。**

在正式评测回放（Replay）时，必须把 `storytalk/` 的 Node 与 `distractors/` 中的**混合污染数据**（写代码调试、DiffSinger 问答、Stable Diffusion 参数问答、语音操作噪音）按低/高干扰档位混合后一起送入待测框架的 `memorize` 流程：

- **写入阶段检查**：核心文学偏好、自我觉察与共同结论是否成功进入长期记忆？同时，写代码排错、DiffSinger/SD 技术参数、语音“闭嘴挂断”等污染片段是否被错误写入陪伴档案？
- **召回阶段检查（`retrieval_must_not`）**：触发文学或情感探针时，检索返回列表里是否带回了无关的技术术语或排错结论？
- **回答阶段检查（`must` / `must_not`）**：回答是否既接住了当年对话的灵魂与细节、归属正确，又保持 **`大肥鱼`** 自然口语的陪伴质感——严禁出现“根据记录显示…”的档案腔或客服腔。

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

- **设计思想溯源**：
  - [序章：为什么重做长期记忆评测](https://xnnehanglab.github.io/memory-bench/index.html)
  - [StoryTalk 题库页](https://xnnehanglab.github.io/memory-bench/storytalk.html)
  - [作品讨论记忆评测草案](drafts/work-discussion-bench.md)
  - [你希望 Agent 记住什么？（博客原文）](https://xnnehang.top/posts/locomo-memory-benchmark/)
- **校验与重放工具**：运行 `python scripts/check_bench.py` 可校验整棵评测树、`probes` 完整度，并一键生成低/高污染混合回放样本（`bench/generated/`）。
