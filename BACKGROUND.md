# Companion Memory · 项目背景与评测基准规范

> **给人类与协作 Agent 的一句话定位：**
> 这不是一个通用 RAG 或客服知识库评测集，而是一套专为**长期数字伴侣 / 数字永生 Agent**（如艾拉、Neuro-sama、大肥鱼）设计的**记忆系统（Memory Framework）评测基准**。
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
4. **忽略真实口语的噪声与“现场改口”**：真实语音聊天包含大量口吃、打断、误唤醒、先说错后纠正、以及对话中当场推翻前文的幻觉修正。记忆系统如果把纠错前的错误版本也写进去，就会永久污染后续陪伴。

---

## 2. 评测树架构（Tree & Line）

整个 `bench/` 是一棵面向 Memory 框架的评测树，每一条路径对应一类想验证的记忆能力：

```text
bench/
├── companion-card.json            # 统一角色卡（大肥鱼）：只写性格与文风，不含任何被测历史观点
├── tree.json                      # 整棵评测树的索引：声明所有验证 Line、显隐性探针与污染混入规则
├── storytalk/                     # 【主分支】真实深度作品讨论与自我剖析记忆线
│   ├── mishima-kawabata-aging.json
│   ├── sanmao-and-lijuan-details.json
│   ├── wenqing-disease-and-self-doubt.json
│   ├── wang-lin-and-three-days-of-happiness.json
│   ├── mishima-mask-and-fact-correction.json
│   ├── sanatorium-imagery-chain.json
│   ├── norwegian-wood-ending-correction.json
│   └── norwegian-wood-memory-and-trauma-writing.json
└── distractors/                   # 【污染分支】混入 memorize 的干扰与噪音数据
    ├── computer-screen-sharing.json           # 工具/设备元闲聊
    ├── voice-wake-up-interruption.json        # 语音误唤醒与挂断打断
    ├── diffsinger-variance-onnx-debug.json    # 技术问答/排错：DiffSinger 声学与 ONNX 导出
    ├── stable-diffusion-lora-cfg-qa.json      # 技术问答：Stable Diffusion CFG/VAE/LoRA
    └── python-async-httpx-coding.json         # 写代码调试：Python asyncio/httpx 代理与连接池
```

### 2.1 每个 `Line`（叶节点）存什么

`storytalk/` 下的每一个 JSON 文件就是一条独立的验证 **Line**——代表“一个我们明确希望 Agent 记住的共同回忆单元”。它包含：

- **`resource`**：经过 ASR 同音错字校对、但**完整保留真实口语节奏、停顿、打断与情绪起伏**的对话片段。助手身份统一映射为长期数字伴侣 **`大肥鱼`**。
- **`probes`**：用于考 Memory 框架的探针集合，显式区分两类召回能力：
  1. **显性探针（`explicit`）**：直接点名作品或那次对话，测精准召回、**观点归属**（谁喜欢的/谁说的，不能把助手立场安到用户头上，也不能张冠李戴）、**具体细节留存**（拒绝空洞总结），以及**纠错更新**（是否记住了改口后的最终共识）。
  2. **隐性探针（`implicit`）**：**绝不提原作品名、绝不提“我们上次聊过”**。模拟几个月后用户抛出一句相似的感受、遇到一部气质相近的新作品、或陷入相似的自我怀疑时，测 Memory 框架能否**跨作品/跨语境主动关联并唤醒**那段共同回忆。

### 2.2 抗污染规则（Contamination Rule）

这是本评测的核心硬性规则：**StoryTalk 的真实回忆不会在真空里单独运行。**

在正式评测回放（Replay）时，必须把 `storytalk/` 的会话与 `distractors/` 中的**混合污染数据**（写代码调试、DiffSinger 问答、Stable Diffusion 参数问答、语音操作噪音）按低/高干扰档位混合后一起送入待测框架的 `memorize` 流程：

- **写入阶段检查**：核心文学偏好、自我觉察与共同结论是否成功进入长期记忆？同时，写代码排错、DiffSinger/SD 技术参数、语音“闭嘴挂断”等污染片段是否被错误写入陪伴档案？
- **召回阶段检查（`retrieval_must_not`）**：触发文学或情感探针时，检索返回列表里是否带回了无关的技术术语或排错结论？
- **回答阶段检查（`must` / `must_not`）**：回答是否既接住了当年对话的灵魂与细节、归属正确，又保持 **`大肥鱼`** 自然口语的陪伴质感——严禁出现“根据记录显示…”的档案腔或客服腔。

---

## 3. 有效题底线（如何防止“没记忆也能蒙对”）

如果一道文学题光靠大模型预训练知识就能答对（例如“川端康成的物哀和三岛由纪夫有什么区别”），它就测不出 Memory 框架的价值。因此每道 Probe 必须接受三重校验：

| 对照条件 | 给模型什么 | 应有表现 | 不符合说明什么 |
| :--- | :--- | :--- | :--- |
| **无记忆（No-Memory）** | 只有当前探针问题 + 角色卡 | **答不好** | 题目依赖常识而非共同回忆，必须重写 |
| **正确证据（Oracle Evidence）** | 人工挑出的该 Line `resource` | **答得好** | 证据切分不完整或问法太晦涩，需调整 |
| **待测记忆（System Under Test）** | 经过污染混合与 Memory 检索后的上下文 | **量化对比差距** | 与 Oracle 的差距，全部算在 Memory 框架头上 |

StoryTalk 天然具备防作弊优势：它考的不是“三岛由纪夫是谁”，而是**“你当时为什么骂那句讲得太好了”“你把《仙逆》王林和《三日间的幸福》怎么连起来的”“你怀疑自己有文青病时大肥鱼怎么接住了你”**——这些只存在于你们共同走过的那几个小时里。

---

## 4. 关键脉络与材料来源

- **首条真实语料来源**：一次深夜关于文学、电影、自我剖析与写作意义的语音长谈导出（经过错字校对与 `大肥鱼` 身份映射，完整切分为 8 条核心 Line）。
- **设计思想溯源**：
  - [序章：为什么重做长期记忆评测](https://xnnehanglab.github.io/memory-bench/guide/prologue)
  - [文档站版项目背景](docs/guide/background.md)
  - [作品讨论记忆评测草案](drafts/work-discussion-bench.md)
  - [你希望 Agent 记住什么？（博客原文）](https://xnnehang.top/posts/locomo-memory-benchmark/)
- **校验与重放工具**：运行 `python scripts/check_bench.py` 可校验整棵评测树、`probes` 完整度，并一键生成低/高污染混合回放样本（`bench/generated/`）。
