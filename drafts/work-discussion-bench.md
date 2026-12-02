# 作品讨论记忆评测

隔了许多次聊天，数字伴侣还能接上我们以前怎么理解一部作品吗？StoryTalk 从真实作品讨论中选取检查点，考察双方的观点、理由和改口。评分依据是当时谁说了什么，以及后来怎么接着聊。

## 评测树

```text
bench/
├── companion-card.json                 # 伴侣角色卡（大肥鱼）：只写性格与口吻，不含历史观点
├── tree.json                           # 多线评测树总清单：声明各条 Line、Node 与污染混合规则
├── storytalk/                          # 【Line：StoryTalk】作品讨论记忆质量验收（8 个 Node）
│   └── sanmao-reading-preference.json  # 一个对话 Node，含显性（一跳聚焦）+ 隐性（开放联想）探针
└── distractors/                        # 共用干扰与污染分支
    ├── computer-screen-sharing.json    # 操作/设备元闲聊
    ├── voice-wake-up-interruption.json # 语音误唤醒与挂断噪音
    ├── diffsinger-variance-onnx-debug.json # DiffSinger 声学与 ONNX 排错问答
    ├── stable-diffusion-lora-cfg-qa.json   # Stable Diffusion CFG/VAE/LoRA 问答
    └── python-async-httpx-coding.json      # Python asyncio/httpx 写代码排错
```

目录按 Topic / Line 组织评测分支。每条分支下，每个 JSON 文件是一个独立的对话 **Node**（用 `title` 命名，避免与上层 `Topic` 混淆），保存同一片段的 `resource` 对话和一组 `probes`。新增对话 Node 时加一个文件并在 `bench/tree.json` 登记，追问加到该 Node 的 `probes` 里。文件相对 `bench/` 的路径就是它在树里的位置。

| 字段 | 内容 |
| --- | --- |
| `resource` | 对话原文，按时间排列为一组会话。伴侣身份统一映射为`大肥鱼`。 |
| `probes` | 按执行顺序排列的探针列表。每项包含 `id`、`kind`（`explicit` 显性一跳/简单多跳，每题只问一件事 / `implicit` 隐性开放联想，不提对应记忆与书名）、`after_session`、`question`、`why_needs_memory`、`must`、`must_not` 与可选 `retrieval_must_not`。 |

三毛与李娟样例分两道显性单跳分别考助手立场与被连续吐槽后拿出的具体画面，再配一道不提名字的隐性开放联想题。《挪威的森林》结尾样例分别用单跳考口误改口和四个月徒步，再用“身体苦旅后拨通连回现实的电话”做隐性唤醒。 [三毛与李娟](../bench/storytalk/sanmao-reading-preference.json) · [改口示例](../bench/storytalk/norwegian-wood-ending-correction.json) · [项目背景](../BACKGROUND.md)

`distractors/` 是各评测线共用的污染分支。除原本的屏幕共享和唤醒打断外，补齐了**写代码调试（Python asyncio/httpx）**与**技术事实问答（DiffSinger、Stable Diffusion）**三类真实高频工作流污染数据，用来检验记忆系统能否在混合 `memorize` 时抗住干扰。 [DiffSinger 干扰](../bench/distractors/diffsinger-variance-onnx-debug.json) · [Stable Diffusion 干扰](../bench/distractors/stable-diffusion-lora-cfg-qa.json)

## 题目校准

编题时用「仅问句」和「问句加正确证据」各跑一遍。仅靠问句就能稳定答出的细节应换成更能区分这段相处的细节。有正确证据仍答不好的题，先检查证据是否完整、问法是否清楚。

## 怎样重组并回放

1. 选一个评测节点，按顺序回放 `resource`。根据本轮配置，从干扰分支选素材插入会话之间，或者在衔接自然时插到同一段会话里。`after_session` 以原有会话编号为准。
2. 低干扰和高干扰回放使用同一组探针和干净对话。保存素材文件路径、插入位置和会话边界，记录输入规模。核对额外素材是否泄露或改变答案。重组后的历史放在 `bench/generated/`。
3. 每轮从空记忆开始。等指定会话已写入并可召回时，开启一场评测对话，按列表顺序发出这个检查点的所有 `question`。连续追问沿用这场评测对话的实际问答，长期记忆写入只使用回放的历史。评分条件留给评测器。

## 怎样判

| 阶段 | 检查什么 |
| --- | --- |
| 写入 | 应保存的观点、理由和归属有多少进入了可供后续召回的长期记忆。逐条检查本轮标注的干扰细节是否被误写入。原始聊天记录和提炼后的长期记忆分开看。 |
| 召回 | 检查点实际取回了哪些证据，是否带回了标注的干扰细节。 |
| 回答 | 用相同的回答模型和角色设定，按题目的 `must` 和 `must_not` 检查回答是否接住了旧话、是否归对人。 |

按语义匹配每条事实，允许一条系统摘要覆盖多个素材条目。写入和召回分别报告命中的目标条数和标注干扰条数，分母分别是该题的目标条数和本轮实际输入的标注干扰条数。回答单独报告通过题数。某层无法观测时标为「不可观测」，并记录能看到的阶段。

第一轮小样覆盖**助手的阅读偏好及理由、作品之间的类比、用户对结局的改口，以及记忆和写作的关系**。先用低干扰和高干扰各跑一遍，再看同一条证据在哪一层丢失、指定干扰在哪一层混入。对话跨会话取证可参考 LoCoMo，题目校准可沿用项目已有的「无记忆／正确证据」检查。 [LoCoMo 文章](https://xnnehang.top/posts/locomo-memory-benchmark/) · [现有评测设计](../docs/index.html#moments)
