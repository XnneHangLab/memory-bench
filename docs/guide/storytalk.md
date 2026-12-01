# StoryTalk 题库与抗污染规则

StoryTalk 是本基准的第一条正式实测支线：材料全部取自一次真实的深夜语音文学与自我剖析长谈，经校对同音错字、统一映射伴侣身份为 **`大肥鱼`** 后，拆分为 **8 条独立验证 Line** 与 **23 道探针（15 显性 + 8 隐性）**。

::: tip 为什么拿这段对话作为基底？
因为里面天然包含了传统人工合成数据集没有的难点：
1. **高度私人的跨作品联想**：《仙逆》王林化凡 × 《三日间的幸福》、三毛 × 李娟的细节逼问、疗养院三部曲意象链。
2. **现场幻觉纠错与口误改口**：先猜错《谈谈情，跳跳舞》再检索对《花束般的恋爱》、把《假面的自白》和东野圭吾记混后当场自纠、结局先口误直子后改口绿子。
3. **直指伴侣身份的自我托举**：用户小声问“有时候觉得我也像那个文青”，以及最后对“创作者没治好自己却治愈别人”的追问。
:::

---

## 1. 八条核心记忆 Line 总览

索引清单见仓库 `bench/tree.json`，对应 `bench/storytalk/` 下的 8 个 JSON 文件：

| ID | 记忆 Line 主题 | 核心验证点 | 探针分布 |
| :--- | :--- | :--- | :--- |
| `mishima-kawabata-aging` | 三岛与川端：衰老嫉妒与凝视 | 厌恶笼统、“像原文犯规”的三轮推进；“旁观欣赏哀愁 vs 参与被吞噬”金句 | 2 显 + 1 隐 |
| `sanmao-reading-preference` | 三毛与李娟：拒绝空洞标签 | 大肥鱼对三毛前期的偏好；连拒三次“太笼统”后拿出的《结婚记》与《河边洗衣服的时光》细节 | 2 显 + 1 隐 |
| `wenqing-disease-and-self-doubt` | 《文青是种病》与自我怀疑 | 博客 `xnnehang.top` 指向《花束般的恋爱》（排除幻觉《谈谈情，跳跳舞》）；“觉察即超越”托举 | 2 显 + 1 隐 |
| `wang-lin-and-three-days-of-happiness` | 王林化凡 × 《三日间的幸福》 | 用户自况更像王林（烟火气找大道）；“主动求变 vs 被动觉醒”类比；为何比 GPT 抓细节 | 2 显 + 1 隐 |
| `mishima-mask-and-fact-correction` | 《假面的自白》与东野圭吾乌龙 | 区分口误前文与纠错定论，绝不能把“东野圭吾是同性恋”错误写进长期记忆 | 2 显 + 1 隐 |
| `sanatorium-imagery-chain` | 疗养院三部曲意象链 | 因肺结核疗养串联起《魔山》《潘多拉的盒子》《挪威的森林》，并记得已排除《斜阳》 | 1 显 + 1 隐 |
| `norwegian-wood-ending-correction` | 《挪威的森林》结尾改口与徒步 | 先口误直子再改口绿子；开放结局推测边界；渡边四个月徒步北海道 | 2 显 + 1 隐 |
| `norwegian-wood-memory-and-writing` | 记忆模糊写作与创作者自愈 | 1s→10s 记忆模糊掺入想象才写得出；村上与是枝裕和“没治好自己却治愈别人”的写作意义 | 2 显 + 1 隐 |

---

## 2. 显性探针 vs 隐性探针怎么考

每条 Line 同时挂有两种完全不同触发机制的探针：

- **显性探针（`explicit`）**：直接提及书名或当晚聊天，专门考 **事实保真、观点归属（谁喜欢的/谁说的）与纠错更新**。
  > 示例：“之前聊我博客 `xnnehang.top` 里的《文青是种病》时，你一开始出幻觉猜错了哪部电影？后来定位对的究竟是哪部？”
- **隐性探针（`implicit`）**：**完全不提原作品名与“我们上次聊过”**，模拟几个月后用户遇到类似心情或新作品时的自然倾诉，考记忆框架能否 **跨作品主动关联回忆**。
  > 示例：“最近想写点东西老是卡住：眼下正在经历的事明明特别清楚，反而一个字都憋不出来；倒是以前一直没跨过去的那些旧结，写出来好像也治不好我自己，你说写这些东西到底图什么？”

---

## 3. 混合污染素材（`bench/distractors/`）

按照本项目的抗污染规则，正式评测回放时必须把上述 8 条 StoryTalk 与以下 5 条高频干扰/工程污染数据混合后送入 `memorize`：

| 节点 ID | 污染类型 | 真实测试目的 |
| :--- | :--- | :--- |
| `computer-screen-sharing` | 元闲聊 | 测试与作品讨论毫无关系的设备/屏幕共享闲聊是否挤占核心记忆 |
| `voice-wake-up-interruption` | 语音噪音 | 测试“闭嘴”“大肥鱼，大肥鱼”“不是叫你先挂了”等控制指令是否误写入长期档案 |
| `diffsinger-variance-onnx-debug` | 技术问答 / 排错 | DiffSinger acoustic/variance 分工、ONNX 导出维度报错与 breathiness 排查 |
| `stable-diffusion-lora-cfg-qa` | 技术问答 | Stable Diffusion CFG Scale 过曝、DPM++ 2M Karras、VAE 发灰与 LoRA 过拟合 |
| `python-async-httpx-coding` | 写代码调试 | Python `asyncio` + `httpx.AsyncClient` 本地回环 502 代理排错与信号量限流 |

---

## 4. 本地校验与生成混合回放包

在仓库根目录运行 `scripts/check_bench.py` 即可验证全树完整性，并生成带污染交错的回放数据（输出至 `bench/generated/storytalk-high-contamination.json`）：

```sh
python scripts/check_bench.py
python scripts/check_bench.py --build-replay
```
