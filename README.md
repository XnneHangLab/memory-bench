# 数字伴侣长期记忆评测

设计草案与文档站。只服务长期数字伴侣 / 数字永生：评测按话题组织，取用真实对话里的片段，在回放到指定位置时提问。

仓库：https://github.com/XnneHangLab/memory-bench

文档站：https://xnnehanglab.github.io/memory-bench/

## 查看文档

直接打开 `docs/index.html`，或从仓库根目录运行：

```sh
python -m http.server 8000 --directory docs
```

访问 http://localhost:8000 。站点使用原生 HTML、CSS、SVG 和 JavaScript，无第三方依赖、外部字体或构建步骤。JavaScript 关闭时仍可阅读全部设计正文。

## 内容与状态

> **AI Agent / 协作者首次接入必读：** 请先阅读根目录的 **[AGENTS.md](AGENTS.md)**（零上下文速览三池架构、为什么引入 `mixed/`、情况 A/B/C 边界与工程红线），再看 `BACKGROUND.md` 与 `ROADMAP.md`。

- **`AGENTS.md`**：写给后续协作 Agent 的零上下文上手手册（三池划分原则、Epoch 哈希不变性约束与完整校验命令）。
- **`BACKGROUND.md`** & **`ROADMAP.md`**：**项目背景与路线图（唯一事实来源）**——明确评测 Topic 嗅觉（`P`）与抗干扰（`N`）、**「`rubrics/` + `no-rubrics/` + `mixed/`」三池数据观**及分 Epoch 增量推进计划。
- `docs/index.html`：序章（核心矛盾、四条底线、StoryTalk 检查点示例、三池评测树与三层判分）。
- `docs/background.html`：文档站版“项目背景：我们要做什么”。
- `docs/probes.html`：由 `check_bench.py --render` 生成的**按 Topic 查题与 Oracle 源会话索引页**（支持按归属 Topic、来源池与题型筛选，点击直达对应原会话节点）。
- `docs/storytalk.html` / `docs/coding.html` / `docs/music.html` / `docs/mixed.html`：由 `python scripts/check_bench.py --render` 生成的垂直 Topic 题库页与 **Mixed 第三池**存根展示页。
- `docs/rubrics.html`：评分标准、三池数据观与 `(P, N)` 双轨计分页面。
- `docs/leaderboard.html` / `docs/protocol.html` / `docs/qa-compare.html` / `docs/whitebox.html`：由 `check_bench.py --render` 生成的跑分榜、协议规范、同题问答对照与白盒审计页。
- `docs/roadmap.html`：独立推进路线图页面（与 [ROADMAP.md](ROADMAP.md) 同步）。
- `docs/references.html`：现有 Bench 盘点、我们的定位与锐评系列视频预告。
- `bench/tree.json` & `bench/companion-card.json`：多线评测树索引、Epoch 清单、统一混排配置与早期语料背景设定档案（运行期 `Prompt Injection = None`）。
- `bench/topics/`：三个边界纯正的垂直 Topic——**`storytalk/`**（9R / 21N · 31 题）、**`coding/`**（2R / 12N · 10 题）与 **`music/`**（2R / 6N · 11 题），严格维持 `13R : 39N = 1:3.00`，每个目录下均按 **`rubrics/`**（高纯度单主轴正题）与 **`no-rubrics/`**（浅层一问一答普通数据）分开。
- `bench/mixed/`：**独立第三池（情况 C 专用）**——用于承接真实对话中不可拆分的跨线高噪长会话（如 `keyboard-consumption-and-creation-block.json`，92 轮 / 6 题），不破坏垂直 Topic 纯度，同时通过 `in_session_noise` 单独审计场内废话误写入率 `N1_intra`。
- `drafts/work-discussion-bench.md`：早期数据结构、题目校准、回放和评分草案。
- `docs/assets/memu-icon.png`：复用 memU 文档站图标，用于页头和 favicon；[来源说明](docs/assets/NOTICE.txt)与[原许可文件](docs/assets/memu-LICENSE.txt)随附。
- `scripts/check_site.py` / `scripts/check_bench.py` / `scripts/site_nav.py` / `scripts/test_adapters.py`：题库树渲染/校验、静态分片 JSON 数据导出（`--export-site-data` 输出至 gitignored 的 `site/public/data/`）、文档站、共享导航与适配器单测脚本。

```sh
uv run --isolated --python 3.12 python scripts/check_bench.py --render --check
uv run --isolated --python 3.12 python scripts/check_bench.py --export-site-data
uv run --isolated --python 3.12 python scripts/check_site.py
uv run --isolated --python 3.12 python scripts/site_nav.py --check
node scripts/check_theme.cjs
uv run --isolated --python 3.12 --with "memsearch==0.4.30" python scripts/test_adapters.py
```

当前主榜已发布 **Epoch 2（`v0.7.3` · 52 场 / 52 题 · 9 方案同台对照）**，且 **Epoch 3（`v0.8`）第三池 `bench/mixed/` 语料已入库（累计 53 场 / 58 题）**，待统一运行评测。

## 可选评测：MemSearch

Windows 11 x64、CPython 3.12.10 实测：[memsearch](https://github.com/zilliztech/memsearch) 0.4.30、Milvus Lite 3.2.2、pymilvus 3.0.5，可直接用本地文件库。先启动 Ollama 并准备 `bge-m3`，再运行：

```sh
uv run --isolated --python 3.12 python scripts/check_bench.py --build-replay
uv run --isolated --python 3.12 --with "memsearch==0.4.30" python scripts/eval_storytalk.py --bundle bench/generated/multi-topic-replay.json --adapters memsearch --run-dir bench/generated/runs/memsearch-demo --epoch-mode fresh --target-epoch 0 --memorize-only
```

`--ollama-base-url` 默认 `http://127.0.0.1:11434`，通过 memsearch 的 `openai` provider 调 Ollama 的 `/v1/embeddings`；`--ollama-model` 默认 `bge-m3`。每个 run 的 `memsearch_db/` 保存已回放会话的 Markdown、审计标签和索引，`fresh` 重建该目录。保持同一 run 路径，用 `--epoch-mode incremental --target-epoch N` 追加或回溯；去掉 `--memorize-only`，配置评测 LLM 并用 `--epoch-mode skip` 可评测已有快照。原生检索默认 `--memsearch-top-k 10`，再按 `--max-recall-tokens` 统一裁剪。

复测：设置环境变量 `MEMSEARCH_NATIVE_TEST=1`，运行 `uv run --isolated --python 3.12 --with "memsearch==0.4.30" python scripts/test_adapters.py`。本机双会话实测通过重开查询、重复写入零新增、e1 回到 e0 隔离后续内容及再次恢复 e1。

## 自动部署

GitHub Pages 从 `gh-pages` 分支根目录提供站点。主分支 `main` 的文档、检查脚本或部署工作流更新后，`.github/workflows/docs-deploy.yml` 会先运行离线检查，再将 `docs/` 发布到 `gh-pages`；也支持在 Actions 中手动触发。

部署参考组织站点 [XnneHangLab/XnneHangLab](https://github.com/XnneHangLab/XnneHangLab) 的 `peaceiris/actions-gh-pages` 工作流。导航组织参考 memU 文档站，视觉风格参考 [yutto-uiya](https://github.com/XnneHangLab/yutto-uiya) 的 VitePress 默认主题：蓝紫色主色、浅灰卡片、分组侧栏和圆角入口按钮，并提供页头明暗切换按钮：每次打开或刷新页面默认浅色，可在当前页面手动切换明暗。本站使用静态文件，无需构建。资源使用相对路径，适配 `/memory-bench/` 项目路径。
