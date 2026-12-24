# 数字伴侣长期记忆评测

设计草案与文档站。只服务长期数字伴侣 / 数字永生：评测按话题组织，取用真实对话里的片段，在回放到指定位置时提问。

仓库：https://github.com/XnneHangLab/memory-bench

文档站：https://xnnehanglab.github.io/memory-bench/

## 查看在线工作台

工作台采用极简 **Vite + React + TypeScript**（[site/](site/package.json)），消费由 `check_bench.py --export-site-data` 导出的分片 JSON，告别早期数十 MB 的单页静态 HTML：

```sh
uv run --isolated --python 3.12 python scripts/check_bench.py --export-site-data
cd site
npm install
npm run dev
```

访问 http://localhost:5173 。构建后的 `site/dist/` 仍为纯静态文件（`HashRouter` + 相对资源路径），直接部署至 GitHub Pages，无需后端服务器。

## 内容与状态

> **AI Agent / 协作者首次接入必读：** 请先阅读根目录的 **[AGENTS.md](AGENTS.md)**（零上下文速览三池架构、为什么引入 `mixed/`、情况 A/B/C 边界与工程红线），再看 `BACKGROUND.md` 与 `ROADMAP.md`。

- **`AGENTS.md`**：写给后续协作 Agent 的零上下文上手手册（三池划分原则、Epoch 哈希不变性约束与完整校验命令）。
- **`BACKGROUND.md`** & **`ROADMAP.md`**：**项目背景与路线图（唯一事实来源）**——明确评测 Topic 嗅觉（`P`）与抗干扰（`N`）、**「`rubrics/` + `no-rubrics/` + `mixed/`」三池数据观**及分 Epoch 增量推进计划。
- `site/`：**交互式评测工作台（唯一前端入口，已取代旧版 `docs/` 静态 HTML）**——包含序章工作台、`Probes → Oracle` 调查抽屉、动态动画跑分榜、存根池懒加载档案、白盒记忆 X 光审计及 Markdown 文档阅读页（[site/src/content/](site/src/content/background.md)）；图标来源与原许可随附在 [site/public/assets/NOTICE.txt](site/public/assets/NOTICE.txt) 与 [memu-LICENSE.txt](site/public/assets/memu-LICENSE.txt)。
- `bench/tree.json` & `bench/companion-card.json`：多线评测树索引、Epoch 清单、统一混排配置与早期语料背景设定档案（运行期 `Prompt Injection = None`）。
- `bench/topics/`：三个边界纯正的垂直 Topic——**`storytalk/`**（9R / 21N · 31 题）、**`coding/`**（2R / 12N · 10 题）与 **`music/`**（2R / 6N · 11 题），严格维持 `13R : 39N = 1:3.00`，每个目录下均按 **`rubrics/`**（高纯度单主轴正题）与 **`no-rubrics/`**（浅层一问一答普通数据）分开。
- `bench/mixed/`：**独立第三池（情况 C 专用）**——用于承接真实对话中不可拆分的跨线高噪长会话（如 `keyboard-consumption-and-creation-block.json`，92 轮 / 6 题），不破坏垂直 Topic 纯度，同时通过 `in_session_noise` 单独审计场内废话误写入率 `N1_intra`。
- `drafts/work-discussion-bench.md`：早期数据结构、题目校准、回放和评分草案。
- `scripts/check_bench.py` / `scripts/test_adapters.py`：题库树校验、混排生成（`--build-replay`）、静态分片 JSON 数据导出（`--export-site-data` 输出至 gitignored 的 `site/public/data/`）与适配器单测脚本。

```sh
uv run --isolated --python 3.12 python scripts/check_bench.py --export-site-data
uv run --isolated --python 3.12 --with "memsearch==0.4.30" python scripts/test_adapters.py
cd site && npm run typecheck && npm run build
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

GitHub Pages 从 `gh-pages` 分支根目录提供站点。主分支 `main` 的 `site/`、`bench/`、数据导出脚本或部署工作流更新后，`.github/workflows/docs-deploy.yml` 会先运行 `python scripts/check_bench.py --export-site-data` 与 `npm run typecheck && npm run build`，再将 `site/dist/` 发布到 `gh-pages`；也支持在 Actions 中手动触发。

部署参考组织站点 [XnneHangLab/XnneHangLab](https://github.com/XnneHangLab/XnneHangLab) 的 `peaceiris/actions-gh-pages` 工作流。图标复用 memU 文档站素材，视觉沿用蓝紫色主色、浅灰卡片与明暗主题切换（每次打开默认浅色，可手动切换），采用纯静态 `Vite + React` 打包输出（`base: "./"` + `HashRouter`），直接适配 `/memory-bench/` 项目路径。
