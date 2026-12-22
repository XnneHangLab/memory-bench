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

- **`BACKGROUND.md`** & **`ROADMAP.md`**：**项目背景与路线图（唯一事实来源）**——明确评测 Topic 嗅觉（`P`）与抗干扰（`N`）、“只有高质量与普通，没有垃圾数据”的数据观及分阶段推进计划。
- `docs/index.html`：序章（核心矛盾、四条底线、StoryTalk 检查点示例、评测树与双轨判分）。
- `docs/background.html`：文档站版“项目背景：我们要做什么”。
- `docs/storytalk.html`：由 `python scripts/check_bench.py --render` 生成的 StoryTalk 线题库展示页。
- `docs/rubrics.html`：评分标准、Topic Rubrics 说明与 `(P, N)` 双轨计分页面。
- `docs/roadmap.html`：独立推进路线图页面（与 [ROADMAP.md](ROADMAP.md) 同步）。
- `docs/references.html`：现有 Bench 盘点、我们的定位与锐评系列视频预告。
- `bench/tree.json` & `bench/companion-card.json`：多线评测树的索引、伴侣人设边界（`大肥鱼`）与混合干扰配置。
- `bench/topics/`：当前聚焦做好两个边界纯正、互为对抗的 Topic——**`storytalk/`**（作品讨论）与 **`coding/`**（编程与软件工程），每个目录下严格分为 **`rubrics/`**（高质量 Rubrics 数据）与 **`no-rubrics/`**（普通数据）。
- `drafts/work-discussion-bench.md`：数据结构、题目校准、回放和评分。
- `docs/assets/memu-icon.png`：复用 memU 文档站图标，用于页头和 favicon；[来源说明](docs/assets/NOTICE.txt)与[原许可文件](docs/assets/memu-LICENSE.txt)随附。
- `scripts/check_site.py` / `scripts/check_bench.py`：文档站与题库树一致性校验脚本。

```sh
python scripts/check_bench.py
python scripts/check_site.py
python scripts/site_nav.py --check
node scripts/check_theme.cjs
```

当前为 **v0.1 设计草案**。StoryTalk 已整理首批题目，待校准和回放。实际实验前应冻结数据版本、评分规则与运行配置。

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
