# 数字伴侣长期记忆评测

设计草案与 VitePress 文档站。只服务长期数字伴侣 / 数字永生：评测按树（Tree & Line）组织，取用真实对话里的片段，在回放到指定位置并混合污染后提问。

仓库：https://github.com/XnneHangLab/memory-bench

文档站：https://xnnehanglab.github.io/memory-bench/

## 查看文档（VitePress）

文档站使用 [VitePress](https://vitepress.dev/) 构建，与 [yutto-uiya](https://github.com/XnneHangLab/yutto-uiya) 保持一致：

```sh
cd docs
pnpm install
pnpm dev
```

本地生产构建与预览：

```sh
cd docs
pnpm build
pnpm preview
```

## 内容与状态

- **`BACKGROUND.md`**：**项目背景与规范（唯一事实来源）**——给人类和协作 Agent 读的完整背景定义（测什么、Tree & Line 结构、显隐性探针、抗污染规则）。
- `docs/index.md`：VitePress 文档站首页。
- `docs/guide/background.md`：文档站版“项目背景：我们要做什么”。
- `docs/guide/prologue.md`：序章（核心矛盾、四条底线、相处时间线上的示意检查点、有效题检验与维度归纳方式）。
- `docs/guide/storytalk.md`：StoryTalk 题库总览与污染混合规则。
- `docs/guide/references.md`：Bench 参考（14 套参考工作的规模对照，以及各自落在我们设计的哪一处）。
- `bench/tree.json` & `bench/companion-card.json`：整棵评测树的索引、伴侣人设边界（`大肥鱼`）与污染混合配置。
- `bench/storytalk/`：作品讨论题库（8 条主线 Line）。每条包含校对后的真实对话原文与显性（`explicit`）/ 隐性（`implicit`）双轨探针。
- `bench/distractors/`：可混合进入 `memorize` 的污染与噪声片段（电脑共享/语音误唤醒、DiffSinger/Stable Diffusion 技术问答、Python 代码调试）。
- `drafts/work-discussion-bench.md`：数据结构、题目校准、回放和评分。
- `docs/public/assets/memu-icon.png`：复用 memU 文档站图标，用于页头和 favicon；[来源说明](docs/public/assets/NOTICE.txt)与[原许可文件](docs/public/assets/memu-LICENSE.txt)随附。
- `scripts/check_bench.py`：题库树完整性校验与混合污染回放打包脚本。

```sh
python scripts/check_bench.py
python scripts/check_bench.py --build-replay
```

当前为 **v0.1 设计草案**。StoryTalk 已整理首批题目（8 条 Line、23 道显隐性探针与 5 条污染素材），待校准和回放。实际实验前应冻结数据版本、评分规则与运行配置。

## 自动部署

GitHub Pages 从 `gh-pages` 分支根目录提供站点。推送到 `main` 分支并更新 `docs/**`、`bench/**` 或部署工作流后，`.github/workflows/docs-deploy.yml` 会先运行 `python scripts/check_bench.py`，再使用 `pnpm` 构建 VitePress（`docs/.vitepress/dist`）并发布到 `gh-pages`。
