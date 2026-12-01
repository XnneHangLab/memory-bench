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

- **`BACKGROUND.md`**：**项目背景与规范（唯一事实来源）**——给人类和协作 Agent 读的完整背景定义（测什么、Tree & Line 结构、显隐性探针、抗污染规则）。
- `docs/index.html`：序章（核心矛盾、四条底线、相处时间线上的示意检查点、有效题检验与维度归纳方式）。
- `docs/background.html`：文档站版“项目背景：我们要做什么”。
- `docs/storytalk.html`：由 `python scripts/check_bench.py --render` 生成的 StoryTalk 题库与显隐性探针展示页。
- `docs/references.html`：Bench 参考（14 套参考工作的规模对照、落点与锐评系列预告）。
- `bench/tree.json` & `bench/companion-card.json`：整棵评测树的索引、伴侣人设边界（`大肥鱼`）与污染混合配置。
- `bench/storytalk/`：作品讨论题库（8 条主线 Line）。每条包含校对后的真实对话原文与显性（`explicit`）/ 隐性（`implicit`）双轨探针。
- `bench/distractors/`：可混合进入 `memorize` 的污染与噪声片段（电脑共享/语音误唤醒、DiffSinger/Stable Diffusion 技术问答、Python 代码调试）。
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

## 自动部署

GitHub Pages 从 `gh-pages` 分支根目录提供站点。主分支 `main` 的文档、检查脚本或部署工作流更新后，`.github/workflows/docs-deploy.yml` 会先运行离线检查，再将 `docs/` 发布到 `gh-pages`；也支持在 Actions 中手动触发。

部署参考组织站点 [XnneHangLab/XnneHangLab](https://github.com/XnneHangLab/XnneHangLab) 的 `peaceiris/actions-gh-pages` 工作流。导航组织参考 memU 文档站，视觉风格参考 [yutto-uiya](https://github.com/XnneHangLab/yutto-uiya) 的 VitePress 默认主题：蓝紫色主色、浅灰卡片、分组侧栏和圆角入口按钮，并提供页头明暗切换按钮：每次打开或刷新页面默认浅色，可在当前页面手动切换明暗。本站使用静态文件，无需构建。资源使用相对路径，适配 `/memory-bench/` 项目路径。
