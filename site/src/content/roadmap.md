# Companion Memory · 推进路线图（Roadmap）

> 核心目标：**评测 Memory 框架对特定 Topic 的记忆保留与唤醒率（`P`，理想 `100`），以及对非目标浅聊与场内废话的抗干扰惩罚（`N` / `N1_intra`，理想 `0`）。**

## 当前里程碑演进

- **Phase 0–2（已完成 · 归档 v0.2）**：搭起 `Tree → Topic → Node` 骨架，落地 `StoryTalk` 与 `Coding` 首批节点，确立零角色卡注入（`Prompt Injection = None`）与 `no-memory / full-history / oracle` 三基线校准。
- **Phase 3（已完成 · v0.3）**：免 Docker 本地接入 `memU`、`Hindsight`、`Mem0`、`LCM-X`，升级统一多 Topic 混排与 `(P_t, N_t)` 矩阵计分。
- **Epoch 0（`v0.4` 已发布）**：三域干净基线达成 `11R : 33N = 1:3.00`（44 场 / 39 题），确立开箱默认单一主榜 + 实测召回 Token 账单。
- **Epoch 1（`v0.5 / v0.6` 已发布）**：增量追加 Music 心流声景（`12R : 36N = 48 场 / 44 题`），引入 `memU Two-Step`、`<domain>-<topic>` 命名聚类与分段快照重跑。
- **Epoch 2（`v0.7–v0.7.3` 当前主榜）**：追加 34 轮 StoryTalk 文学重读与纠偏（`13R : 39N = 52 场 / 52 题`），统一对齐 `opencode-go/deepseek-v4.1-flash`；随后接入 `memU Multi-Create 5-File`（`v0.7.1`）、`MIRIX` 六组件记忆（`v0.7.2`）与 `MemSearch` 原文检索（`v0.7.3`，**`P=90.1 / N=87.4` · 40 题严格满分 · 平均 6,384 tok**）。
- **Epoch 3（`v0.8` 第三池语料已入库，待统一评测）**：保持垂直三域 `13R : 39N = 1:3.00` 不被稀释，在两池外设立独立第三池 **`bench/mixed/`**，收入 92 轮高噪跨主题语音长对话（累计 53 场 / 58 题）与 `in_session_noise`（`N1_intra`）审计，完成分片 JSON 数据拆分（`--export-site-data`）与交互工作台骨架落地。

---

## 下一阶段推进清单（Epoch 3 · v0.8+）

1. **运行 Epoch 3（`v0.8`）全量评测并持续扩充 `bench/mixed/`**：在严格保持 `e0–e2` 历史 SHA-256 链不变的前提下追跑 `v0.8` 榜单，同步汇报 `P_mixed` 与 `N1_intra`。
2. **补测 `Hindsight` CrossEncoder 精排对照与 `memU` 两阶段方案回流上游**。
3. **继续完善前端交互工作台并冻结 `v1.0` 数据集与公开榜单**。
