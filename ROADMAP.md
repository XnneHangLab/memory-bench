# Companion Memory · Roadmap

> 我们的核心目标一句话讲明白：**评测 Memory 框架对特定 Topic 的嗅觉灵敏度（`P` 分数，越高越好，满分 100），以及对非目标内容与浅层对话的抗干扰能力（`N` 分数，越低越好，理想 0）。**

## 数据观前置约定

- 数据只分为 **高质量数据（携带 Rubrics，围绕同一 Topic 持续多轮深入）** 与 **普通数据（Simple Data，一问一答、一跳即止，不带 Rubrics）**，**不存在绝对的“垃圾数据”**。
- 所谓“干扰数据”，只是相对于当前被测 Topic 而言不属于目标范围——换到它自己的 Topic 里，它同样可能是高质量数据。

---

## 分阶段路线图

### Phase 0 · 树骨架与示范 Topic（已完成）
- [x] 建立 `Tree -> Topic(Line) -> Node` 结构与统一角色卡 `bench/companion-card.json`
- [x] 落地首个高质量 Topic 样板 `StoryTalk`（8 个 Node、23 道显/隐性高价值探针）
- [x] 收入 5 条跨 Topic 对话样本（DiffSinger / Stable Diffusion / Python 排错 / 设备与语音控制）及 `scripts/check_bench.py`

### Phase 1 · 第一次推进：口径收紧与 Rubrics 标准上线（当前阶段）
- [x] 收紧文档定位，消除“垃圾数据”等失准措辞，明确“高质量 vs 普通”二分法与跨 Topic 干扰定位
- [x] 新增 `docs/rubrics.html`（评分标准与 Rubrics 页面），明确 `Agent 金句结晶` 与 `User 话痨联想` 两类 Highlight 标注标准及 `(P, N)` 双轨计分逻辑
- [x] 建立本 `ROADMAP.md` 与页内路线图

### Phase 2 · 第二次推进：补全 Simple Data、反向探针与校准跑分（下一步）
- [ ] 为 `coding` Topic 补入高质量 **`rubrics/`** 节点，并在 `storytalk/no-rubrics/` 补入 **同域浅层一问一答普通数据**，让 `storytalk` 与 `coding` 真正构成双向互为对抗的两个标杆 Topic
- [ ] 为非目标 Topic 干扰样本配齐 **黑盒反向探针（Negative Probes）**，并落地自动化计算 `P`（0–100）与 `N`（0–100）的 Runner 与评分器
- [ ] 跑通 **No-Memory / Oracle Evidence / Full-History / Simple RAG** 四条基线，完成全量题目盲测准入校准

### Phase 3 · 真实 Memory 框架实测与后续扩展 Topic
- [ ] 接入真实 Memory 框架（如 `memU` 及开源记忆方案），输出带 TTFT p50/p95 与后台构建成本的真实 `storytalk ↔ coding` 双向 `(P, N)` 成绩
- [ ] 在两个标杆 Topic 跑熟后，再按需扩展更多领域 Topic（如娱乐圈资讯捕获等）

### Phase 4 · 锐评系列视频与 v1.0 冻结
- [ ] 结合实测经验与主流 Bench 拆解，发布“Memory Bench 锐评系列”视频
- [ ] 冻结 `v1.0` 数据集、评分规则与公开 Leaderboard
