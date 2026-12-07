# 评测并发架构设计与演进路线（方案 A → 方案 B）

> 本文记录 Companion Memory Benchmark 的两条并发提速阶梯：当前已落地的 **方案 A（同方案内串行检索 + 并发云端作答/裁判）**，以及预留给后续大规模数据集的 **方案 B（跨框架并行 `memorize` + 多槽位进度聚合）**。

---

## 一、核心约束：为什么不能盲目全链路并发？

在动手并发之前，先守住三条评测准确性红线：

1. **禁止跨框架并发 `retrieve`（含 `N3`）**：
   `memU`、`Hindsight`、`Mem0`、`LCM-X` 检索阶段都会把 query 发送到同一台本机 **Ollama `bge-m3`**。若多个框架同时发起 `retrieve()`，Ollama 内部排队会人为拉高并扭曲 `retrieve_p50_ms / retrieve_p95_ms`。单家 39 题串行检索总耗时仅 1.5–6 秒，必须保持纯串行。
2. **禁止单框架 `memU` 内部多 batch 并行 `memorize`**：
   [`DirectLLMExecutor`](scripts/adapters/memu.py) 的后一批次会读取前一批次产出的 `memory/*.md` 做增量 patch/去重，强行跨批并发会丢掉状态演进并产生写冲突。
3. **云端 LLM 请求需防 429 拥塞**：
   特别是 `full-history` 每题上下文达 ~60k tokens，过高并发容易触发网关 TPM 限流与退避重连。

---

## 二、方案 A（已落地）：同方案内两段式解耦

在 [`scripts/eval_storytalk.py`](scripts/eval_storytalk.py) 与 [`scripts/eval_progress.py`](scripts/eval_progress.py) 中实现：

```text
每个 Adapter 串行推进：
  1. memorize（若未 --skip-memorize）          ──▶ 顺序写库，保证状态增量完整
  2. white-box N1 审计
  3. probes（两段式解耦）
     ├─ Stage 3a：纯本地串行 retrieve()       ──▶ 测出真实无争抢的 retrieve_p50/p95
     └─ Stage 3b：ThreadPoolExecutor 并发     ──▶ answer + judge 并行（默认 --llm-workers 8；
                  按原题序汇总 results            full-history 自动封顶 ≤4）
  4. negative N3（纯本地串行 retrieve + 词表匹配）
```

- **可控参数**：`--llm-workers <N>`（环境变量 `BENCH_LLM_WORKERS`，默认 `8`；设 `1` 退化为纯串行方便排查）。
- **重判加速**：`--rejudge`（`rejudge_saved_report`）及兼容旧版 `coding_balance_check` 同步接入同一线程池。
- **线程安全进度**：[`EvalProgressTracker`](scripts/eval_progress.py) 全方法加 `RLock`，`write_progress_snapshot` 使用 `.tmp.<pid>.<tid>` 原子替换，并按 `llm_workers` 缩放 `probes` 阶段权重与先验单题耗时，保持桌面悬浮窗（`bench_overlay.py`）ETA 准确。
- **实测收益（35 场 / 39 题 × 7 方案）**：将问答 + 裁判墙钟时间从 ~23 分钟压至 ~3 分钟，总耗时从 ~34 分钟降至 ~12–13 分钟；`--skip-memorize` 跑默认赛道只需 ~3 分钟。

---

## 三、方案 B（预留演进）：跨框架并行 `memorize` + 阶段调度拆分

当题库进一步扩容（例如增至 100+ 场会话、`memorize` 合计耗时超过 20–30 分钟）时，可无痛演进为 **三阶段总控管线**：

### 1. 阶段划分

```text
Phase 1（跨框架并行 `memorize`）：
  ├─ memU     （独立 SQLite + DirectLLMExecutor，内部 batch 仍严格串行）
  ├─ Hindsight（独立 pg0 + 随机 loopback 端口，LLM retain 耗时最长）
  ├─ Mem0     （独立 on-disk Qdrant + SQLite）
  └─ LCM-X    （独立 SQLite + Ollama bge-m3）
  注：baselines（no-memory / full-history / oracle）无需写库，直接进入 Phase 2

Phase 2（逐框架顺序隔离 `retrieve` + N3）：
  ├─ 顺序遍历各 Adapter，独占本机 Ollama 完成 39 题 retrieve() 与 N3 检索
  └─ 每个框架耗时仅数秒，将准备好的 `prepared_probes` 推入待作答队列

Phase 3（全局限流池并发 `answer + judge` + 白盒 `N1`）：
  └─ 全部 7 方案共享同一个全局 ThreadPoolExecutor（总并发 `max_workers=8~12`）
     同时把 `full-history` 大包任务交错错峰，避免 TPM 峰值撞车
```

### 2. 开启前必须确认的 3 个工程前置项

1. **Ollama 并行度与嵌入超时**：
   Phase 1 若 4 家同时入库且都要打本机 `11434`，需确保本机 Ollama 启动时设置了足够并发（如 `OLLAMA_NUM_PARALLEL=4`）且调大 [`LcmXConfig.embedding_query_timeout_s`](scripts/adapters/lcmx.py)（当前 `30s`，纯本地批量写期间容易被别家队列拖超时），或者在调度器里将纯向量入库 `LCM-X`（仅 10s）排在首/尾错峰。
2. **适配器生命周期管理**：
   现在 `evaluate_adapter()` 末尾会在 `finally` 里调 `adapter.close()` 关掉持久化 worker（如 `_memu_worker.py`、`hindsight-api` 子进程）。方案 B 拆开阶段后，需要等 Phase 2 的 `retrieve` 与 N3 全部结束再统一 `close()`。
3. **进度协议向后兼容升级（`EvalProgressTracker` + `bench_overlay.py`）**：
   目前 `progress.json`（`schema_version=1`）只记录单一 `adapter` / `stage` / `current` / `total`。方案 B 并行写入期需升为 `schema_version=2`（保留旧顶层字段供单槽兼容）：
   - 增加 `active_workers: [{"adapter": ..., "stage": ..., "current": ..., "total": ..., "pct": ...}]` 数组；
   - `overall_pct` 改为按各框架实际已完成权重加总（`Phase 1` 取并行慢者上界做 ETA 修正，而非线性叠加）；
   - [`bench_overlay.py`](scripts/bench_overlay.py) 在检测到 `active_workers` 长度 `> 1` 时切换成多路紧凑进度显示。
