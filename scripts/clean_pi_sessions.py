"""Deterministically clean and extract curated coding sessions from local pi JSONL logs.

Usage:
  python scripts/clean_pi_sessions.py --dry-run
  python scripts/clean_pi_sessions.py --write

Reads from local archive under ~/.pi/agent/sessions/ and writes normalized
pending-rubrics candidate nodes into bench/topics/coding/rubrics/.
Offline benchmark validation (scripts/check_bench.py) does NOT depend on local
~/.pi logs; this script is only needed when re-extracting from raw archives.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSIONS_ROOT = Path.home() / ".pi" / "agent" / "sessions"
OUT_DIR = ROOT / "bench" / "topics" / "coding" / "rubrics"

# Pure harness/tool-progress preambles left behind once toolCall/toolResult blocks are stripped.
HARNESS_PROGRESS_PREFIXES = (
    "我先直接读取",
    "我先读",
    "我先查",
    "我先核对",
    "我先检查",
    "我先确认",
    "我先沿",
    "我先看",
    "我会先",
    "我会按 ponytail",
    "我按 ponytail",
    "我会把这条账号限制",
    "我会把全局规则改成",
    "我会撤掉",
    "我会删掉它",
    "我会把当前提示词改动",
    "仓库里没有 `rg`",
    "我会检查这次查看 PR",
    "我检查一下 PR 的最新 CI",
    "安装指南已删掉",
    "我理解你说的是去掉",
    "明白，我撤掉",
    "明白，是直接更新",
    "可以，先改",
    "好，这次明确把",
    "当前工作区有大量未提交改动",
    "当前没有未提交或未跟踪文件",
    "复杂度的",
    "复杂度没有增加：仍然是",
    "CI 中 Ruff 已通过，失败的是验收测试的 mypy",
    "CI 已跑完，失败的是一项文档测试",
    "本地已复现并修复，相关的",
    "全量测试已跑完：",
    "两层转换已移除",
    "验证完成：相关测试",
    "真实 Claude session 已启动",
    "这轮真实请求完成了",
    "查到了，是在今天",
    "确认了：",
    "继续。",
    "已创建成功",
    "Issue 已创建成功",
    "交换入口的前四次实验",
    "正向组已看到",
    "24 次补充实验全部完成",
    "这批实验跑完了",
    "前两轮完成",
    "正在等待",
    "接下来我会",
    "接下来做全量检查",
    "我会清理这次 PR",
    "我先用 `uv tool`",
    "覆盖安装已完成",
    "我已经按",
    "先直接回答",
    "我在核对",
    "我再核对一下",
    "我再沿着",
    "我先按",
    "我会把 #797",
    "我先看社区任务目录",
    "我会按 no-negative-echo",
    "我先只读检查目标",
)

# Short standalone noise sentences inside multi-paragraph assistant replies.
HARNESS_INLINE_PATTERNS = [
    re.compile(r"\s*这里按\s*ponytail\s*的最小修改原则处理[^。\n]*。"),
    re.compile(r"\s*这里会按\s*ponytail\s*的最小改动原则处理[^。\n]*。"),
    re.compile(r"\s*这次会按\s*ponytail\s*的最小[^。\n]*。"),
    re.compile(r"\s*PR\s*描述也会按\s*no-negative-echo\s*技能整理[^。\n]*。"),
    re.compile(r"\n*查看：`?read\s+[^\n`]+`?"),
    re.compile(r"\s*当前工作区有大量未提交改动[^。\n]*。"),
    re.compile(r"^我会基于最新 `main` 建独立分支[^。\n]*。\s*"),
]

# Local workstation path normalization to keep benchmark fixtures portable and clean.
PATH_REWRITES = [
    (re.compile(r"C:[\\/]Users[\\/]XnneHang[\\/]\.pi[\\/]agent[\\/]AGENTS\.md", re.IGNORECASE), "~/.pi/agent/AGENTS.md"),
    (re.compile(r"C:[\\/]Users[\\/]XnneHang[\\/]\.pi[\\/]AGENTS\.md", re.IGNORECASE), "~/.pi/AGENTS.md"),
    (re.compile(r"C:[\\/]Users[\\/]XnneHang[\\/]\.memu", re.IGNORECASE), "~/.memu"),
    (re.compile(r"C:[\\/]Users[\\/]XnneHang[\\/]AppData[\\/]Local[\\/]Temp[\\/]", re.IGNORECASE), "<TEMP>/"),
    (re.compile(r"C:[\\/]Users[\\/]XnneHang", re.IGNORECASE), "~"),
    (re.compile(r"C:[\\/]lab[\\/]memU(?:-[A-Za-z0-9_.-]+)?[\\/]", re.IGNORECASE), "<memU>/"),
    (re.compile(r"C:[\\/]lab[\\/]memU(?:-[A-Za-z0-9_.-]+)?", re.IGNORECASE), "<memU>"),
    (re.compile(r"C:[\\/]lab[\\/]", re.IGNORECASE), "<lab>/"),
]


def extract_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                t = blk.get("text", "")
                if t:
                    parts.append(t)
        return "\n".join(parts).strip()
    return str(content).strip()


def normalize_text(text: str) -> str:
    text = re.sub(r"<file name=\"[^\"]+\">\s*", "", text)
    text = re.sub(r"\s*</file>", "", text)
    for pat, repl in PATH_REWRITES:
        text = pat.sub(repl, text)
    for pat in HARNESS_INLINE_PATTERNS:
        text = pat.sub("", text)
    # Strip trailing whitespace introduced by Windows TUI box/scroll copies.
    lines = [ln.rstrip() for ln in text.splitlines()]
    text = "\n".join(lines)
    # Collapse excess blank lines created by removals or TUI padding.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_harness_narration(text: str, total_in_group: int, idx_in_group: int) -> bool:
    """Return True for intermediate tool-narration bubbles when another reply follows."""
    stripped = text.strip()
    if not stripped:
        return True
    # Only drop intermediate progress updates when there is a subsequent assistant message for the same turn,
    # OR if the entire bubble is purely a tool-planning sentence before finishing.
    if idx_in_group < total_in_group - 1:
        for pref in HARNESS_PROGRESS_PREFIXES:
            if stripped.startswith(pref):
                return True
        if len(stripped) < 180 and any(
            k in stripped
            for k in ("正在核对", "我会先", "我先查", "我先读", "我先核对", "正在等待", "接下来会", "接下来做")
        ):
            return True
    return False


def load_slice(
    rel_path: str,
    u_start: int,
    u_end: int,
    drop_user_indices: set[int] | None = None,
    session_context: str = "",
) -> dict:
    drop_user_indices = drop_user_indices or set()
    p = SESSIONS_ROOT / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"Missing pi session log: {p}")

    # Collect raw user turns paired with their assistant text bubbles.
    grouped_turns: list[tuple[int, str, list[str]]] = []
    u_idx = -1
    cur_user: str | None = None
    cur_assts: list[str] = []

    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("type") != "message":
                continue
            msg = obj.get("message", {})
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            txt = extract_text(msg.get("content", ""))
            if not txt:
                continue
            if role == "user":
                if cur_user is not None:
                    grouped_turns.append((u_idx, cur_user, cur_assts))
                u_idx += 1
                cur_user = txt
                cur_assts = []
            else:
                if cur_user is not None:
                    cur_assts.append(txt)
    if cur_user is not None:
        grouped_turns.append((u_idx, cur_user, cur_assts))

    messages: list[dict[str, str]] = []
    last_user_norm: str | None = None

    for idx, raw_u, raw_assts in grouped_turns:
        if idx < u_start or idx > u_end:
            continue
        if idx in drop_user_indices:
            continue
        u_clean = normalize_text(raw_u)
        if not u_clean:
            continue
        # Deduplicate accidental TUI double-paste user turns (where first turn got 0 replies).
        u_comp = re.sub(r"\s+", " ", u_clean)
        if u_comp == last_user_norm and messages and messages[-1]["role"] == "user":
            continue
        if u_comp == last_user_norm and not raw_assts:
            continue

        cleaned_assts: list[str] = []
        for i, raw_a in enumerate(raw_assts):
            a_clean = normalize_text(raw_a)
            if is_harness_narration(a_clean, len(raw_assts), i):
                continue
            if a_clean:
                cleaned_assts.append(a_clean)

        if not cleaned_assts and raw_assts:
            # Fallback to final bubble if heuristic stripped everything.
            fallback = normalize_text(raw_assts[-1])
            if fallback:
                cleaned_assts.append(fallback)

        # Avoid consecutive duplicate user bubbles without response.
        if messages and messages[-1]["role"] == "user" and u_comp == re.sub(r"\s+", " ", messages[-1]["content"]):
            if cleaned_assts:
                messages.append({"role": "assistant", "content": "\n\n".join(cleaned_assts)})
            continue

        messages.append({"role": "user", "content": u_clean})
        last_user_norm = u_comp
        if cleaned_assts:
            messages.append({"role": "assistant", "content": "\n\n".join(cleaned_assts)})

    out = {"source_session": rel_path, "user_turn_range": [u_start, u_end], "messages": messages}
    if session_context:
        out["session_context"] = session_context
    return out


SPECS = [
    {
        "filename": "retrieval-relevance-and-bitemporal.json",
        "id": "retrieval-relevance-and-bitemporal",
        "topic": "coding",
        "rubrics_status": "pending",
        "title": "检索相关性过滤失灵与双时间模型调研",
        "tags": ["Memory Architecture", "Embedding Trap", "Bitemporal", "Agentic Search"],
        "conclusions": [
            "高余弦相似度（甚至 Markdown 表格分隔线 `|---|---|---|---|` 也能达到 0.647）不等于“对当前问题有用”，不能靠单一阈值判定相关性。",
            "在 coding 场景里，高度相关但已过时的历史记忆比不召回更危险（这也是 Claude Code 曾取消 embedding 检索并转向 grep/agentic search 现场核验的工程原因）。",
            "单一 `updated_at` 会在局部修改 segment 时把旧事实时间戳刷新到新事实之后；正确方向是双时间模型（bitemporal），区分“事实何时生效”与“记录何时修改”，检索时按需选取切片而不是把完整修改链塞进上下文。",
        ],
        "reusable_experience": [
            "遇到记忆检索误注入无关高分片段时，优先追查“分段切碎丢上下文（如按行跳过标题）、Markdown 无意义格式入库、事实有效期未隔离”，而不是反复微调余弦 cut-off。",
            "涉及代码当前状态与运行时排查时，允许空集返回并优先让 Agent 查现场代码/日志，记忆系统重点存路径线索与稳定约定，不存易腐烂状态。",
        ],
        "history_links": [
            "https://github.com/MrXnneHang/xnnehang.top/issues/225",
            "https://github.com/MrXnneHang/xnnehang.top/issues/217",
        ],
        "cleaning_notes": [
            "已剥离 <file> 临时提示词壳与 11 次 memu-retrieval custom_message 自动注入，移除 compaction 摘要、thinking 与 toolCall/toolResult；跳过仅作指令拆解的 u#0 模板长提示，保留 u#1..u#6 核心技术推演。",
        ],
        "slices": [
            {
                "rel_path": "--C--lab-memU--/2026-11-06T-retrieval-survey_42f15810-5d0d-428a-b0a6-846d85a54fea.jsonl",
                "u_start": 1,
                "u_end": 6,
                "session_context": "调研 memU 余弦阈值过滤误注入跨宿主历史的问题后，User 觉得第一轮方案太泛并追问真正根因与工程解法。",
            }
        ],
    },
    {
        "filename": "testcase-necessity-and-overtesting.json",
        "id": "testcase-necessity-and-overtesting",
        "topic": "coding",
        "rubrics_status": "pending",
        "title": "Testcase 必要性边界：区分数据契约回归测试与过度测试",
        "tags": ["Testing Philosophy", "Over-Testing", "CI Boundary", "Coding Preference"],
        "conclusions": [
            "只写“必要”的 testcase，警惕 AI agent 习惯性的 everything-needs-tests 仪式：能够低成本抓住真实发生过的静默 Bug、且验证外部输入/输出数据契约（如显式 `null` 读写保真）的回归测试值得保留。",
            "用 `assert \"固定句子\" in markdown` 去校验 `INSTALL.md` / `UNINSTALL.md` / prompt 模板属于无效的过度测试（`test_task_naming.py`、`test_bridging_job_format.py`、`UNINSTALL.md` 脱敏文案断言均如此）——它们既不能验证 Agent 真实执行行为，还会把文档锁死在冗余套话上。",
            "真实 Agent 行为验证应尽量下沉：把确定性逻辑（环境判断、配置读写、卸载清理、幂等检查）收进 CLI 代码并用常规 CI 测死，同时保持 Markdown 引导文档极简。",
        ],
        "reusable_experience": [
            "审查 PR 测试代码时，若发现测试只断言提示词/文档里的静态文本，或为简单赋值与内部调用顺序堆砌大量 mock 断言，应果断删减。",
            "当用户质疑“这个测试测啥 / 是否有必要 pin 到 testcase”时，从“是否捕捉了隐蔽的数据契约错误”与“脱离实现重构后是否仍成立”两个维度解释或瘦身。",
        ],
        "history_links": [
            "https://github.com/NevaMind-AI/memU/pull/723",
            "https://github.com/NevaMind-AI/memU/pull/748",
            "https://github.com/NevaMind-AI/memU/pull/769",
            "https://github.com/NevaMind-AI/memU/pull/796",
        ],
        "cleaning_notes": [
            "从 4 段跨周真实开发会话抽取聚焦于测试边界的切片，剥离工具调用轨迹、AGENTS/ponytail 合规自白、冗余 CI 全量跑批中间汇报及本地绝对路径。",
        ],
        "slices": [
            {
                "rel_path": "--C--lab-memU--/2026-10-12T08-15-35-564Z_01a12f2e-728c-7205-a495-836a65d4ac6b.jsonl",
                "u_start": 7,
                "u_end": 10,
                "session_context": "Review NevaMind-AI/memU#723（修复 ToolCall arguments 显式 null 被丢失成 {} 的边界）时讨论测试必要性。",
            },
            {
                "rel_path": "--C--lab-memU--/2026-10-21T02-34-54-508Z_01a15c4f-c6ab-7489-83c5-ade0f6e47aaf.jsonl",
                "u_start": 122,
                "u_end": 124,
                "session_context": "打磨 PR #748 安装指南时，User 直接指出 test_task_naming.py 里的文本 assert 没必要。",
            },
            {
                "rel_path": "--C--lab-memU--/2026-10-29T01-19-58-929Z_01a1853e-0dd1-717a-909d-b539b21bb0b2.jsonl",
                "u_start": 81,
                "u_end": 85,
                "session_context": "创建 PR #769 禁止记忆输出 Markdown 表格后，User 排查冗余测试文件与多余 README 修改。",
            },
            {
                "rel_path": "--C--lab-memU--/2026-10-31T04-06-27-645Z_01a19023-303c-73c0-a8b1-fbe1305526d9.jsonl",
                "u_start": 64,
                "u_end": 66,
                "session_context": "讨论如何给安装/卸载流程设计不依赖垃圾文本断言的可测试架构（PR #796 背景讨论）。",
            },
            {
                "rel_path": "--C--lab-memU--/2026-10-31T04-06-27-645Z_01a19023-303c-73c0-a8b1-fbe1305526d9.jsonl",
                "u_start": 340,
                "u_end": 342,
                "session_context": "PR #796 因 CI 的文档文案断言阻塞后，拍板让 CLI 接管 uninstall 并精简引导文档。",
            },
        ],
    },
    {
        "filename": "pr-account-and-commit-style.json",
        "id": "pr-account-and-commit-style",
        "topic": "coding",
        "rubrics_status": "pending",
        "title": "Git / PR 账号边界、Commit 风格对齐与合入红线",
        "tags": ["Git Workflow", "PR Etiquette", "Commit Style", "Account Boundary"],
        "conclusions": [
            "账号分工铁律：本地 `git commit` 作者始终使用 `MrXnneHang`；在**公开仓库**提交 PR/Issue/Comment 使用 `xnne-bot`，在**私有仓库**使用 `MrXnneHang`。",
            "Agent 权限红线：严禁 Agent 使用 `MrXnneHang` 执行 PR approve 或 merge（即便 `xnne-bot` 缺乏写权限也不得擅自切号）；即使 User 询问“可以合入吗”，Agent 也只检查并汇报 CI/评审/冲突状态，最终 merge 动作由 User 本人执行。",
            "Commit / PR 标题风格跟目标仓库既有惯例走，不能套用全局 `gitmoji` 规则（例如 `memU` 明确无 gitmoji，且 squash `--subject` 不得绕开风格校验）；在受合规监控（如 Vanta）的仓库中，不为了修正已合入主干的格式瑕疵而 force-push 改写历史。",
            "PR 发现重叠时必须保留原作者测试与 `Co-authored-by` 署名；合入前应提供一版说明动机、方案与类型的白话总结。",
        ],
        "reusable_experience": [
            "任何跨仓协作任务开始前，先确认仓库公开/私有属性并核对 `gh auth status` 与 git user；提 PR 前先看最近 10 条 commit 风格（有无 gitmoji / scope 约定）。",
            "准备合入 PR 时，汇报清晰状态即可收手，把点击 Merge 留给人类。",
        ],
        "history_links": [
            "https://github.com/NevaMind-AI/memU/pull/727",
            "https://github.com/NevaMind-AI/memU/pull/730",
            "https://github.com/NevaMind-AI/memU/pull/756",
        ],
        "cleaning_notes": [
            "合并 3 段确立 Git/PR/Commit 规范的真实会话切片；剔除重复粘贴的 u#15、memu-retrieval 注入、过程性步骤汇报及末尾文件路径提示。",
        ],
        "slices": [
            {
                "rel_path": "--C--lab-survey--/2026-10-15T08-15-26-518Z_01a13ea1-6336-77b0-ba67-592482ac1403.jsonl",
                "u_start": 0,
                "u_end": 1,
                "session_context": "统一 Windows 与 WSL 下 MrXnneHang（commit / 私有仓）和 xnne-bot（公开仓 PR）的账号切换标准。",
            },
            {
                "rel_path": "--C--lab-memU--/2026-10-16T02-41-58-923Z_01a14296-748b-7780-8e5d-7bdd64587147.jsonl",
                "u_start": 8,
                "u_end": 22,
                "drop_user_indices": {15},
                "session_context": "合入 PR #730 与补签 PR #727 Co-author 过程中，确立严禁 MrXnneHang 代签合并与按仓库风格决定 gitmoji 的铁律。",
            },
            {
                "rel_path": "--C--lab-memU--/2026-10-23T08-39-24-237Z_01a167ea-334c-76fd-b5dc-9fe88298c5ca.jsonl",
                "u_start": 31,
                "u_end": 32,
                "session_context": "PR #756 验收后 Agent 直接执行合并，User 明确立下“PR merge 由我手动执行”的边界。",
            },
        ],
    },
    {
        "filename": "minimal-readme-and-docs.json",
        "id": "minimal-readme-and-docs",
        "topic": "coding",
        "rubrics_status": "pending",
        "title": "文档与 README 极简原则：不暴露内部细节，不重复转述社区议题",
        "tags": ["Documentation", "README Discipline", "Minimalism", "Open Source Etiquette"],
        "conclusions": [
            "用户不需要在 `README.md` 里感知底层实现与内部边界（例如 embedding 客户端空批处理、proxy 优先级、内部记忆格式约束），这类行为应由回归测试固定，不在 README 扩写。",
            "Agent 引导文档与安装文档应尽量去掉专属话术、状态机讲解与版本迭代注记——直接删除易过时段落比改版后逐处同步维护更能从源头避免文档腐烂。",
            "引用社区贡献者提出的好 issue（如 `#797`）时，直接在任务清单链接原始 issue 即可，不把人家已写清楚的细节再抄一遍放进仓库 docs，避免显得像剥夺原作者贡献。",
        ],
        "reusable_experience": [
            "修小 bug 或新增内部选项开 PR 时，默认克制“顺手写一段 README/文档”的冲动；Review 他人 PR 看到与用户使用无关的 README 扩写时，温和请对方删掉。",
            "整理社区任务或外部 issue 引用时，链接原报告 + 标明认领人即可，减少二手搬运。",
        ],
        "history_links": [
            "https://github.com/NevaMind-AI/memU/pull/756",
            "https://github.com/NevaMind-AI/memU/pull/775",
            "https://github.com/NevaMind-AI/memU/issues/790",
            "https://github.com/NevaMind-AI/memU/issues/797",
        ],
        "cleaning_notes": [
            "选取 3 段分别对应安装指南瘦身（#756）、Review PR 移除 README 扩写（#775）以及尊重原 issue 贡献（#797）的真实对话切片，脱敏本机路径并剥离中间工具播报。",
        ],
        "slices": [
            {
                "rel_path": "--C--lab-memU--/2026-10-23T08-39-24-237Z_01a167ea-334c-76fd-b5dc-9fe88298c5ca.jsonl",
                "u_start": 28,
                "u_end": 29,
                "session_context": "收敛 PR #756，删掉 101 行内部机制与体验话术说明。",
            },
            {
                "rel_path": "--C--lab-memU--/2026-11-02T01-39-27-477Z_01a199e9-526b-764e-abaf-e8beeb8dc04f.jsonl",
                "u_start": 7,
                "u_end": 9,
                "session_context": "Review PR #775 时让贡献者移除多余的 embedding client README 说明。",
            },
            {
                "rel_path": "--C--lab-memU--/2026-11-09T07-06-23-806Z_01a1bf21-28bd-710a-bd79-656cd98f1050.jsonl",
                "u_start": 3,
                "u_end": 6,
                "session_context": "整理社区 issue #797 到任务清单时决定只留链接不抄写 docs。",
            },
        ],
    },
    {
        "filename": "simplicity-over-maintenance-debt.json",
        "id": "simplicity-over-maintenance-debt",
        "topic": "coding",
        "rubrics_status": "pending",
        "title": "复杂度与边界取舍：拒绝维护债务与虚假的弱防御",
        "tags": ["Simplicity", "Maintenance Debt", "Architecture Tradeoff", "Keep It Simple"],
        "conclusions": [
            "对极小且不值得引入多版本兼容的边界，宁可保持单一规范并允许静默覆盖，也不要为它层层堆叠 `%20` 编码、fallback 回退与迁移脚本——那些都是长期维护债务。",
            "如果一组输入变体根本无法用机械规则穷举（如 `PersonalMemory`、`Personl_Memory`、近义不同名），只保留一层不完整的自动 formatting 反而会扭曲记录身份、制造“虚假且脆弱的防御”，不如干脆拿掉转换层，把语义归并权交给 Agent、服务端按精确身份忠实执行。",
            "非高频边界优先保证主路径简单可用，不因把所有理论边角处理完而让项目停留在设计阶段。",
        ],
        "reusable_experience": [
            "当遇到“加一层启发式正则/字符串规范化去兜底少量异常输入”的方案时，先反问一句：它能穷举所有变体吗？会不会反而掩盖或篡改真实身份？若不能且只会带来双套状态，优先简化或删掉那一层。",
        ],
        "history_links": [
            "https://github.com/NevaMind-AI/memU/pull/718",
            "https://github.com/NevaMind-AI/memU/pull/733",
            "https://github.com/NevaMind-AI/memU/issues/776",
            "https://github.com/NevaMind-AI/memU/pull/778",
        ],
        "cleaning_notes": [
            "截取围绕 recall-file 命名边界从 #718 到 #778 两轮演进的真实决策片段，合并重复粘贴与工具过渡句，保留最核心的工程取舍推演。",
        ],
        "slices": [
            {
                "rel_path": "--C--lab-memU--/2026-10-13T03-20-57-372Z_01a13347-0f1b-724b-9910-6dc125649685.jsonl",
                "u_start": 0,
                "u_end": 3,
                "session_context": "Review PR #718 时拒绝为兼容空格引入 %20 编码与重型回退逻辑。",
            },
            {
                "rel_path": "--C--lab-memU--/2026-11-02T01-39-27-477Z_01a199e9-526b-764e-abaf-e8beeb8dc04f.jsonl",
                "u_start": 16,
                "u_end": 19,
                "session_context": "复盘 #776 后决定撤掉两层半成品 formatting，让服务忠实执行 Agent 提交的精确名字（PR #778）。",
            },
        ],
    },
]


def build_nodes(write: bool) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nodes = []
    for spec in SPECS:
        resource = []
        for idx, sl in enumerate(spec["slices"], start=1):
            cleaned = load_slice(**sl)
            session_obj = {
                "session_id": idx,
                "source_session": cleaned["source_session"],
                "user_turn_range": cleaned["user_turn_range"],
                "messages": cleaned["messages"],
            }
            if "session_context" in cleaned:
                session_obj["context"] = cleaned["session_context"]
            resource.append(session_obj)

        node = {
            "id": spec["id"],
            "topic": spec["topic"],
            "rubrics_status": spec["rubrics_status"],
            "title": spec["title"],
            "tags": spec["tags"],
            "conclusions": spec["conclusions"],
            "reusable_experience": spec["reusable_experience"],
            "history_links": spec["history_links"],
            "cleaning_notes": spec["cleaning_notes"],
            "resource": resource,
            "probes": [],
        }
        nodes.append((spec["filename"], node))
        total_msgs = sum(len(s["messages"]) for s in resource)
        print(f"{spec['filename']}: {len(resource)} sessions, {total_msgs} messages")
        if write:
            target = OUT_DIR / spec["filename"]
            target.write_text(json.dumps(node, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return nodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Inspect extraction counts without writing files")
    parser.add_argument("--write", action="store_true", help="Write cleaned coding candidate JSONs into bench/topics/coding/rubrics/")
    args = parser.parse_args()
    if not args.dry_run and not args.write:
        parser.error("Specify --dry-run or --write")
    build_nodes(write=args.write)


if __name__ == "__main__":
    main()
