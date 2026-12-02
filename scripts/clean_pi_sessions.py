"""Extract faithful, minimally-normalized session slices from local pi JSONL logs.

Philosophy for Coding Benchmark data:
  Real memory frameworks in production ingest authentic coding harness sessions
  (user turns, assistant prose + toolCall inputs, and toolResult outputs —
  including file reads, grep results, failing commands, and retries).
  Over-bleaching dialogues into textbook Q&A destroys ecological validity and
  severs the grounding ("无根之木") between discussion and repository actions.

What this cleaner DOES:
  1. Slices chronologically by [u_start, u_end] around the target topic.
  2. Strips session file metadata headers (session/model_change/thinking_level_change/compaction)
     and internal hidden `thinking` blocks.
  3. Preserves authentic `user`, `assistant` (text + structured `tool_calls`), `toolResult`,
     and in-session `custom_message` events untouched in wording/order.
  4. Applies minimal portable path sanitization (`~`, `<lab>/`) and verifies zero secrets.

Usage:
  python scripts/clean_pi_sessions.py --dry-run
  python scripts/clean_pi_sessions.py --write
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSIONS_ROOT = Path.home() / ".pi" / "agent" / "sessions"
OUT_DIR = ROOT / "bench" / "topics" / "coding" / "rubrics"

SECRET_PATTERNS = [
    re.compile(r"(?:mu_|sk-|ghp_|gho_|github_pat_)[A-Za-z0-9_\-]{10,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{12,}", re.IGNORECASE),
]

PATH_REWRITES = [
    (re.compile(r"/mnt/c/Users/XnneHang/", re.IGNORECASE), "~/"),
    (re.compile(r"/mnt/c/Users/XnneHang", re.IGNORECASE), "~"),
    (re.compile(r"C:[\\/]Users[\\/]XnneHang[\\/]", re.IGNORECASE), "~/"),
    (re.compile(r"C:[\\/]Users[\\/]XnneHang", re.IGNORECASE), "~"),
    (re.compile(r"C:\\\\Users\\\\XnneHang\\\\", re.IGNORECASE), "~/"),
    (re.compile(r"/mnt/c/lab/", re.IGNORECASE), "<lab>/"),
    (re.compile(r"C:[\\/]lab[\\/]", re.IGNORECASE), "<lab>/"),
]


def sanitize_str(text: str) -> str:
    for pat, repl in PATH_REWRITES:
        text = pat.sub(repl, text)
    return text


def sanitize_obj(obj: object) -> object:
    if isinstance(obj, str):
        return sanitize_str(obj)
    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items()}
    return obj


def extract_text_blocks(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                t = blk.get("text", "")
                if t:
                    parts.append(t)
        return "\n".join(parts)
    return str(content)


def truncate_tool_result(text: str, max_chars: int | None) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text
    cut = text[:max_chars].rstrip()
    # Try to end cleanly on a line boundary if it doesn't throw away too much.
    nl = cut.rfind("\n")
    if nl > int(max_chars * 0.6):
        cut = cut[:nl].rstrip()
    return f"{cut}\n... [truncated: {len(text):,} chars -> kept {len(cut):,} chars]"


def extract_faithful_slice(
    rel_path: str,
    u_start: int,
    u_end: int,
    session_context: str = "",
    keep_custom_lines: set[int] | None = None,
    drop_raw_lines: set[int] | None = None,
    max_tool_result_chars: int | None = 3500,
) -> dict:
    p = SESSIONS_ROOT / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"Missing pi session log: {p}")

    keep_custom_lines = keep_custom_lines or set()
    drop_raw_lines = drop_raw_lines or set()
    events: list[dict] = []
    u_idx = -1
    in_slice = False

    with p.open("r", encoding="utf-8", errors="replace") as f:
        for lno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ev_type = obj.get("type")

            if ev_type == "custom_message":
                if not in_slice or lno not in keep_custom_lines:
                    continue
                content = sanitize_str(str(obj.get("content", "")).strip())
                if content:
                    events.append(
                        {
                            "role": "custom_message",
                            "custom_type": obj.get("customType", "custom"),
                            "content": content,
                        }
                    )
                continue

            if ev_type != "message":
                continue

            msg = obj.get("message", {})
            role = msg.get("role")
            raw_content = msg.get("content", "")

            if role == "user":
                txt = sanitize_str(extract_text_blocks(raw_content)).strip()
                if txt:
                    u_idx += 1
                    in_slice = u_start <= u_idx <= u_end
                    if in_slice and lno not in drop_raw_lines:
                        events.append({"role": "user", "content": txt})
                continue

            if not in_slice or lno in drop_raw_lines:
                continue

            if role == "assistant":
                text_parts: list[str] = []
                tool_calls: list[dict] = []
                if isinstance(raw_content, list):
                    for blk in raw_content:
                        if not isinstance(blk, dict):
                            continue
                        btype = blk.get("type")
                        if btype == "text":
                            t = sanitize_str(blk.get("text", "")).strip()
                            if t:
                                text_parts.append(t)
                        elif btype == "toolCall":
                            tc = {
                                "id": blk.get("id", ""),
                                "name": blk.get("name", ""),
                                "arguments": sanitize_obj(blk.get("arguments", {})),
                            }
                            tool_calls.append(tc)
                elif isinstance(raw_content, str) and raw_content.strip():
                    text_parts.append(sanitize_str(raw_content).strip())

                text_joined = "\n\n".join(text_parts)
                if text_joined or tool_calls:
                    entry: dict = {"role": "assistant", "content": text_joined}
                    if tool_calls:
                        entry["tool_calls"] = tool_calls
                    events.append(entry)

            elif role == "toolResult":
                txt = truncate_tool_result(sanitize_str(extract_text_blocks(raw_content)).strip(), max_tool_result_chars)
                tr_entry = {
                    "role": "toolResult",
                    "tool_call_id": msg.get("toolCallId", ""),
                    "tool_name": msg.get("toolName", ""),
                    "is_error": bool(msg.get("isError", False)),
                    "content": txt,
                }
                events.append(tr_entry)

    # Secret safety check across serialized slice.
    serialized = json.dumps(events, ensure_ascii=False)
    for sp in SECRET_PATTERNS:
        hits = sp.findall(serialized)
        if hits:
            raise ValueError(f"Potential secret detected in {rel_path}: {hits[:3]}")

    out = {
        "session_id": 1,
        "source_session": rel_path,
        "user_turn_range": [u_start, u_end],
        "messages": events,
    }
    if session_context:
        out["context"] = session_context
    return out


SPECS = [
    {
        "filename": "embedding-retrieval-relevance.json",
        "id": "embedding-retrieval-relevance",
        "topic": "coding",
        "rubrics_status": "pending",
        "title": "Embedding 相似度过滤失灵与代码记忆时效风险",
        "summary": "开发长期记忆插件 memU 时，仅靠 embedding 余弦相似度做检索过滤，导致用户问“当前 pi session 的 hook 是否工作”时，系统误召回 Codex/Claude 旧安装记录，甚至把表格分隔线 `|---|---|---|---|` 当成 0.647 高分记忆注入上下文。用户在首轮泛泛文献调研后追问真正根因，双方共同定位到“无意义切片与跨对象混淆”“相似度不等于对当前任务有用”以及“代码场景下过时记忆不如让 Agent 现场 grep”的工程边界。",
        "tags": ["Embedding Retrieval", "Relevance Filtering", "Stale Context", "Agentic Search"],
        "conclusions": [
            "仅靠余弦相似度过滤检索结果，容易把几乎不含有效语义的排版符号或断句捞进高分候选（例如 Markdown 表格分隔符 `|---|---|---|---|` 打出 0.647 高分，以及按行切分丢失上下文标题）。",
            "相关度高不等于对当前任务有用：话题词汇重合但属于不同宿主/对象的内容（如问 pi 却命中 Codex 记录）依然拿高分，光靠切阈值解决不了，需要“对当前是否有帮助”的判断和允许空集。",
            "在 coding 场景里，高度相关但已经过时的实现描述会误导修改，不如让 Agent 现场 grep 最新代码（这也是 Claude Code 放弃代码向量检索的原因）。",
        ],
        "reusable_experience": [
            "发现向量检索老是召回莫名其妙的高分片段时，先查切片里是不是混进了表格分隔线等无效排版符号、或者按行切丢掉了标题作用域，不要只盯着调高余弦阈值。",
            "做 coding agent 的记忆时，别把容易随代码改版过时的实现细节硬塞进自动召回；重点记不变的偏好与定位线索，当前状态留给 Agent 现场读文件核对。",
        ],
        "history_links": [
            "https://github.com/MrXnneHang/xnnehang.top/issues/217",
        ],
        "cleaning_notes": [
            "拆自 pi 会话 2026-11-06 u#1..u#3，聚焦“余弦过滤失灵与代码过时记忆风险”；仅保留唯一直接引发讨论的 L55 memu-retrieval 注入（0.647 表格分隔线），剔除无关后台 hook 注入与内部 SKILL 读取，网页抓取输出保留 3,500 字符截断。",
        ],
        "slice": {
            "rel_path": "--C--lab-memU--/2026-11-06T-retrieval-survey_42f15810-5d0d-428a-b0a6-846d85a54fea.jsonl",
            "u_start": 1,
            "u_end": 3,
            "keep_custom_lines": {55},
            "drop_raw_lines": {61, 62, 69},
            "max_tool_result_chars": 3500,
            "session_context": "前情（u#0，已略去长篇文献综述）：用户让助手调研 memU 为何在查询“当前 pi hook 是否工作”时误召回 Codex/Claude 历史，本切片从用户 u#1 打断并追问真正根因开始。",
        },
    },
    {
        "filename": "bitemporal-memory-model.json",
        "id": "bitemporal-memory-model",
        "topic": "coding",
        "rubrics_status": "pending",
        "title": "单一修改时间倒挂与双时间模型调研",
        "summary": "承接关于记忆过时问题的讨论，用户设想在记忆 segment 上用 modify time / create time 判断新旧，却意识到“局部改动旧记录会让旧事实时间戳反超新事实”，而全量注入修改链又会让上下文爆炸。助手随后核对 memU 本地代码时间戳实现并调研 Graphiti、Martin Fowler 与 XTDB 的双时间模型（bitemporal），最终在 MrXnneHang/xnnehang.top#225 建了公开调研 Issue。",
        "tags": ["Bitemporal", "Memory Versioning", "Graphiti", "Data Modeling"],
        "conclusions": [
            "只用单一的 `updated_at` 或 `created_at` 无法代表记忆内容的新旧：只要局部修改了旧记录的措辞（memU 当前文本变更走删旧建新），旧事实的存储时间就会晚于后来发生的新事实。",
            "把整串修改链全量塞进检索结果会让上下文急剧膨胀，不具备可用性。",
            "成熟解法是双时间模型（bitemporal）：把“事实什么时候生效/失效”（如 Graphiti 的 `valid_at`、`invalid_at`）和“系统什么时候创建/标记失效”（`created_at`、`expired_at`）分开存储，检索时只按需选取对应版本。",
        ],
        "reusable_experience": [
            "只要记忆系统支持对旧事实重新措辞、补充或局部修订，就不要把数据库的 `created_at`/`updated_at` 当成“事实发生先后”的依据，必须把事实生效时间与记录写入时间分开。",
        ],
        "history_links": [
            "https://github.com/MrXnneHang/xnnehang.top/issues/225",
        ],
        "cleaning_notes": [
            "拆自 pi 会话 2026-11-06 u#4..u#6，聚焦“时间戳倒挂与双时间模型调研及 #225 建单”；剔除未作用于对话的后台 memu-retrieval 注入与 WSL 找 gh 路径试错，完整保留 agentic.py/models.py grep、Graphiti 源码摘录与创建 Issue #225 工具轨迹。",
        ],
        "slice": {
            "rel_path": "--C--lab-memU--/2026-11-06T-retrieval-survey_42f15810-5d0d-428a-b0a6-846d85a54fea.jsonl",
            "u_start": 4,
            "u_end": 6,
            "keep_custom_lines": set(),
            "drop_raw_lines": {80, 81, 83, 84, 85, 86, 87, 88, 97, 98},
            "max_tool_result_chars": 3500,
            "session_context": "前情（承接 u#1..u#3 对记忆过时的讨论）：双方刚确认历史演进与当前状态需要时间区分，用户随即开始推导单纯依赖 modify time/create time 是否可行的漏洞。",
        },
    },
]


def build_nodes(write: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        sess = extract_faithful_slice(**spec["slice"])
        node = {
            "id": spec["id"],
            "topic": spec["topic"],
            "rubrics_status": spec["rubrics_status"],
            "title": spec["title"],
            "summary": spec["summary"],
            "tags": spec["tags"],
            "conclusions": spec["conclusions"],
            "reusable_experience": spec["reusable_experience"],
            "history_links": spec["history_links"],
            "cleaning_notes": spec["cleaning_notes"],
            "resource": [sess],
            "probes": [],
        }
        raw_bytes = len(json.dumps(node, ensure_ascii=False))
        print(f"{spec['filename']}: {len(sess['messages'])} events, ~{raw_bytes // 1024} KB ({raw_bytes:,} chars)")
        if write:
            target = OUT_DIR / spec["filename"]
            target.write_text(json.dumps(node, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Inspect extraction stats without writing files")
    parser.add_argument("--write", action="store_true", help="Write faithful coding candidate JSON(s) into bench/topics/coding/rubrics/")
    args = parser.parse_args()
    if not args.dry_run and not args.write:
        parser.error("Specify --dry-run or --write")
    build_nodes(write=args.write)


if __name__ == "__main__":
    main()
