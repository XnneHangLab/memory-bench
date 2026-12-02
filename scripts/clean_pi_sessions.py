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
        "filename": "retrieval-relevance-and-bitemporal.json",
        "id": "retrieval-relevance-and-bitemporal",
        "topic": "coding",
        "rubrics_status": "pending",
        "title": "检索过滤失灵与双时间模型",
        "summary": "开发长期记忆插件 memU 时，仅靠 embedding 余弦相似度过滤检索结果，导致用户询问“当前 pi session 的 hook 是否工作”时，系统误将主题相似但无关的 Codex/Claude 旧安装记录甚至 Markdown 表格分隔线（0.647 分）注入上下文。这段对话承接首轮技术调研之后，用户因不满前期方案过于空泛而追问本质根因：双方先后排查并锁定了“语义相似不等于对当前任务有用”“代码现状类记忆极易过时、不应压过现场 grep 核验”“单一 updated_at 会被局部修订污染，应采用区分事实有效时间与记录修改时间的双时间模型（bitemporal）”三个核心结论，并在工作仓库落了公开调研 Issue（MrXnneHang/xnnehang.top#225）。",
        "tags": ["Memory Architecture", "Embedding Trap", "Bitemporal", "Agentic Search"],
        "conclusions": [
            "仅靠余弦相似度计算相关度，可能会把 embedding model 的一些奇异值捞进来——比如和什么 query 都距离过近的特殊符号（例如 Markdown 表格分隔符 `|---|---|---|---|` 能直接打出 0.647 高分）。",
            "相关度高不等于对当前任务有用。在 coding 场景里，高度相关但已经过时的历史描述会误导修改，不如让 Agent 现场 grep 最新代码（这也是 Claude Code 放弃代码向量检索的原因）。",
            "只用单一 `updated_at` 判定新旧很容易出错：只要顺手改了一点旧记录的措辞，它的更新时间就会反超后来才发生的新事实。",
            "要解决时间倒挂，得用双时间模型（bitemporal）：把“事实什么时候生效”和“记录什么时候被修改”分开记，检索只拿需要的版本，不把整串修改历史塞进上下文。",
        ],
        "reusable_experience": [
            "检索老是召回莫名其妙的高分片段时，先检查切片里是不是混进了表格分隔线等无意义符号、或者按行切丢了标题，不要只靠死调相似度阈值。",
            "做 coding agent 的记忆时，别把容易过时的代码细节硬塞进自动召回；重点记不变的偏好与定位线索，当前状态留给 Agent 现场读文件核对。",
            "只要记忆支持后续修改，就别把数据库的更新时间当成事实发生时间。",
        ],
        "history_links": [
            "https://github.com/MrXnneHang/xnnehang.top/issues/225",
            "https://github.com/MrXnneHang/xnnehang.top/issues/217",
        ],
        "cleaning_notes": [
            "忠实切片提取自 pi 会话 u#1..u#6，完整保留核心对话、toolCall 与 toolResult；仅保留唯一直接驱动话题结论的 L55 memu-retrieval 注入（|---|---|---|---| 得 0.647 分现场命中），其余 5 条无条件后台 steer 注入（含 L68 及旁支回应 L69）、无关 SKILL 读取与 WSL 找 gh 试错均已剔除，超长网页抓取输出保留 3,500 字符上限截断。",
        ],
        "slice": {
            "rel_path": "--C--lab-memU--/2026-11-06T-retrieval-survey_42f15810-5d0d-428a-b0a6-846d85a54fea.jsonl",
            "u_start": 1,
            "u_end": 6,
            "keep_custom_lines": {55},
            "drop_raw_lines": {61, 62, 69, 80, 81, 83, 84, 85, 86, 87, 88, 97, 98},
            "max_tool_result_chars": 3500,
            "session_context": "前情（u#0，已略去长篇调研输出）：用户让助手调研 memU 为何仅靠余弦相似度会在查询“当前 pi hook 是否工作”时误召回 Codex/Claude 历史，助手输出了一轮较泛的 reranker/过滤文献调研。本切片从用户 u#1 打断并要求直击真问题开始。",
        },
    }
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
