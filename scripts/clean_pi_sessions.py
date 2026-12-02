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
    re.compile(r"\b(?:mu_|sk-|ghp_|gho_|github_pat_)[A-Za-z0-9_\-]{10,}"),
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
    text = text.replace("\r\n", "\n").replace("\r", "\n")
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


def resolve_session_path(rel_path: str) -> Path:
    if rel_path.startswith("scratch:"):
        sub = rel_path.removeprefix("scratch:")
        matches = sorted((Path.home() / ".gemini" / "antigravity-cli" / "brain").glob(f"*/scratch/{sub}"))
        if not matches:
            raise FileNotFoundError(f"Missing continuation session log for {rel_path}")
        return matches[-1]
    p = SESSIONS_ROOT / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"Missing pi session log: {p}")
    return p


def extract_faithful_slice(
    rel_path: str,
    u_start: int,
    u_end: int,
    session_context: str = "",
    keep_custom_lines: set[int] | None = None,
    drop_raw_lines: set[int] | None = None,
    max_tool_result_chars: int | None = 3500,
) -> dict:
    p = resolve_session_path(rel_path)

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
        "title": "Embedding 相似度偏向边界与记忆检索过滤约束",
        "summary": "给写代码的 AI 助手开发记忆插件 memU 时，系统仅靠向量的余弦相似度挑历史记忆，结果用户一问当前会话里的插件有没有正常加载，系统不仅错召回了其他工具的旧安装记录，还把 Markdown 表格分隔线 `|---|---|---|---|` 当成 0.647 高分记忆塞进上下文。对话先查出按行切分丢失背景和“代码现状易过时不如让助手现场搜索”的工程边界，接着用本机实测和去均值残差计算证实：特定模型（当时测试的 `voyage-3.5-lite` 省略 `input_type`）确实可能把无语义格式符、标点和客套词聚在语料公共方向与低信息区附近，但不同模型因训练负例、分词与池化方式不同，偏向并不一样。最后把防线落到不依赖单个模型的四条系统约束上：进库前筛掉纯排版片段、记录来源时间、按作用域硬过滤、召回后允许整批不注入。",
        "tags": [
            "Embedding Retrieval",
            "Anisotropy & Hubness",
            "Relevance Filtering",
            "Stale Context",
            "Agentic Search",
        ],
        "conclusions": [
            "并非所有 embedding 模型都会把 `|---|---|---|---|` 排进高分：本机对 `voyage-3.5-lite`（省略 `input_type`）的 1,951 条片段实测显示，这类偏向取决于具体模型的对比学习负例、分词切法、池化方式（mean / [CLS] / last-token）以及查询与文档模式设置。",
            "特定模型之所以会把排版符号和客套词“粘”在大量查询附近，往往有两层几何成因：一是受向量空间各向异性影响，无明确主题的片段容易贴近整库平均方向（`|---|---|---|---|` 与文档均值余弦达 0.820）；二是即使扣掉这个公共方向，标点（`，` 残差余弦 0.763）与分隔线仍共享同一片低信息特征区，而 `猫`（0.134）和 `git status`（0.057）则会明显偏开。",
            "高相似度不等于对当前任务有用：话题词汇重合但跨对象/跨宿主的旧记录，以及随代码改版很快过时的实现细节，靠单一余弦 cut-off（如 0.55/0.65）或直接换个 embedding 模型都拦不住。",
            "真正不依赖模型的防线在于工程结构本身：入库分段时跳过纯结构符号并保留标题/列背景、给记忆绑定来源/时间/适用对象、排序前按作用域硬约束、把召回和自动注入拆开并允许返回空集（代码现况优先让助手现场 grep 核验）。",
        ],
        "reusable_experience": [
            "遇到向量检索把表格线、标点或客套词打出高分时，不要只调高余弦阈值或盲目换模型，先检查切分是否把纯格式行独立入库，以及编码接口有没有正确传 `query`/`document` 模式。",
            "可以用“普通实词 vs 标点/分隔线”和“去掉语料平均方向后的残差余弦”快速排查模型是不是长出了低信息聚集区。",
            "做 coding agent 记忆时，只自动保留稳定的偏好、决策理由和排查线索，把易过时的当前代码状态留给 `grep`/读文件现场核验，并让检索层在所有候选都无用时合法返回空结果。",
        ],
        "history_links": [
            "https://github.com/MrXnneHang/xnnehang.top/issues/217",
        ],
        "cleaning_notes": [
            "合并自 pi 会话 2026-11-06 u#1..u#3 与同会话分支续聊 u#4..u#6：前半保留唯一直接引发讨论的 L55 memu-retrieval 注入（0.647 表格分隔线），后半完整保留针对不同 embedding 模型向量几何与残差余弦的真实多轮核查及四条结构性约束；仅剔除无关后台 hook 注入、冗余全局列目录/错抓页面工具调用与内部 SKILL 读取，并做路径脱敏与 3,500 字符截断。",
        ],
        "session_context": "前情（u#0，已略去长篇文献综述）：用户让助手调研 memU 为何在查询“当前 pi hook 是否工作”时误召回 Codex/Claude 历史，本切片从用户 u#1 打断并追问真正根因开始，一直延续到核实不同 embedding 模型几何偏向边界并收敛系统级工程约束。",
        "source_session_label": "--C--lab-memU--/2026-11-06T-retrieval-survey_42f15810-5d0d-428a-b0a6-846d85a54fea.jsonl (u#1..u#3) + continuation pi session (u#4..u#6)",
        "segments": [
            {
                "rel_path": "--C--lab-memU--/2026-11-06T-retrieval-survey_42f15810-5d0d-428a-b0a6-846d85a54fea.jsonl",
                "u_start": 1,
                "u_end": 3,
                "keep_custom_lines": {55},
                "drop_raw_lines": {61, 62, 69},
                "max_tool_result_chars": 3500,
            },
            {
                "rel_path": "scratch:pi_sessions/fork_after_u3.jsonl",
                "u_start": 4,
                "u_end": 6,
                "keep_custom_lines": set(),
                "drop_raw_lines": {69, 70, 71, 72, 99, 100},
                "max_tool_result_chars": 3500,
            },
        ],
    },
]


def build_session_from_spec(spec: dict) -> dict:
    if "segments" in spec:
        segs = spec["segments"]
        merged_messages: list[dict] = []
        u_start = segs[0]["u_start"]
        u_end = segs[-1]["u_end"]
        for seg in segs:
            part = extract_faithful_slice(**seg)
            merged_messages.extend(part["messages"])
        serialized = json.dumps(merged_messages, ensure_ascii=False)
        for sp in SECRET_PATTERNS:
            hits = sp.findall(serialized)
            if hits:
                raise ValueError(f"Potential secret detected in {spec['id']}: {hits[:3]}")
        out = {
            "session_id": 1,
            "source_session": spec["source_session_label"],
            "user_turn_range": [u_start, u_end],
            "messages": merged_messages,
        }
        if spec.get("session_context"):
            out["context"] = spec["session_context"]
        return out
    return extract_faithful_slice(**spec["slice"])


def build_nodes(write: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        sess = build_session_from_spec(spec)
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
