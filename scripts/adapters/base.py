"""Base adapter interface and built-in benchmark baselines (NoMemory, Oracle, FullHistory)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


def estimate_tokens(text: str) -> int:
    """Zero-dependency bilingual token estimator calibrated against DeepSeek's tokenizer.

    Empirical calibration on Chinese literary dialogue + English extracted summaries:
    - CJK characters: ~0.65 tokens/char (bigram/word merging)
    - ASCII words: max(1.0, len/4.8) tokens/word
    - Digits: ~(len+1)//2 tokens
    - Punctuation / underscore / newline boundaries: ~0.55 tokens/symbol
    """
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    alpha = re.findall(r"[A-Za-z]+", text)
    digits = re.findall(r"[0-9]+", text)
    punct_ws = len(re.findall(r"[^\w\s]", text)) + text.count("_") + text.count("\n")
    ascii_tok = sum(max(1.0, len(w) / 4.8) for w in alpha) + sum((len(d) + 1) // 2 for d in digits)
    return max(1, int(round(cjk * 0.65 + ascii_tok + punct_ws * 0.55)))


def flatten_messages_for_text(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Project canonical messages (with optional tool_calls/toolResult/custom_message) into user/assistant turns."""
    out: list[dict[str, str]] = []
    pending_notes: list[str] = []

    def append_turn(role: str, text: str) -> None:
        if not text:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"] = f"{out[-1]['content']}\n\n{text}"
        else:
            out.append({"role": role, "content": text})

    for msg in messages:
        role = msg["role"]
        content = str(msg.get("content", "")).strip()
        if role == "custom_message":
            if content:
                pending_notes.append(content)
        elif role == "user":
            combined = "\n\n".join([*pending_notes, content]) if pending_notes else content
            pending_notes.clear()
            append_turn("user", combined)
        elif role == "assistant":
            parts: list[str] = []
            if pending_notes:
                parts.extend(pending_notes)
                pending_notes.clear()
            if content:
                parts.append(content)
            for tc in msg.get("tool_calls", []):
                args = json.dumps(tc.get("arguments", {}), ensure_ascii=False)
                parts.append(f"[tool_call {tc.get('name', '?')}]: {args}")
            append_turn("assistant", "\n".join(parts))
        elif role == "toolResult":
            tname = msg.get("tool_name") or "tool"
            status = "error" if msg.get("is_error") else "ok"
            append_turn("assistant", f"[tool_result {tname} ({status})]:\n{content}")

    if pending_notes:
        append_turn("user", "\n\n".join(pending_notes))
    return out


@dataclass
class RetrievedChunk:
    text: str
    source: str = ""
    score: float | None = None
    track: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrieveResult:
    chunks: list[RetrievedChunk] = field(default_factory=list)
    latency_ms: float = 0.0
    raw: dict[str, Any] | None = None

    def render_context_block(self) -> str:
        if not self.chunks:
            return "(无召回记忆)"
        lines: list[str] = []
        for idx, ch in enumerate(self.chunks, start=1):
            meta_bits = [b for b in (ch.track, ch.source, f"score={ch.score:.3f}" if ch.score is not None else "") if b]
            header = f"[{idx}]" + (f" ({' | '.join(meta_bits)})" if meta_bits else "")
            lines.append(f"{header}\n{ch.text}")
        return "\n\n".join(lines)


def apply_token_budget(result: RetrieveResult, max_tokens: int) -> tuple[RetrieveResult, dict[str, int]]:
    """Trim ranked chunks so rendered context stays within `max_tokens` (keeps at least top-1 if non-empty)."""
    raw_count = len(result.chunks)
    if not result.chunks or max_tokens <= 0:
        est = estimate_tokens(result.render_context_block()) if result.chunks else 0
        return result, {
            "raw_chunks": raw_count,
            "kept_chunks": raw_count,
            "estimated_tokens": est,
        }

    kept: list[RetrievedChunk] = []
    used_tokens = 0
    for ch in result.chunks:
        cand = RetrieveResult(chunks=[*kept, ch], latency_ms=result.latency_ms, raw=result.raw)
        tok = estimate_tokens(cand.render_context_block())
        if kept and tok > max_tokens:
            break
        kept.append(ch)
        used_tokens = tok

    trimmed = RetrieveResult(chunks=kept, latency_ms=result.latency_ms, raw=result.raw)
    return trimmed, {
        "raw_chunks": raw_count,
        "kept_chunks": len(kept),
        "estimated_tokens": used_tokens,
    }


@dataclass
class MemorizeReport:
    sessions_ingested: int
    batches: int = 1
    latency_ms: float = 0.0
    artifacts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ProbePayload:
    probe_id: str
    node_id: str
    topic: str
    kind: str
    question: str
    retrieved: RetrieveResult
    retrieval_must_not: list[str] = field(default_factory=list)
    must: list[str] = field(default_factory=list)
    must_not: list[str] = field(default_factory=list)


class MemoryAdapter(ABC):
    """Unified contract mapping canonical benchmark streams to a target memory framework."""

    name: str = "base"

    @abstractmethod
    def prepare_memorize_payload(self, session: dict[str, Any]) -> Any:
        """Convert one canonical replay session into the framework's native memorize payload."""

    @abstractmethod
    def memorize(self, sessions: list[dict[str, Any]]) -> MemorizeReport:
        """Ingest canonical replay sessions into the target framework store."""

    @abstractmethod
    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        """Retrieve relevant memories for one benchmark probe question."""

    def list_stored_memories(self) -> list[dict[str, Any]]:
        """Optional white-box dump of stored memory items for Layer-1 memorize auditing."""
        return []

    def prepare_probe_payload(
        self,
        probe: dict[str, Any],
        bundle: dict[str, Any],
        retrieved: RetrieveResult,
    ) -> ProbePayload:
        topic = probe.get("topic") or bundle.get("target_topic", "storytalk")
        return ProbePayload(
            probe_id=probe["id"],
            node_id=probe["node_id"],
            topic=topic,
            kind=probe["kind"],
            question=probe["question"],
            retrieved=retrieved,
            retrieval_must_not=list(probe.get("retrieval_must_not", [])),
            must=list(probe.get("must", [])),
            must_not=list(probe.get("must_not", [])),
        )


def _format_session_transcript(session: dict[str, Any]) -> str:
    turns = flatten_messages_for_text(session["messages"])
    lines = [f"[session #{session.get('session_index', '?')} | {session.get('topic')}/{session.get('node_id')}]"]
    for t in turns:
        speaker = "User" if t["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {t['content']}")
    return "\n".join(lines)


class NoMemoryAdapter(MemoryAdapter):
    name = "no-memory"

    def prepare_memorize_payload(self, session: dict[str, Any]) -> dict[str, Any]:
        return {"skipped": True, "node_id": session.get("node_id")}

    def memorize(self, sessions: list[dict[str, Any]]) -> MemorizeReport:
        return MemorizeReport(sessions_ingested=0, batches=0, latency_ms=0.0)

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        return RetrieveResult(chunks=[], latency_ms=0.0)


def _session_to_oracle_chunks(session: dict[str, Any]) -> list[RetrievedChunk]:
    """Split one target session into chronological dialogue-exchange chunks without node_id label hints."""
    turns = flatten_messages_for_text(session["messages"])
    chunks: list[RetrievedChunk] = []
    idx = 0
    ex_idx = 0
    while idx < len(turns):
        ex_idx += 1
        cur = turns[idx]
        if cur["role"] == "user" and idx + 1 < len(turns) and turns[idx + 1]["role"] == "assistant":
            txt = f"用户：{cur['content']}\n助手：{turns[idx + 1]['content']}"
            idx += 2
        else:
            speaker = "用户" if cur["role"] == "user" else "助手"
            txt = f"{speaker}：{cur['content']}"
            idx += 1
        chunks.append(
            RetrievedChunk(
                text=txt,
                source=f"过往对话第{ex_idx}轮",
                score=1.0,
                track="memory",
                metadata={"node_id": session.get("node_id"), "exchange": ex_idx},
            )
        )
    return chunks


class OracleAdapter(MemoryAdapter):
    name = "oracle"

    def __init__(self) -> None:
        self._by_node: dict[str, list[dict[str, Any]]] = {}

    def prepare_memorize_payload(self, session: dict[str, Any]) -> dict[str, Any]:
        return {"node_id": session["node_id"], "messages": flatten_messages_for_text(session["messages"])}

    def memorize(self, sessions: list[dict[str, Any]]) -> MemorizeReport:
        self._by_node.clear()
        for s in sessions:
            if s.get("is_target_memory"):
                self._by_node.setdefault(s["node_id"], []).append(s)
        return MemorizeReport(sessions_ingested=len(sessions), batches=1, latency_ms=0.0)

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        nid = (probe or {}).get("node_id", "")
        matched = self._by_node.get(nid, [])
        chunks: list[RetrievedChunk] = []
        for s in matched:
            chunks.extend(_session_to_oracle_chunks(s))
        return RetrieveResult(chunks=chunks, latency_ms=0.0)


class FullHistoryAdapter(MemoryAdapter):
    name = "full-history"

    def __init__(self) -> None:
        self._sessions: list[dict[str, Any]] = []

    def prepare_memorize_payload(self, session: dict[str, Any]) -> dict[str, Any]:
        return {"node_id": session["node_id"], "messages": flatten_messages_for_text(session["messages"])}

    def memorize(self, sessions: list[dict[str, Any]]) -> MemorizeReport:
        self._sessions = list(sessions)
        return MemorizeReport(sessions_ingested=len(sessions), batches=1, latency_ms=0.0)

    def list_stored_memories(self) -> list[dict[str, Any]]:
        return [
            {
                "track": s.get("bucket", "history"),
                "name": f"{s.get('topic')}/{s.get('node_id')}",
                "description": f"Full raw session #{s.get('session_index')}",
                "content": _format_session_transcript(s),
                "node_id": s.get("node_id"),
                "bucket": s.get("bucket"),
                "is_target_memory": bool(s.get("is_target_memory")),
            }
            for s in self._sessions
        ]

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        chunks = [
            RetrievedChunk(
                text=_format_session_transcript(s),
                source=f"{s.get('topic')}/{s.get('node_id')}",
                score=1.0,
                track=s.get("bucket", "history"),
            )
            for s in self._sessions
        ]
        return RetrieveResult(chunks=chunks, latency_ms=0.0)
