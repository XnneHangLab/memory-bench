"""Base adapter interface and built-in benchmark baselines (NoMemory, Oracle, FullHistory)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


CODING_SYSTEM_PROMPT = (
    "你是一个负责软件工程与记忆检索架构复盘的技术助手。"
    "仅依据当前问题与检索到的工程记忆回答：保留可复用的结论、数字边界、约束与可核查线索；"
    "若没有相关记忆支撑，直接说明不确定，不编造历史结论。"
)


def companion_system_prompt(card: dict[str, Any]) -> str:
    return (
        f"你是{card.get('name', '大肥鱼')}。{card.get('identity', '')}\n"
        f"性格：{card.get('personality', '')}\n"
        f"价值观：{card.get('values', '')}\n"
        f"边界：{card.get('boundaries', '')}\n"
        f"文风：{card.get('style', '')}"
    )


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
            ctype = msg.get("custom_type", "context")
            snippet = f"[{ctype} 注入参考]\n{content}" if content else ""
            if snippet:
                pending_notes.append(snippet)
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
    system_prompt: str
    retrieved: RetrieveResult
    retrieval_must_not: list[str] = field(default_factory=list)
    must: list[str] = field(default_factory=list)
    must_not: list[str] = field(default_factory=list)

    def to_chat_messages(self) -> list[dict[str, str]]:
        ctx = self.retrieved.render_context_block()
        user_msg = (
            f"相关记忆参考（仅作历史线索，若无直接帮助可忽略）：\n{ctx}\n\n"
            f"当前问题：\n{self.question}"
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_msg},
        ]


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
        if topic == "coding":
            sys_prompt = CODING_SYSTEM_PROMPT
        else:
            sys_prompt = companion_system_prompt(bundle.get("companion_card", {}))
        return ProbePayload(
            probe_id=probe["id"],
            node_id=probe["node_id"],
            topic=topic,
            kind=probe["kind"],
            question=probe["question"],
            system_prompt=sys_prompt,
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
        chunks = [
            RetrievedChunk(text=_format_session_transcript(s), source=s["node_id"], score=1.0, track="oracle")
            for s in matched
        ]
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
