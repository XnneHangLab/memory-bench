"""Native memsearch retrieval over one run's replayed Markdown files."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from .base import MemoryAdapter, MemorizeReport, RetrievedChunk, RetrieveResult, flatten_messages_for_text


class MemSearchAdapter(MemoryAdapter):
    name = "memsearch"

    def __init__(self, run_dir: Path, *, model: str = "bge-m3", base_url: str = "http://127.0.0.1:11434",
                 top_k: int = 10, fresh_db: bool = False) -> None:
        if top_k < 1:
            raise ValueError("memsearch top_k must be positive")
        self.root = run_dir.resolve() / "memsearch_db"
        self.docs = self.root / "sessions"
        self.model = model
        self.base_url = base_url.rstrip("/").removesuffix("/v1") + "/v1"
        self.top_k = top_k
        self._fresh = fresh_db
        self._engine = None
        # Probe threads share one async embedding client, hence one serialized loop.
        self._lock = Lock()
        self._runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)

    def _ensure_ready(self) -> None:
        if self._engine is not None:
            return
        try:
            from memsearch import MemSearch
        except ImportError as exc:
            raise RuntimeError('Install optional dependency with uv run --with "memsearch==0.4.30"') from exc
        if self._fresh and self.root.exists():
            shutil.rmtree(self.root)
        self._fresh = False
        self.docs.mkdir(parents=True, exist_ok=True)
        self._engine = MemSearch(
            paths=[self.docs], milvus_uri=str(self.root / "milvus.db"),
            embedding_provider="openai", embedding_model=self.model,
            embedding_base_url=self.base_url, embedding_api_key="ollama",
        )

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None
                self._runner.close()
                self._runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)

    def prepare_memorize_payload(self, session: dict[str, Any]) -> str:
        turns = flatten_messages_for_text(session["messages"])
        lines = [f"# Session {int(session['session_index'])} | {session.get('simulated_timestamp') or 'undated'}"]
        lines.extend(f"**{t['role']}**: {t['content']}" for t in turns)
        return "\n\n".join(lines) + "\n"

    def memorize(self, sessions: list[dict[str, Any]], *,
                 progress_cb: Callable[[dict[str, Any]], None] | None = None) -> MemorizeReport:
        start = time.monotonic()
        artifacts = []
        self._ensure_ready()
        for i, session in enumerate(sessions, 1):
            path = self.docs / f"session-{int(session['session_index']):06d}.md"
            path.write_text(self.prepare_memorize_payload(session), encoding="utf-8", newline="\n")
            count = self._runner.run(self._engine.index_file(path))
            # Keep audit labels outside indexed content and retrieval sources.
            audit = {key: session.get(key) for key in ("bucket", "node_id", "is_target_memory")}
            path.with_suffix(".json").write_text(json.dumps(audit), encoding="utf-8")
            artifacts.append({"source": path.name, "indexed_chunks": count})
            if progress_cb:
                progress_cb({"completed_sessions": i, "total_sessions": len(sessions), "detail": path.name})
        return MemorizeReport(len(sessions), len(sessions), (time.monotonic() - start) * 1000, artifacts)

    def list_stored_memories(self) -> list[dict[str, Any]]:
        return [
            {"track": "markdown", "name": p.name, "content": p.read_text(encoding="utf-8"),
             **json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))}
            for p in sorted(self.docs.glob("*.md"))
        ]

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        start = time.monotonic()
        with self._lock:
            self._ensure_ready()
            hits = self._runner.run(self._engine.search(question, top_k=self.top_k))
        chunks = [RetrievedChunk(text=h["content"], source=Path(h["source"]).name,
                                 score=h.get("score"), track="memsearch") for h in hits]
        return RetrieveResult(chunks=chunks, latency_ms=(time.monotonic() - start) * 1000)
