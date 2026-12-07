"""LCM-X adapter mapping canonical benchmark streams to native local LCM-X (SQLite + Ollama bge-m3, no Docker)."""

from __future__ import annotations

import contextlib
import gc
import json
import os
import shutil
import sqlite3
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .base import MemorizeReport, MemoryAdapter, RetrieveResult, RetrievedChunk, flatten_messages_for_text
from .env import load_repo_dotenv
from .memu import DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_EMBED_MODEL, ensure_ollama_model


def _strip_v1_suffix(url: str) -> str:
    clean = str(url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    if clean.endswith("/v1"):
        clean = clean[:-3]
    return clean or DEFAULT_OLLAMA_BASE_URL


def session_to_lcmx_item(session: dict[str, Any]) -> dict[str, Any]:
    """Convert one canonical replay session into LCM-X ingest messages without bench label leakage."""
    turns = flatten_messages_for_text(session.get("messages", []))
    if not turns:
        raise ValueError(f"Session {session.get('node_id')!r} produced no valid LCM-X turns")
    session_id = f"{int(session.get('session_index', 0)):03d}_{session.get('node_id', 'session')}"
    item: dict[str, Any] = {
        "session_id": session_id,
        "messages": [{"role": t["role"], "content": t["content"]} for t in turns],
    }
    ts = session.get("simulated_timestamp")
    if ts:
        item["simulated_timestamp"] = str(ts)
    return item


def _load_lcmx_modules(lcmx_repo: Path) -> SimpleNamespace:
    """Import native `hermes_lcm` modules from local checkout without mutating the repo."""
    repo = Path(lcmx_repo).resolve()
    if not repo.is_dir():
        raise RuntimeError(f"LCM-X repo not found at {repo}")
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from benchmarking.longmemeval import (  # type: ignore[import-not-found]
        _ensure_hermes_lcm_package,
        deterministic_session_summary,
        resolve_harness_provider,
    )

    _ensure_hermes_lcm_package()
    import hermes_lcm.tools as lcm_tools  # type: ignore[import-not-found]
    from hermes_lcm.chunking import iter_message_chunks  # type: ignore[import-not-found]
    from hermes_lcm.config import LCMConfig  # type: ignore[import-not-found]
    from hermes_lcm.dag import SummaryDAG, SummaryNode  # type: ignore[import-not-found]
    from hermes_lcm.store import MessageStore  # type: ignore[import-not-found]
    from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore  # type: ignore[import-not-found]

    return SimpleNamespace(
        LCMConfig=LCMConfig,
        MessageStore=MessageStore,
        SummaryDAG=SummaryDAG,
        SummaryNode=SummaryNode,
        VectorStore=VectorStore,
        EmbeddingIdentity=EmbeddingIdentity,
        iter_message_chunks=iter_message_chunks,
        deterministic_session_summary=deterministic_session_summary,
        resolve_harness_provider=resolve_harness_provider,
        lcm_tools=lcm_tools,
    )


@dataclass
class LcmXConfig:
    """Native local configuration for LCM-X (SQLite MessageStore + SummaryDAG + VectorStore, no Docker)."""

    lcmx_repo: Path = Path(r"C:\lab\lcm-x")
    storage_dir: Path = Path("bench/generated/runs/lcmx_storytalk_db")
    embedding_provider: str = "ollama"
    embedding_model: str = DEFAULT_OLLAMA_EMBED_MODEL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    chunk_policy: str = "conversational"
    recall_limit: int = 20
    recall_detail: str = "answer_ready"
    recall_include: str = "all"
    fresh_db: bool = True
    embedding_query_timeout_s: float = 30.0
    recall_query_timeout_s: float = 30.0
    embedding_backfill_timeout_s: float = 300.0
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.lcmx_repo = Path(self.lcmx_repo)
        self.storage_dir = Path(self.storage_dir)
        self.ollama_base_url = _strip_v1_suffix(self.ollama_base_url)
        if self.recall_limit < 1 or self.recall_limit > 25:
            raise ValueError(f"LCM-X recall_limit must be in [1, 25], got {self.recall_limit}")
        if self.recall_detail not in ("answer_ready", "snippets"):
            raise ValueError(f"LCM-X recall_detail must be 'answer_ready' or 'snippets', got {self.recall_detail!r}")
        if self.recall_include not in ("all", "summaries", "verbatim"):
            raise ValueError(f"LCM-X recall_include invalid: {self.recall_include!r}")

    @classmethod
    def from_env(
        cls,
        *,
        storage_dir: Path | None = None,
        fresh_db: bool = True,
    ) -> LcmXConfig:
        """Build local Docker-free LcmXConfig aligned with `.env` and local Ollama `bge-m3`."""
        load_repo_dotenv()
        ollama_base = _strip_v1_suffix(
            os.environ.get("LCMX_OLLAMA_BASE_URL")
            or os.environ.get("OLLAMA_BASE_URL")
            or DEFAULT_OLLAMA_BASE_URL
        )
        embed_model = (
            os.environ.get("LCMX_EMBED_MODEL")
            or os.environ.get("OLLAMA_EMBED_MODEL")
            or DEFAULT_OLLAMA_EMBED_MODEL
        ).strip()
        repo = Path(os.environ.get("LCMX_REPO") or r"C:\lab\lcm-x")
        target_storage = storage_dir or Path(
            os.environ.get("LCMX_STORAGE_DIR") or "bench/generated/runs/lcmx_storytalk_db"
        )
        return cls(
            lcmx_repo=repo,
            storage_dir=target_storage,
            embedding_provider=(os.environ.get("LCMX_EMBED_PROVIDER") or "ollama").strip(),
            embedding_model=embed_model,
            ollama_base_url=ollama_base,
            chunk_policy=(os.environ.get("LCMX_CHUNK_POLICY") or "conversational").strip(),
            recall_limit=int((os.environ.get("LCMX_RECALL_LIMIT") or "20").strip()),
            recall_detail=(os.environ.get("LCMX_RECALL_DETAIL") or "answer_ready").strip(),
            recall_include=(os.environ.get("LCMX_RECALL_INCLUDE") or "all").strip(),
            fresh_db=fresh_db,
        )


class LcmXAdapter(MemoryAdapter):
    """Adapter driving native LCM-X lossless SQLite engine + 3-arm `lcm_recall` (zero Docker)."""

    name = "lcm-x"

    def __init__(self, config: LcmXConfig) -> None:
        self.config = config
        self._mods: SimpleNamespace | None = None
        self._embedder: Any = None
        self._embedder_dim: int = 0
        self._dates_cache: dict[str, str] | None = None

    @property
    def db_path(self) -> Path:
        return self.config.storage_dir / "lcm.db"

    @property
    def dates_path(self) -> Path:
        return self.config.storage_dir / "dates.json"

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["LCM_DATABASE_PATH"] = str(self.db_path.resolve())
        env["LCM_EMBEDDINGS_ENABLED"] = "true"
        env["LCM_EMBEDDING_PROVIDER"] = self.config.embedding_provider
        env["LCM_EMBEDDING_MODEL"] = self.config.embedding_model
        env["LCM_OLLAMA_BASE_URL"] = self.config.ollama_base_url
        existing_np = env.get("NO_PROXY", "")
        merged_np = ",".join(
            dict.fromkeys([x.strip() for x in f"127.0.0.1,localhost,{existing_np}".split(",") if x.strip()])
        )
        env["NO_PROXY"] = merged_np
        env["no_proxy"] = merged_np
        env.update(self.config.extra_env)
        return env

    def _ensure_ready(self) -> tuple[SimpleNamespace, Any]:
        if self._mods is None:
            self._mods = _load_lcmx_modules(self.config.lcmx_repo)
        if self._embedder is None:
            if self.config.embedding_provider.lower() == "ollama" and "11434" in self.config.ollama_base_url:
                ensure_ollama_model(self.config.embedding_model, self.config.ollama_base_url)
            # Ensure LCMConfig inside resolve_harness_provider reads aligned Ollama URL & timeouts.
            os.environ["LCM_OLLAMA_BASE_URL"] = self.config.ollama_base_url
            os.environ["LCM_EMBEDDING_QUERY_TIMEOUT_S"] = str(self.config.embedding_query_timeout_s)
            existing_np = os.environ.get("NO_PROXY", "")
            merged_np = ",".join(
                dict.fromkeys([x.strip() for x in f"127.0.0.1,localhost,{existing_np}".split(",") if x.strip()])
            )
            os.environ["NO_PROXY"] = merged_np
            os.environ["no_proxy"] = merged_np
            self._embedder = self._mods.resolve_harness_provider(
                self.config.embedding_provider,
                self.config.embedding_model,
                timeout=self.config.embedding_backfill_timeout_s,
                use_embed_cache=False,
                warmup=True,
            )
            self._embedder_dim = int(getattr(self._embedder, "dim", 0))
        return self._mods, self._embedder

    def _make_lcm_config(self, mods: SimpleNamespace) -> Any:
        return mods.LCMConfig(
            database_path=str(self.db_path),
            embeddings_enabled=True,
            embedding_provider=self.config.embedding_provider,
            embedding_model=self.config.embedding_model,
            ollama_base_url=self.config.ollama_base_url,
            embeddings_enabled_explicit=True,
            recall_delivery_unit="hits",
            embedding_query_timeout_s=self.config.embedding_query_timeout_s,
            recall_query_timeout_s=self.config.recall_query_timeout_s,
            embedding_backfill_timeout_s=self.config.embedding_backfill_timeout_s,
        )

    def _release_sqlite_handles(self) -> None:
        """Close any lingering sqlite3 connections to `self.db_path` so Windows can unlink WAL/DB cleanly."""
        target = str(self.db_path.resolve()) if self.db_path.exists() else ""
        if not target:
            return
        gc.collect()
        target_norm = os.path.normcase(target)
        for obj in gc.get_objects():
            if not isinstance(obj, sqlite3.Connection):
                continue
            try:
                rows = obj.execute("PRAGMA database_list").fetchall()
            except Exception:
                continue
            for row in rows:
                file_path = row[2] if len(row) > 2 else ""
                if file_path and os.path.normcase(str(Path(file_path).resolve())) == target_norm:
                    with contextlib.suppress(Exception):
                        obj.close()
                    break

    def reset_db(self) -> None:
        """Delete isolated LCM-X SQLite DB, WAL/SHM sidecars, and date sidecar before fresh runs."""
        self.close()
        self._dates_cache = None
        self._release_sqlite_handles()
        if self.config.storage_dir.exists():
            shutil.rmtree(self.config.storage_dir)

    def close(self) -> None:
        # Store/DAG/VectorStore are closed per operation; release any cached read-only handles too.
        self._dates_cache = None
        self._release_sqlite_handles()

    def prepare_memorize_payload(self, session: dict[str, Any]) -> dict[str, Any]:
        return session_to_lcmx_item(session)

    def memorize(
        self,
        sessions: list[dict[str, Any]],
        *,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> MemorizeReport:
        if not sessions:
            return MemorizeReport(sessions_ingested=0, batches=0)
        if self.config.fresh_db:
            self.reset_db()

        self.config.storage_dir.mkdir(parents=True, exist_ok=True)
        mods, embedder = self._ensure_ready()
        cfg = self._make_lcm_config(mods)

        started = time.monotonic()
        artifacts: list[dict[str, Any]] = []
        dates: dict[str, str] = {} if self.config.fresh_db else dict(self._load_dates())
        total = len(sessions)

        store = mods.MessageStore(str(self.db_path), ingest_protection_config=cfg)
        dag = mods.SummaryDAG(str(self.db_path))
        vs = mods.VectorStore(str(self.db_path), config=cfg)
        try:
            existing_nodes = 0
            if not self.config.fresh_db:
                with contextlib.closing(sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True)) as rconn:
                    row = rconn.execute("SELECT COUNT(*) FROM summary_nodes").fetchone()
                    existing_nodes = int(row[0]) if row else 0
            model_id = str(getattr(embedder, "model_id", self.config.embedding_model))
            dim = int(getattr(embedder, "dim", self._embedder_dim))
            vs.register_profile(model_id, self.config.embedding_provider, dim)
            ident = vs.capture_identity(model_id, provider=self.config.embedding_provider)
            vs.register_profile(model_id, self.config.embedding_provider, dim, task="chunk")
            chunk_ident = mods.EmbeddingIdentity.canonical(
                self.config.embedding_provider, model_id, "", dim, "float32", "little", "chunk"
            )

            for idx, session in enumerate(sessions, start=1):
                item = self.prepare_memorize_payload(session)
                sid = item["session_id"]
                msgs = item["messages"]
                s_t0 = time.monotonic()

                store_ids = store.append_batch(sid, msgs, source="benchmark", conversation_id=sid)
                rows = [
                    {"store_id": x, "role": m["role"], "content": m["content"]}
                    for x, m in zip(store_ids, msgs)
                ]
                chunks = list(mods.iter_message_chunks(rows, policy=self.config.chunk_policy))
                if chunks:
                    cvecs = embedder.embed_documents([c.text for c in chunks])
                    for c, vec in zip(chunks, cvecs):
                        vs.record_chunk_embedding(
                            c.chunk_id,
                            model_id,
                            vec,
                            store_id=c.store_id,
                            chunk_index=c.chunk_index,
                            char_start=c.char_start,
                            char_end=c.char_end,
                            token_estimate=c.token_estimate,
                            identity=chunk_ident,
                        )

                summary_text = mods.deterministic_session_summary(msgs)
                node_id = dag.add_node(
                    mods.SummaryNode(
                        session_id=sid,
                        depth=0,
                        summary=summary_text,
                        token_count=len(summary_text.split()),
                        source_token_count=sum(len(m["content"].split()) for m in msgs),
                        source_type="messages",
                        created_at=float(existing_nodes + idx),
                    )
                )
                summary_vec = embedder.embed_documents([summary_text])[0]
                vs.record_embedding(str(node_id), "summary", model_id, summary_vec, identity=ident)
                if "simulated_timestamp" in item:
                    dates[sid] = item["simulated_timestamp"]

                s_ms = (time.monotonic() - s_t0) * 1000.0
                if progress_cb is not None:
                    progress_cb({
                        "completed_sessions": idx,
                        "total_sessions": total,
                        "detail": f"{sid[:22]} ({len(chunks)} chunks)",
                    })
                else:
                    print(
                        f"[lcm-x] session {idx}/{total} ({sid}) -> {len(msgs)} msgs, {len(chunks)} chunks ({s_ms:.0f}ms)",
                        flush=True,
                    )
                artifacts.append({
                    "session": idx,
                    "session_id": sid,
                    "messages_count": len(msgs),
                    "chunks_count": len(chunks),
                    "summary_node_id": int(node_id),
                })
        finally:
            vs.close()
            dag.close()
            store.close()

        if dates:
            self.dates_path.write_text(json.dumps(dates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            self._dates_cache = dates

        elapsed_ms = (time.monotonic() - started) * 1000.0
        return MemorizeReport(
            sessions_ingested=total,
            batches=total,
            latency_ms=elapsed_ms,
            artifacts=artifacts,
        )

    def _load_dates(self) -> dict[str, str]:
        if self._dates_cache is None:
            if self.dates_path.is_file():
                self._dates_cache = json.loads(self.dates_path.read_text(encoding="utf-8"))
            else:
                self._dates_cache = {}
        return self._dates_cache

    def list_stored_memories(self) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        out: list[dict[str, Any]] = []
        with contextlib.closing(sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            msg_counts = {
                str(r["session_id"]): int(r["cnt"])
                for r in conn.execute("SELECT session_id, COUNT(*) AS cnt FROM messages GROUP BY session_id")
            }
            rows = conn.execute(
                "SELECT node_id, session_id, depth, summary FROM summary_nodes ORDER BY created_at ASC, node_id ASC"
            ).fetchall()
            for r in rows:
                sid = str(r["session_id"])
                out.append({
                    "track": f"dag-d{int(r['depth'])}",
                    "name": sid,
                    "description": f"LCM-X lossless session ({msg_counts.get(sid, 0)} raw msgs, node #{r['node_id']})",
                    "content": str(r["summary"] or "").strip(),
                })
        return out

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        if not self.db_path.is_file():
            raise RuntimeError(f"LCM-X SQLite DB not found at {self.db_path}; run memorize() first")

        mods, embedder = self._ensure_ready()
        cfg = self._make_lcm_config(mods)
        store = mods.MessageStore(str(self.db_path), ingest_protection_config=cfg)
        dag = mods.SummaryDAG(str(self.db_path))
        vs = mods.VectorStore(str(self.db_path), config=cfg)
        try:
            model_id = str(getattr(embedder, "model_id", self.config.embedding_model))
            engine = SimpleNamespace(
                _config=cfg,
                _store=store,
                _dag=dag,
                _hermes_home=str(self.config.storage_dir),
                current_session_id=f"__lcmx_recall_probe__{topic or 'bench'}",
                _lcm_embedding_provider_cache=(
                    (self.config.embedding_provider.strip().lower(), model_id.strip()),
                    embedder,
                ),
            )
            started = time.monotonic()
            raw_json = mods.lcm_tools.lcm_recall(
                {
                    "query": question,
                    "limit": self.config.recall_limit,
                    "include": self.config.recall_include,
                    "detail": self.config.recall_detail,
                },
                engine=engine,
                delivery_order="score",
                adjacent_reply=False,
                later_statements=0,
                summary_event_time=False,
            )
            latency_ms = (time.monotonic() - started) * 1000.0
            payload = json.loads(raw_json)
        finally:
            vs.close()
            dag.close()
            store.close()

        if "error" in payload:
            raise RuntimeError(f"lcm_recall error: {payload['error']}")

        dates = self._load_dates()
        chunks: list[RetrievedChunk] = []
        for hit in payload.get("hits") or []:
            text = str(hit.get("content") or hit.get("snippet") or "").strip()
            if not text:
                continue
            sid = str(hit.get("session_id") or "")
            arms = "+".join(str(a) for a in (hit.get("arms") or []))
            kind = str(hit.get("kind") or "hit")
            track = f"{kind} ({arms})" if arms else kind
            score = hit.get("score")
            chunks.append(
                RetrievedChunk(
                    text=text,
                    source=sid,
                    score=float(score) if isinstance(score, (int, float)) else None,
                    track=track,
                    metadata={
                        "session_id": sid,
                        "date": dates.get(sid),
                        "kind": kind,
                        "arms": hit.get("arms"),
                        "store_id": hit.get("store_id"),
                        "node_id": hit.get("node_id"),
                        "chunk_span": hit.get("chunk_span"),
                        "degraded": payload.get("degraded", False),
                    },
                )
            )
        return RetrieveResult(chunks=chunks, latency_ms=latency_ms, raw=payload)
