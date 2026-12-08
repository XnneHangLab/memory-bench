"""Mem0 adapter mapping canonical benchmark streams to local native Mem0 (Qdrant on-disk + SQLite, zero Docker)."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import MemorizeReport, MemoryAdapter, RetrieveResult, RetrievedChunk, flatten_messages_for_text
from .env import load_repo_dotenv, resolve_deepseek_api_key
from .memu import DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_EMBED_MODEL, ensure_ollama_model

_WORKER_SCRIPT = Path(__file__).resolve().with_name("_mem0_worker.py")


def resolve_mem0_python(mem0_repo: str | Path | None = None) -> list[str]:
    """Resolve isolated Python interpreter inside `C:\\lab\\mem0\\.venv` (or active interpreter fallback)."""
    candidates: list[Path] = []
    if mem0_repo is not None:
        candidates.append(Path(mem0_repo))
    default_lab = Path(r"C:\lab\mem0")
    if mem0_repo is None or Path(mem0_repo) != default_lab:
        candidates.append(default_lab)

    for repo in candidates:
        for rel in ((".venv", "Scripts", "python.exe"), (".venv", "bin", "python")):
            cand = repo.joinpath(*rel)
            if cand.is_file():
                return [str(cand)]
    return [sys.executable]


def session_to_mem0_item(session: dict[str, Any]) -> dict[str, Any]:
    """Convert one canonical replay session into Mem0 `Memory.add()` inputs without bench label leakage."""
    turns = flatten_messages_for_text(session.get("messages", []))
    if not turns:
        raise ValueError(f"Session {session.get('node_id')!r} produced no valid Mem0 turns")
    doc_id = f"{int(session.get('session_index', 0)):03d}_{session.get('node_id', 'session')}"
    metadata: dict[str, Any] = {
        "session_index": int(session.get("session_index", 0)),
        "document_id": doc_id,
    }
    ts = session.get("simulated_timestamp")
    if ts:
        metadata["simulated_timestamp"] = str(ts)
    return {
        "document_id": doc_id,
        "messages": turns,
        "metadata": metadata,
    }


@dataclass
class Mem0Config:
    """Native local configuration for Mem0 (on-disk Qdrant + SQLite, Ollama `bge-m3`, DeepSeek LLM, no Docker)."""

    mem0_repo: Path = Path(r"C:\lab\mem0")
    storage_dir: Path = Path("bench/generated/runs/mem0_storytalk_db")
    collection_name: str = "mem0_bench"
    user_id: str = "storytalk"
    llm_provider: str = "openai"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-flash"
    llm_api_key: str | None = None
    llm_reasoning_effort: str | None = "none"
    embed_provider: str = "openai"
    embed_base_url: str = f"{DEFAULT_OLLAMA_BASE_URL}/v1"
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL
    embed_api_key: str = "ollama"
    embed_dims: int = 1024
    top_k: int = 20
    threshold: float = 0.1
    rerank: bool = False
    infer: bool = True
    fresh_db: bool = True
    get_all_limit: int = 5000
    request_timeout_s: float = 300.0
    logs_dir: Path | None = None
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mem0_repo = Path(self.mem0_repo)
        self.storage_dir = Path(self.storage_dir)
        if self.logs_dir is not None:
            self.logs_dir = Path(self.logs_dir)
        if self.top_k < 1:
            raise ValueError(f"Mem0 top_k must be >= 1, got {self.top_k}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"Mem0 threshold must be in [0.0, 1.0], got {self.threshold}")
        if self.embed_dims < 1:
            raise ValueError(f"Mem0 embed_dims must be >= 1, got {self.embed_dims}")

    @classmethod
    def from_env(
        cls,
        *,
        user_id: str = "storytalk",
        storage_dir: Path | None = None,
        logs_dir: Path | None = None,
        fresh_db: bool = True,
    ) -> Mem0Config:
        """Build local Docker-free Mem0Config aligned with `.env`, Ollama `bge-m3`, and `deepseek-flash`."""
        load_repo_dotenv()
        ollama_base = (os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
        ollama_v1 = ollama_base if ollama_base.endswith("/v1") else f"{ollama_base}/v1"
        embed_base = (os.environ.get("MEM0_EMBED_BASE_URL") or ollama_v1).strip()
        embed_model = (
            os.environ.get("MEM0_EMBED_MODEL")
            or os.environ.get("OLLAMA_EMBED_MODEL")
            or DEFAULT_OLLAMA_EMBED_MODEL
        ).strip()
        embed_dims = int((os.environ.get("MEM0_EMBED_DIMS") or "1024").strip())
        llm_base = (
            os.environ.get("MEM0_LLM_BASE_URL")
            or os.environ.get("BENCH_LLM_BASE_URL")
            or "https://api.deepseek.com/v1"
        ).strip()
        llm_model = (
            os.environ.get("MEM0_LLM_MODEL")
            or os.environ.get("BENCH_LLM_MODEL")
            or "deepseek-flash"
        ).strip()
        effort_raw = (
            os.environ.get("MEM0_LLM_REASONING_EFFORT")
            or os.environ.get("BENCH_LLM_REASONING_EFFORT")
            or "none"
        ).strip()
        resolved_key = (os.environ.get("MEM0_LLM_API_KEY") or "").strip() or resolve_deepseek_api_key() or None
        repo = Path(os.environ.get("MEM0_REPO") or r"C:\lab\mem0")
        target_storage = storage_dir or Path(
            os.environ.get("MEM0_STORAGE_DIR") or f"bench/generated/runs/mem0_{user_id}_db"
        )
        return cls(
            mem0_repo=repo,
            storage_dir=target_storage,
            collection_name=(os.environ.get("MEM0_COLLECTION_NAME") or "mem0_bench").strip(),
            user_id=(os.environ.get("MEM0_USER_ID") or user_id).strip(),
            llm_provider=(os.environ.get("MEM0_LLM_PROVIDER") or "openai").strip(),
            llm_base_url=llm_base,
            llm_model=llm_model,
            llm_api_key=resolved_key,
            llm_reasoning_effort=effort_raw or None,
            embed_provider=(os.environ.get("MEM0_EMBED_PROVIDER") or "openai").strip(),
            embed_base_url=embed_base,
            embed_model=embed_model,
            embed_api_key=(os.environ.get("MEM0_EMBED_API_KEY") or "ollama").strip(),
            embed_dims=embed_dims,
            top_k=int((os.environ.get("MEM0_TOP_K") or "20").strip()),
            threshold=float((os.environ.get("MEM0_THRESHOLD") or "0.1").strip()),
            fresh_db=fresh_db,
            logs_dir=logs_dir,
        )


class Mem0Adapter(MemoryAdapter):
    """Adapter driving native Mem0 (local on-disk Qdrant + SQLite, zero Docker) over canonical replay data."""

    name = "mem0"

    def __init__(self, config: Mem0Config) -> None:
        self.config = config
        self.cmd_prefix = resolve_mem0_python(config.mem0_repo)
        self._proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._lock = threading.Lock()
        self._last_get_all: dict[str, Any] | None = None
        atexit.register(self.close)

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["MEM0_DIR"] = str(self.config.storage_dir.resolve())
        env["MEM0_TELEMETRY"] = "false"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env.pop("OPENROUTER_API_KEY", None)
        env.pop("OPENROUTER_API_BASE", None)
        existing_np = env.get("NO_PROXY", "")
        merged_np = ",".join(
            dict.fromkeys([x.strip() for x in f"127.0.0.1,localhost,{existing_np}".split(",") if x.strip()])
        )
        env["NO_PROXY"] = merged_np
        env["no_proxy"] = merged_np
        env.update(self.config.extra_env)
        return env

    def _worker_init_payload(self) -> dict[str, Any]:
        api_key = self.config.llm_api_key or resolve_deepseek_api_key()
        if not api_key:
            raise RuntimeError("Missing DeepSeek API key for Mem0 LLM; set BENCH_LLM_API_KEY / MEM0_LLM_API_KEY or configure ~/.pi/agent/models.json")
        return {
            "cmd": "init",
            "config": {
                "storage_dir": str(self.config.storage_dir.resolve()),
                "collection_name": self.config.collection_name,
                "llm_provider": self.config.llm_provider,
                "llm_base_url": self.config.llm_base_url,
                "llm_model": self.config.llm_model,
                "llm_api_key": api_key,
                "llm_reasoning_effort": self.config.llm_reasoning_effort,
                "embed_provider": self.config.embed_provider,
                "embed_base_url": self.config.embed_base_url,
                "embed_model": self.config.embed_model,
                "embed_api_key": self.config.embed_api_key,
                "embed_dims": self.config.embed_dims,
            },
        }

    def _read_worker_reply(self, timeout_s: float) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("Mem0 worker process is not running")
        result_box: list[str] = []
        err_box: list[BaseException] = []

        def _reader() -> None:
            try:
                line = self._proc.stdout.readline()  # type: ignore[union-attr]
                result_box.append(line)
            except BaseException as exc:
                err_box.append(exc)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive():
            self.close()
            raise TimeoutError(f"Mem0 worker timed out after {timeout_s:.1f}s")
        if err_box:
            raise RuntimeError(f"Mem0 worker pipe read error: {err_box[0]}") from err_box[0]
        raw = result_box[0] if result_box else ""
        if not raw.strip():
            rc = self._proc.poll()
            raise RuntimeError(f"Mem0 worker exited unexpectedly (returncode={rc})")
        parsed = json.loads(raw)
        if not parsed.get("ok"):
            raise RuntimeError(f"Mem0 worker error: {parsed.get('error', 'unknown error')}")
        return parsed

    def _ensure_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self.config.embed_provider.lower() == "openai" and "11434" in self.config.embed_base_url:
            ensure_ollama_model(self.config.embed_model, self.config.embed_base_url)

        self.config.storage_dir.mkdir(parents=True, exist_ok=True)
        env = self._build_env()
        cmd = [*self.cmd_prefix, "-u", str(_WORKER_SCRIPT)]

        stderr_target: Any = subprocess.DEVNULL
        if self.config.logs_dir is not None:
            self.config.logs_dir.mkdir(parents=True, exist_ok=True)
            self._log_fh = (self.config.logs_dir / "mem0_worker.log").open("a", encoding="utf-8")
            stderr_target = self._log_fh

        self._proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_target,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        init_line = json.dumps(self._worker_init_payload(), ensure_ascii=False) + "\n"
        assert self._proc.stdin is not None
        self._proc.stdin.write(init_line)
        self._proc.stdin.flush()
        self._read_worker_reply(timeout_s=min(60.0, self.config.request_timeout_s))

    def _rpc(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> Any:
        with self._lock:
            self._ensure_worker()
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            reply = self._read_worker_reply(timeout_s or self.config.request_timeout_s)
            return reply.get("result")

    def reset_db(self) -> None:
        """Close worker handles and delete isolated local Qdrant + SQLite directory before fresh runs."""
        self.close()
        self._last_get_all = None
        target = self.config.storage_dir
        if target.exists():
            shutil.rmtree(target)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    try:
                        self._proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                        self._proc.stdin.flush()
                    except Exception:
                        pass
                    try:
                        self._proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        self._proc.terminate()
                        try:
                            self._proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            self._proc.kill()
                            self._proc.wait(timeout=3)
            finally:
                self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def prepare_memorize_payload(self, session: dict[str, Any]) -> dict[str, Any]:
        return session_to_mem0_item(session)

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

        started = time.monotonic()
        artifacts: list[dict[str, Any]] = []
        total = len(sessions)

        for idx, session in enumerate(sessions, start=1):
            item = self.prepare_memorize_payload(session)
            s_t0 = time.monotonic()
            res = self._rpc(
                {
                    "cmd": "memorize_session",
                    "user_id": self.config.user_id,
                    "messages": item["messages"],
                    "metadata": item["metadata"],
                    "infer": self.config.infer,
                }
            )
            s_ms = (time.monotonic() - s_t0) * 1000.0
            results = (res or {}).get("results") or []
            if progress_cb is not None:
                progress_cb({
                    "completed_sessions": idx,
                    "total_sessions": total,
                    "detail": f"{item['document_id'][:22]} (+{len(results)})",
                })
            else:
                print(
                    f"[mem0] session {idx}/{total} ({item['document_id']}) -> +{len(results)} memories ({s_ms:.0f}ms)",
                    flush=True,
                )
            artifacts.append({
                "session": idx,
                "document_id": item["document_id"],
                "results_count": len(results),
            })

        elapsed_ms = (time.monotonic() - started) * 1000.0
        return MemorizeReport(
            sessions_ingested=total,
            batches=total,
            latency_ms=elapsed_ms,
            artifacts=artifacts,
        )

    def list_stored_memories(self) -> list[dict[str, Any]]:
        res = self._rpc(
            {
                "cmd": "get_all",
                "user_id": self.config.user_id,
                "top_k": self.config.get_all_limit,
            }
        )
        self._last_get_all = res if isinstance(res, dict) else {"results": [], "entities": []}
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in (res or {}).get("results") or []:
            meta = item.get("metadata") or {}
            doc_id = str(meta.get("document_id") or "mem0")
            grouped.setdefault(doc_id, []).append(item)

        out: list[dict[str, Any]] = []
        for doc_id in sorted(grouped):
            units = grouped[doc_id]
            lines: list[str] = []
            for u in units:
                txt = str(u.get("memory") or "").strip()
                if not txt:
                    continue
                who = str(u.get("attributed_to") or "").strip()
                lines.append(f"- {txt}" + (f" [attributed_to={who}]" if who else ""))
            if not lines:
                continue
            out.append({
                "track": "memory",
                "name": doc_id,
                "description": f"Mem0 facts from {doc_id} ({len(lines)} memories)",
                "content": "\n".join(lines),
            })
        return out

    def list_entity_graph(self) -> dict[str, Any] | None:
        """Build entity <-> session links & co-occurrence edges from Mem0's `entity_store`."""
        res = self._last_get_all
        if res is None:
            res = self._rpc({
                "cmd": "get_all",
                "user_id": self.config.user_id,
                "top_k": self.config.get_all_limit,
            })
            self._last_get_all = res if isinstance(res, dict) else {"results": [], "entities": []}

        raw_entities = list((res or {}).get("entities") or [])
        if not raw_entities:
            return None

        mem_to_doc: dict[str, str] = {}
        for item in (res or {}).get("results") or []:
            mid = str(item.get("id") or "").strip()
            meta = item.get("metadata") or {}
            doc_id = str(meta.get("document_id") or "mem0")
            if mid:
                mem_to_doc[mid] = doc_id

        doc_entities_map: dict[str, dict[str, dict[str, str]]] = {}
        entities_out: list[dict[str, Any]] = []
        total_links = 0
        mem_to_ents: dict[str, list[str]] = {}
        doc_to_ents: dict[str, list[str]] = {}

        for ent in raw_entities:
            ename = str(ent.get("name") or "").strip()
            etype = str(ent.get("entity_type") or "").strip()
            linked_mids = [str(m) for m in (ent.get("linked_memory_ids") or []) if m]
            if not ename or not linked_mids:
                continue
            total_links += len(linked_mids)
            doc_ids_set: set[str] = set()
            for mid in linked_mids:
                mem_to_ents.setdefault(mid, []).append(ename)
                did = mem_to_doc.get(mid)
                if did:
                    doc_ids_set.add(did)
                    doc_to_ents.setdefault(did, []).append(ename)
                    doc_entities_map.setdefault(did, {})[ename] = {"name": ename, "entity_type": etype}
            entities_out.append({
                "name": ename,
                "entity_type": etype,
                "linked_memory_count": len(linked_mids),
                "doc_ids": sorted(doc_ids_set),
            })

        if not entities_out:
            return None

        entities_out.sort(key=lambda x: (-x["linked_memory_count"], -len(x["doc_ids"]), x["name"]))
        pair_weights: dict[tuple[str, str], int] = {}
        source_map = mem_to_ents if any(len(v) > 1 for v in mem_to_ents.values()) else doc_to_ents
        for ents in source_map.values():
            uniq = sorted(dict.fromkeys(ents))
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    pair_weights[(uniq[i], uniq[j])] = pair_weights.get((uniq[i], uniq[j]), 0) + 1

        co_edges = [
            {"source": a, "target": b, "weight": w}
            for (a, b), w in sorted(pair_weights.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        doc_entities_clean = {
            did: sorted(emap.values(), key=lambda x: x["name"])
            for did, emap in sorted(doc_entities_map.items())
        }
        return {
            "total_entities": len(entities_out),
            "total_memory_links": total_links,
            "entities": entities_out,
            "co_edges": co_edges,
            "doc_entities": doc_entities_clean,
        }

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        started = time.monotonic()
        raw = self._rpc(
            {
                "cmd": "search",
                "user_id": self.config.user_id,
                "query": question,
                "top_k": self.config.top_k,
                "threshold": self.config.threshold,
                "rerank": self.config.rerank,
            }
        )
        latency_ms = (time.monotonic() - started) * 1000.0

        chunks: list[RetrievedChunk] = []
        for item in (raw or {}).get("results") or []:
            text = str(item.get("memory") or "").strip()
            if not text:
                continue
            meta = item.get("metadata") or {}
            source = str(meta.get("document_id") or item.get("id") or "")
            score = item.get("score")
            chunks.append(
                RetrievedChunk(
                    text=text,
                    source=source,
                    score=float(score) if isinstance(score, (int, float)) else None,
                    track="memory",
                    metadata={
                        "created_at": item.get("created_at"),
                        "updated_at": item.get("updated_at"),
                        "attributed_to": item.get("attributed_to"),
                        **({k: v for k, v in meta.items()} if isinstance(meta, dict) else {}),
                    },
                )
            )
        return RetrieveResult(chunks=chunks, latency_ms=latency_ms, raw=raw)
