"""MIRIX adapter mapping canonical benchmark streams to local native MIRIX (SQLite + Ollama bge-m3, no Docker)."""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import MemorizeReport, MemoryAdapter, RetrieveResult, RetrievedChunk, flatten_messages_for_text
from .env import load_repo_dotenv, resolve_deepseek_api_key
from .memu import DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_EMBED_MODEL, ensure_ollama_model

_WORKER_SCRIPT = Path(__file__).resolve().with_name("_mirix_worker.py")
_DEFAULT_PERSONA_BOILERPLATE = "I am a helpful assistant."
_RETRIEVAL_ORDER = ("core", "episodic", "semantic", "procedural", "resource", "knowledge_vault")


def _strip_v1_suffix(url: str) -> str:
    clean = str(url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    if clean.endswith("/v1"):
        clean = clean[:-3]
    return clean or DEFAULT_OLLAMA_BASE_URL


def _sanitize_session_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", raw).strip("-")
    return (cleaned or "session")[:64]


def resolve_mirix_python(mirix_repo: str | Path | None = None) -> list[str]:
    """Resolve isolated Python interpreter inside `C:\\lab\\MIRIX\\.venv` (or active interpreter fallback)."""
    candidates: list[Path] = []
    if mirix_repo is not None:
        candidates.append(Path(mirix_repo))
    default_lab = Path(r"C:\lab\MIRIX")
    if mirix_repo is None or Path(mirix_repo) != default_lab:
        candidates.append(default_lab)

    for repo in candidates:
        for rel in ((".venv", "Scripts", "python.exe"), (".venv", "bin", "python")):
            cand = repo.joinpath(*rel)
            if cand.is_file():
                return [str(cand)]
    return [sys.executable]


def session_to_mirix_item(session: dict[str, Any]) -> dict[str, Any]:
    """Convert one canonical replay session into MIRIX `add()` inputs without bench label leakage."""
    turns = flatten_messages_for_text(session.get("messages", []))
    if not turns:
        raise ValueError(f"Session {session.get('node_id')!r} produced no valid MIRIX turns")
    raw_sid = f"{int(session.get('session_index', 0)):03d}_{session.get('node_id', 'session')}"
    item: dict[str, Any] = {
        "session_id": _sanitize_session_id(raw_sid),
        "messages": [
            {
                "role": t["role"],
                "content": [{"type": "text", "text": t["content"]}],
            }
            for t in turns
        ],
    }
    ts = session.get("simulated_timestamp")
    if ts:
        item["occurred_at"] = str(ts)
    return item


@dataclass
class MirixConfig:
    """Native local configuration for MIRIX (SQLite store, Ollama `bge-m3`, DeepSeek LLM, zero Docker)."""

    mirix_repo: Path = Path(r"C:\lab\MIRIX")
    storage_dir: Path = Path("bench/generated/runs/mirix_storytalk_db")
    user_id: str = "storytalk"
    client_id: str = "mirix-bench-client"
    org_id: str = "mirix-bench-org"
    llm_endpoint_type: str = "openai"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-flash"
    llm_api_key: str | None = None
    llm_context_window: int = 128000
    embed_endpoint_type: str = "ollama"
    embed_base_url: str = DEFAULT_OLLAMA_BASE_URL
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL
    embed_api_key: str | None = None
    embed_dims: int = 1024
    retrieve_limit: int = 10
    chaining: bool = True
    zh_bm25_patch: bool = False
    fresh_db: bool = True
    list_limit: int = 5000
    startup_timeout_s: float = 120.0
    request_timeout_s: float = 600.0
    logs_dir: Path | None = None
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mirix_repo = Path(self.mirix_repo)
        self.storage_dir = Path(self.storage_dir)
        if self.logs_dir is not None:
            self.logs_dir = Path(self.logs_dir)
        if self.embed_endpoint_type.lower() == "ollama":
            self.embed_base_url = _strip_v1_suffix(self.embed_base_url)
        if self.retrieve_limit < 1:
            raise ValueError(f"MIRIX retrieve_limit must be >= 1, got {self.retrieve_limit}")
        if self.embed_dims < 1:
            raise ValueError(f"MIRIX embed_dims must be >= 1, got {self.embed_dims}")

    @classmethod
    def from_env(
        cls,
        *,
        user_id: str = "storytalk",
        storage_dir: Path | None = None,
        logs_dir: Path | None = None,
        fresh_db: bool = True,
    ) -> MirixConfig:
        """Build local Docker-free MirixConfig aligned with `.env`, Ollama `bge-m3`, and DeepSeek LLM."""
        load_repo_dotenv()
        embed_type = (os.environ.get("MIRIX_EMBED_PROVIDER") or "ollama").strip()
        raw_ollama = (os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).strip()
        embed_base = (os.environ.get("MIRIX_EMBED_BASE_URL") or raw_ollama).strip()
        embed_model = (
            os.environ.get("MIRIX_EMBED_MODEL")
            or os.environ.get("OLLAMA_EMBED_MODEL")
            or DEFAULT_OLLAMA_EMBED_MODEL
        ).strip()
        embed_dims = int((os.environ.get("MIRIX_EMBED_DIMS") or "1024").strip())
        llm_base = (
            os.environ.get("MIRIX_LLM_BASE_URL")
            or os.environ.get("BENCH_LLM_BASE_URL")
            or "https://api.deepseek.com/v1"
        ).strip()
        llm_model = (
            os.environ.get("MIRIX_LLM_MODEL")
            or os.environ.get("BENCH_LLM_MODEL")
            or "deepseek-flash"
        ).strip()
        resolved_key = (os.environ.get("MIRIX_LLM_API_KEY") or "").strip() or resolve_deepseek_api_key() or None
        repo = Path(os.environ.get("MIRIX_REPO") or r"C:\lab\MIRIX")
        target_storage = storage_dir or Path(
            os.environ.get("MIRIX_STORAGE_DIR") or f"bench/generated/runs/mirix_{user_id}_db"
        )
        chaining_raw = (os.environ.get("MIRIX_CHAINING") or "true").strip().lower()
        zh_patch_raw = (os.environ.get("MIRIX_ZH_BM25_PATCH") or "false").strip().lower()
        return cls(
            mirix_repo=repo,
            storage_dir=target_storage,
            user_id=(os.environ.get("MIRIX_USER_ID") or user_id).strip(),
            llm_endpoint_type=(os.environ.get("MIRIX_LLM_PROVIDER") or "openai").strip(),
            llm_base_url=llm_base,
            llm_model=llm_model,
            llm_api_key=resolved_key,
            embed_endpoint_type=embed_type,
            embed_base_url=embed_base,
            embed_model=embed_model,
            embed_api_key=(os.environ.get("MIRIX_EMBED_API_KEY") or "").strip() or None,
            embed_dims=embed_dims,
            retrieve_limit=int((os.environ.get("MIRIX_RETRIEVE_LIMIT") or "10").strip()),
            chaining=chaining_raw in ("1", "true", "yes"),
            zh_bm25_patch=zh_patch_raw in ("1", "true", "yes"),
            fresh_db=fresh_db,
            logs_dir=logs_dir,
        )


def _format_retrieved_chunks(raw: dict[str, Any] | None) -> list[RetrievedChunk]:
    """Convert MIRIX `/memory/retrieve/conversation` payload into benchmark `RetrievedChunk` entries."""
    memories = (raw or {}).get("memories")
    if not isinstance(memories, dict):
        return []

    chunks: list[RetrievedChunk] = []

    for mem_type in _RETRIEVAL_ORDER:
        section = memories.get(mem_type)
        if not isinstance(section, dict):
            continue

        if mem_type == "core":
            scopes = section.get("scopes")
            if not isinstance(scopes, dict):
                continue
            for scope_name, entry in scopes.items():
                if not isinstance(entry, dict):
                    continue
                for item in entry.get("items") or []:
                    if not isinstance(item, dict):
                        continue
                    label = str(item.get("label") or "").strip()
                    value = str(item.get("value") or "").strip()
                    if not value:
                        continue
                    if label == "persona" and value == _DEFAULT_PERSONA_BOILERPLATE:
                        continue
                    chunks.append(
                        RetrievedChunk(
                            text=f"[core/{label}] {value}",
                            source=f"core/{scope_name}/{label}",
                            score=None,
                            track="core",
                            metadata={"id": item.get("id"), "label": label, "scope": scope_name},
                        )
                    )

        elif mem_type == "episodic":
            relevant = [it for it in (section.get("relevant") or []) if isinstance(it, dict)]
            seen_ids = {it.get("id") for it in relevant if it.get("id") is not None}
            recent = [
                it
                for it in (section.get("recent") or [])
                if isinstance(it, dict) and (it.get("id") is None or it.get("id") not in seen_ids)
            ]
            for bucket_name, group in (("relevant", relevant), ("recent", recent)):
                for idx, item in enumerate(group, start=1):
                    ts = str(item.get("timestamp") or item.get("occurred_at") or "").strip()
                    summary = str(item.get("summary") or "").strip()
                    details = str(item.get("details") or "").strip()
                    head = f"[{ts}] {summary}".strip() if ts else summary
                    body = "\n".join(p for p in (head, details) if p).strip()
                    if not body:
                        continue
                    eid = str(item.get("id") or f"{bucket_name}-{idx}")
                    chunks.append(
                        RetrievedChunk(
                            text=body,
                            source=f"episodic/{bucket_name}/{eid}",
                            score=None,
                            track="episodic",
                            metadata={"id": item.get("id"), "bucket": bucket_name, "timestamp": ts},
                        )
                    )

        elif mem_type == "semantic":
            for idx, item in enumerate(section.get("items") or [], start=1):
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                summary = str(item.get("summary") or "").strip()
                details = str(item.get("details") or "").strip()
                body = "\n".join(p for p in (name, summary, details) if p).strip()
                if not body:
                    continue
                chunks.append(
                    RetrievedChunk(
                        text=body,
                        source=f"semantic/{name or item.get('id') or idx}",
                        score=None,
                        track="semantic",
                        metadata={"id": item.get("id"), "name": name},
                    )
                )

        elif mem_type == "procedural":
            for idx, item in enumerate(section.get("items") or [], start=1):
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                desc = str(item.get("description") or "").strip()
                triggers = item.get("triggers") or []
                instr = str(item.get("instructions") or "").strip()
                parts = [p for p in (name, desc) if p]
                if triggers:
                    parts.append("When to use: " + "; ".join(str(t) for t in triggers if str(t).strip()))
                if instr:
                    parts.append(f"Instructions:\n{instr}")
                body = "\n".join(parts).strip()
                if not body:
                    continue
                rscores = item.get("retrieval_scores") or {}
                rrf = rscores.get("rrf") if isinstance(rscores, dict) else None
                chunks.append(
                    RetrievedChunk(
                        text=body,
                        source=f"procedural/{name or item.get('id') or idx}",
                        score=float(rrf) if isinstance(rrf, (int, float)) else None,
                        track="procedural",
                        metadata={"id": item.get("id"), "name": name, "retrieval_scores": rscores},
                    )
                )

        elif mem_type == "resource":
            for idx, item in enumerate(section.get("items") or [], start=1):
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "").strip()
                rtype = str(item.get("resource_type") or "").strip()
                summary = str(item.get("summary") or "").strip()
                head = f"{title} ({rtype})" if rtype else title
                body = "\n".join(p for p in (head, summary) if p).strip()
                if not body:
                    continue
                chunks.append(
                    RetrievedChunk(
                        text=body,
                        source=f"resource/{title or item.get('id') or idx}",
                        score=None,
                        track="resource",
                        metadata={"id": item.get("id"), "title": title, "resource_type": rtype},
                    )
                )

        elif mem_type == "knowledge_vault":
            for idx, item in enumerate(section.get("items") or [], start=1):
                if not isinstance(item, dict):
                    continue
                caption = str(item.get("caption") or "").strip()
                if not caption:
                    continue
                chunks.append(
                    RetrievedChunk(
                        text=caption,
                        source=f"knowledge_vault/{item.get('id') or idx}",
                        score=None,
                        track="knowledge_vault",
                        metadata={"id": item.get("id")},
                    )
                )

    return chunks


class MirixAdapter(MemoryAdapter):
    """Adapter driving native MIRIX (local SQLite + MetaMemoryAgent + Ollama bge-m3, zero Docker)."""

    name = "mirix"

    def __init__(self, config: MirixConfig) -> None:
        self.config = config
        self.cmd_prefix = resolve_mirix_python(config.mirix_repo)
        self._proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._lock = threading.Lock()
        self._meta_agent_id: str | None = None
        atexit.register(self.close)

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["MIRIX_DIR"] = str(self.config.storage_dir.resolve())
        env["MIRIX_IMAGES_DIR"] = str((self.config.storage_dir / "images").resolve())
        for pg_var in ("MIRIX_PG_URI", "MIRIX_PG_HOST", "MIRIX_PG_PORT", "MIRIX_PG_USER", "MIRIX_PG_PASSWORD", "MIRIX_PG_DB"):
            env.pop(pg_var, None)
        env["MIRIX_USE_PGLITE"] = "false"
        env["MIRIX_REDIS_ENABLED"] = "false"
        env["MIRIX_ENABLE_GRAPH_MEMORY"] = "false"
        env["MIRIX_DISABLE_TRACING"] = "true"
        env["MIRIX_LANGFUSE_ENABLED"] = "false"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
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
            raise RuntimeError(
                "Missing DeepSeek API key for MIRIX LLM; set BENCH_LLM_API_KEY / MIRIX_LLM_API_KEY or configure ~/.pi/agent/models.json"
            )
        return {
            "cmd": "init",
            "config": {
                "storage_dir": str(self.config.storage_dir.resolve()),
                "user_id": self.config.user_id,
                "client_id": self.config.client_id,
                "org_id": self.config.org_id,
                "llm_endpoint_type": self.config.llm_endpoint_type,
                "llm_base_url": self.config.llm_base_url,
                "llm_model": self.config.llm_model,
                "llm_api_key": api_key,
                "llm_context_window": self.config.llm_context_window,
                "embed_endpoint_type": self.config.embed_endpoint_type,
                "embed_base_url": self.config.embed_base_url,
                "embed_model": self.config.embed_model,
                "embed_api_key": self.config.embed_api_key,
                "embed_dims": self.config.embed_dims,
                "request_timeout_s": self.config.request_timeout_s,
                "zh_bm25_patch": bool(self.config.zh_bm25_patch),
            },
        }

    def _read_worker_reply(self, timeout_s: float) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("MIRIX worker process is not running")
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
            raise TimeoutError(f"MIRIX worker timed out after {timeout_s:.1f}s")
        if err_box:
            raise RuntimeError(f"MIRIX worker pipe read error: {err_box[0]}") from err_box[0]
        raw = result_box[0] if result_box else ""
        if not raw.strip():
            rc = self._proc.poll()
            raise RuntimeError(f"MIRIX worker exited unexpectedly (returncode={rc})")
        parsed = json.loads(raw)
        if not parsed.get("ok"):
            raise RuntimeError(f"MIRIX worker error: {parsed.get('error', 'unknown error')}")
        return parsed

    def _ensure_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self.config.embed_endpoint_type.lower() == "ollama" and "11434" in self.config.embed_base_url:
            ensure_ollama_model(self.config.embed_model, self.config.embed_base_url)

        self.config.storage_dir.mkdir(parents=True, exist_ok=True)
        env = self._build_env()
        cmd = [*self.cmd_prefix, "-u", str(_WORKER_SCRIPT)]

        stderr_target: Any = subprocess.DEVNULL
        if self.config.logs_dir is not None:
            self.config.logs_dir.mkdir(parents=True, exist_ok=True)
            self._log_fh = (self.config.logs_dir / "mirix_worker.log").open("a", encoding="utf-8")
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
        reply = self._read_worker_reply(timeout_s=self.config.startup_timeout_s)
        self._meta_agent_id = reply.get("meta_agent_id")

    def _rpc(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> Any:
        with self._lock:
            self._ensure_worker()
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            reply = self._read_worker_reply(timeout_s or self.config.request_timeout_s)
            return reply.get("result")

    def reset_db(self) -> None:
        """Close worker handles and delete isolated MIRIX SQLite storage directory before fresh runs."""
        self.close()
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
                        self._proc.wait(timeout=15)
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
        return session_to_mirix_item(session)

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
                    "session_id": item["session_id"],
                    "occurred_at": item.get("occurred_at"),
                    "chaining": self.config.chaining,
                }
            )
            s_ms = (time.monotonic() - s_t0) * 1000.0
            status = (res or {}).get("status", "processed") if isinstance(res, dict) else "ok"
            if progress_cb is not None:
                progress_cb({
                    "completed_sessions": idx,
                    "total_sessions": total,
                    "detail": f"{item['session_id'][:22]} ({status})",
                })
            else:
                print(
                    f"[mirix] session {idx}/{total} ({item['session_id']}) -> {status} ({s_ms:.0f}ms)",
                    flush=True,
                )
            artifacts.append({
                "session": idx,
                "session_id": item["session_id"],
                "status": status,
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
                "cmd": "list_components",
                "user_id": self.config.user_id,
                "memory_type": "all",
                "limit": self.config.list_limit,
            }
        )
        memories = (res or {}).get("memories") if isinstance(res, dict) else {}
        if not isinstance(memories, dict):
            return []

        out: list[dict[str, Any]] = []
        core_sec = memories.get("core")
        if isinstance(core_sec, dict) and isinstance(core_sec.get("scopes"), dict):
            for scope_name, entry in core_sec["scopes"].items():
                if not isinstance(entry, dict):
                    continue
                for item in entry.get("items") or []:
                    if not isinstance(item, dict):
                        continue
                    label = str(item.get("label") or "").strip()
                    val = str(item.get("value") or "").strip()
                    if not val or (label == "persona" and val == _DEFAULT_PERSONA_BOILERPLATE):
                        continue
                    out.append({
                        "track": "core",
                        "name": f"core/{scope_name}/{label}",
                        "description": f"Core block `{label}` ({scope_name})",
                        "content": val,
                    })

        ep_sec = memories.get("episodic")
        if isinstance(ep_sec, dict):
            for item in ep_sec.get("items") or []:
                if not isinstance(item, dict):
                    continue
                summary = str(item.get("summary") or "").strip()
                details = str(item.get("details") or "").strip()
                ts = str(item.get("occurred_at") or "").strip()
                content = "\n".join(p for p in (f"[{ts}] {summary}".strip() if ts else summary, details) if p).strip()
                if not content:
                    continue
                out.append({
                    "track": "episodic",
                    "name": f"episodic/{item.get('id') or 'event'}",
                    "description": summary or "Episodic event",
                    "content": content,
                })

        sem_sec = memories.get("semantic")
        if isinstance(sem_sec, dict):
            for item in sem_sec.get("items") or []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                summary = str(item.get("summary") or "").strip()
                details = str(item.get("details") or "").strip()
                content = "\n".join(p for p in (name, summary, details) if p).strip()
                if not content:
                    continue
                out.append({
                    "track": "semantic",
                    "name": f"semantic/{name or item.get('id') or 'item'}",
                    "description": summary or name or "Semantic item",
                    "content": content,
                })

        proc_sec = memories.get("procedural")
        if isinstance(proc_sec, dict):
            for item in proc_sec.get("items") or []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or item.get("id") or "skill").strip()
                desc = str(item.get("description") or "").strip()
                instr = str(item.get("instructions") or "").strip()
                content = "\n".join(p for p in (name, desc, instr) if p).strip()
                if not content:
                    continue
                out.append({
                    "track": "procedural",
                    "name": f"procedural/{name}",
                    "description": desc or name,
                    "content": content,
                })

        res_sec = memories.get("resource")
        if isinstance(res_sec, dict):
            for item in res_sec.get("items") or []:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or item.get("id") or "resource").strip()
                summary = str(item.get("summary") or "").strip()
                body = str(item.get("content") or "").strip()
                content = "\n".join(p for p in (title, summary, body) if p).strip()
                if not content:
                    continue
                out.append({
                    "track": "resource",
                    "name": f"resource/{title}",
                    "description": summary or title,
                    "content": content,
                })

        kv_sec = memories.get("knowledge_vault")
        if isinstance(kv_sec, dict):
            for item in kv_sec.get("items") or []:
                if not isinstance(item, dict):
                    continue
                caption = str(item.get("caption") or "").strip()
                secret_val = str(item.get("secret_value") or "").strip()
                content = "\n".join(p for p in (caption, secret_val) if p).strip()
                if not content:
                    continue
                out.append({
                    "track": "knowledge_vault",
                    "name": f"knowledge_vault/{item.get('id') or 'kv'}",
                    "description": caption or "Knowledge vault entry",
                    "content": content,
                })

        return out

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        del topic
        pid = (probe or {}).get("id") or uuid.uuid4().hex[:8]
        sess_id = _sanitize_session_id(f"retrieve-{pid}")
        started = time.monotonic()
        raw = self._rpc(
            {
                "cmd": "retrieve",
                "user_id": self.config.user_id,
                "messages": [{"role": "user", "content": [{"type": "text", "text": question}]}],
                "limit": self.config.retrieve_limit,
                "session_id": sess_id,
            }
        )
        latency_ms = (time.monotonic() - started) * 1000.0
        chunks = _format_retrieved_chunks(raw if isinstance(raw, dict) else None)
        return RetrieveResult(chunks=chunks, latency_ms=latency_ms, raw=raw if isinstance(raw, dict) else None)
