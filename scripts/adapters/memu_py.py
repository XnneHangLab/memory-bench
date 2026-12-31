"""Native baseline adapter for legacy `memu-py` (`MemoryService`, SQLite + Ollama bge-m3 + LLM)."""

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

_WORKER_SCRIPT = Path(__file__).resolve().with_name("_memu_py_worker.py")
DEFAULT_MEMU_PY_VERSION = "1.5.1"


def resolve_memu_py_command(
    memu_py_repo: str | Path | None = None,
    *,
    package_version: str = DEFAULT_MEMU_PY_VERSION,
) -> list[str]:
    """Resolve Python 3.13+ runner with `memu-py` installed (venv, MEMU_PY_PYTHON, or isolated `uv`)."""
    explicit_py = os.environ.get("MEMU_PY_PYTHON", "").strip()
    if explicit_py and Path(explicit_py).is_file():
        return [explicit_py]

    if memu_py_repo is not None:
        repo = Path(memu_py_repo)
        for rel in ((".venv", "Scripts", "python.exe"), (".venv", "bin", "python")):
            cand = repo.joinpath(*rel)
            if cand.is_file():
                return [str(cand)]

    if uv_bin := shutil.which("uv"):
        return [
            uv_bin,
            "run",
            "--quiet",
            "--isolated",
            "--python",
            "3.13",
            "--with",
            f"memu-py=={package_version}",
            "python",
        ]

    return [sys.executable]


def session_to_memu_py_item(session: dict[str, Any]) -> dict[str, Any]:
    """Convert one canonical replay session into `memu-py` conversation JSON turns without label leakage."""
    turns = flatten_messages_for_text(session.get("messages", []))
    if not turns:
        raise ValueError(f"Session {session.get('node_id')!r} produced no valid memu-py turns")
    ts = session.get("simulated_timestamp")
    messages: list[dict[str, Any]] = []
    for t in turns:
        msg: dict[str, Any] = {"role": t["role"], "content": t["content"]}
        if ts:
            msg["created_at"] = str(ts)
        messages.append(msg)
    doc_id = f"{int(session.get('session_index', 0)):03d}_{session.get('node_id', 'session')}"
    return {
        "document_id": doc_id,
        "messages": messages,
    }


def _format_memu_py_retrieved_chunks(raw: dict[str, Any] | None) -> list[RetrievedChunk]:
    """Convert `memu-py` `MemoryService.retrieve()` payload into benchmark `RetrievedChunk` entries."""
    if not isinstance(raw, dict):
        return []
    if not raw.get("needs_retrieval", True):
        return []

    chunks: list[RetrievedChunk] = []
    for idx, cat in enumerate(raw.get("categories") or [], start=1):
        if not isinstance(cat, dict):
            continue
        name = str(cat.get("name") or cat.get("id") or f"cat-{idx}").strip()
        summary = str(cat.get("summary") or "").strip()
        desc = str(cat.get("description") or "").strip()
        body = summary or desc
        if not body:
            continue
        score = cat.get("score")
        chunks.append(
            RetrievedChunk(
                text=f"[category/{name}] {body}",
                source=f"category/{name}",
                score=float(score) if isinstance(score, (int, float)) else None,
                track="category",
                metadata={"id": cat.get("id"), "name": name},
            )
        )

    for idx, item in enumerate(raw.get("items") or [], start=1):
        if not isinstance(item, dict):
            continue
        mtype = str(item.get("memory_type") or "item").strip()
        summary = str(item.get("summary") or "").strip()
        if not summary:
            continue
        score = item.get("score")
        iid = str(item.get("id") or idx)
        chunks.append(
            RetrievedChunk(
                text=f"[{mtype}] {summary}",
                source=f"item/{mtype}/{iid}",
                score=float(score) if isinstance(score, (int, float)) else None,
                track="item",
                metadata={"id": item.get("id"), "memory_type": mtype, "resource_id": item.get("resource_id")},
            )
        )

    for idx, res in enumerate(raw.get("resources") or [], start=1):
        if not isinstance(res, dict):
            continue
        cap = str(res.get("caption") or "").strip()
        url = str(res.get("url") or res.get("local_path") or f"resource-{idx}").strip()
        body = f"{cap} ({Path(url).name})".strip() if cap else Path(url).name
        if not body:
            continue
        score = res.get("score")
        chunks.append(
            RetrievedChunk(
                text=body,
                source=Path(url).name or f"resource-{idx}",
                score=float(score) if isinstance(score, (int, float)) else None,
                track="resource",
                metadata={"id": res.get("id"), "url": url},
            )
        )

    return chunks


@dataclass
class MemuPyConfig:
    """Native configuration for `memu-py` (`MemoryService` + SQLite + Ollama `bge-m3`, zero Docker)."""

    memu_py_repo: Path | None = None
    package_version: str = DEFAULT_MEMU_PY_VERSION
    storage_dir: Path = Path("bench/generated/runs/memu_py_storytalk_db")
    user_id: str = "storytalk"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-flash"
    llm_api_key: str | None = None
    llm_reasoning_effort: str | None = "none"
    embed_base_url: str = f"{DEFAULT_OLLAMA_BASE_URL}/v1"
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL
    embed_api_key: str = "ollama"
    embed_batch_size: int = 16
    retrieve_method: str = "rag"
    route_intention: bool = True
    sufficiency_check: bool = True
    category_top_k: int = 5
    item_top_k: int = 5
    resource_top_k: int = 5
    item_ranking: str = "similarity"
    fresh_db: bool = True
    startup_timeout_s: float = 120.0
    request_timeout_s: float = 480.0
    logs_dir: Path | None = None
    clear_proxy_env: bool = True
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.memu_py_repo is not None:
            self.memu_py_repo = Path(self.memu_py_repo)
        self.storage_dir = Path(self.storage_dir)
        if self.logs_dir is not None:
            self.logs_dir = Path(self.logs_dir)
        if self.retrieve_method not in ("rag", "llm"):
            raise ValueError(f"memu-py retrieve_method must be 'rag' or 'llm', got {self.retrieve_method!r}")
        for kname, kval in (
            ("category_top_k", self.category_top_k),
            ("item_top_k", self.item_top_k),
            ("resource_top_k", self.resource_top_k),
        ):
            if kval < 1:
                raise ValueError(f"memu-py {kname} must be >= 1, got {kval}")

    @classmethod
    def from_env(
        cls,
        *,
        user_id: str = "storytalk",
        storage_dir: Path | None = None,
        logs_dir: Path | None = None,
        fresh_db: bool = True,
    ) -> MemuPyConfig:
        """Build local non-Docker MemuPyConfig aligned with `.env`, Ollama `bge-m3`, and DeepSeek LLM."""
        load_repo_dotenv()
        ollama_base = (os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
        ollama_v1 = ollama_base if ollama_base.endswith("/v1") else f"{ollama_base}/v1"
        embed_base = (os.environ.get("MEMU_PY_EMBED_BASE_URL") or ollama_v1).strip()
        embed_model = (
            os.environ.get("MEMU_PY_EMBED_MODEL")
            or os.environ.get("OLLAMA_EMBED_MODEL")
            or DEFAULT_OLLAMA_EMBED_MODEL
        ).strip()
        llm_base = (
            os.environ.get("MEMU_PY_LLM_BASE_URL")
            or os.environ.get("BENCH_LLM_BASE_URL")
            or "https://api.deepseek.com/v1"
        ).strip()
        llm_model = (
            os.environ.get("MEMU_PY_LLM_MODEL")
            or os.environ.get("BENCH_LLM_MODEL")
            or "deepseek-flash"
        ).strip()
        effort_raw = (
            os.environ.get("MEMU_PY_LLM_REASONING_EFFORT")
            or os.environ.get("BENCH_LLM_REASONING_EFFORT")
            or "none"
        ).strip()
        resolved_key = (os.environ.get("MEMU_PY_LLM_API_KEY") or "").strip() or resolve_deepseek_api_key() or None
        raw_repo = (os.environ.get("MEMU_PY_REPO") or "").strip()
        target_storage = storage_dir or Path(
            os.environ.get("MEMU_PY_STORAGE_DIR") or f"bench/generated/runs/memu_py_{user_id}_db"
        )
        route_raw = (os.environ.get("MEMU_PY_ROUTE_INTENTION") or "true").strip().lower()
        suff_raw = (os.environ.get("MEMU_PY_SUFFICIENCY_CHECK") or "true").strip().lower()
        return cls(
            memu_py_repo=Path(raw_repo) if raw_repo else None,
            package_version=(os.environ.get("MEMU_PY_VERSION") or DEFAULT_MEMU_PY_VERSION).strip(),
            storage_dir=target_storage,
            user_id=(os.environ.get("MEMU_PY_USER_ID") or user_id).strip(),
            llm_base_url=llm_base,
            llm_model=llm_model,
            llm_api_key=resolved_key,
            llm_reasoning_effort=effort_raw or None,
            embed_base_url=embed_base,
            embed_model=embed_model,
            embed_api_key=(os.environ.get("MEMU_PY_EMBED_API_KEY") or "ollama").strip(),
            retrieve_method=(os.environ.get("MEMU_PY_RETRIEVE_METHOD") or "rag").strip().lower(),
            route_intention=route_raw in ("1", "true", "yes"),
            sufficiency_check=suff_raw in ("1", "true", "yes"),
            category_top_k=int((os.environ.get("MEMU_PY_CATEGORY_TOP_K") or "5").strip()),
            item_top_k=int((os.environ.get("MEMU_PY_ITEM_TOP_K") or "5").strip()),
            resource_top_k=int((os.environ.get("MEMU_PY_RESOURCE_TOP_K") or "5").strip()),
            fresh_db=fresh_db,
            logs_dir=logs_dir,
        )


class MemuPyAdapter(MemoryAdapter):
    """Adapter driving legacy `memu-py` (`MemoryService`, SQLite + Ollama `bge-m3`, zero Docker)."""

    name = "memu-py"

    def __init__(self, config: MemuPyConfig) -> None:
        self.config = config
        self.cmd_prefix = resolve_memu_py_command(
            config.memu_py_repo,
            package_version=config.package_version,
        )
        self._proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._lock = threading.Lock()
        self._base_usage_snapshot: dict[str, Any] = {}
        self.usage_stats: dict[str, Any] = {}
        atexit.register(self.close)

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        if self.config.clear_proxy_env:
            for pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                env.pop(pk, None)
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
                "Missing DeepSeek API key for memu-py LLM; set BENCH_LLM_API_KEY / MEMU_PY_LLM_API_KEY or configure ~/.pi/agent/models.json"
            )
        return {
            "cmd": "init",
            "config": {
                "storage_dir": str(self.config.storage_dir.resolve()),
                "user_id": self.config.user_id,
                "llm_base_url": self.config.llm_base_url,
                "llm_model": self.config.llm_model,
                "llm_api_key": api_key,
                "llm_reasoning_effort": self.config.llm_reasoning_effort,
                "embed_base_url": self.config.embed_base_url,
                "embed_model": self.config.embed_model,
                "embed_api_key": self.config.embed_api_key,
                "embed_batch_size": self.config.embed_batch_size,
                "retrieve_method": self.config.retrieve_method,
                "route_intention": self.config.route_intention,
                "sufficiency_check": self.config.sufficiency_check,
                "category_top_k": self.config.category_top_k,
                "item_top_k": self.config.item_top_k,
                "resource_top_k": self.config.resource_top_k,
                "item_ranking": self.config.item_ranking,
                "clear_proxy_env": self.config.clear_proxy_env,
            },
        }

    def _read_worker_reply(self, timeout_s: float) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("memu-py worker process is not running")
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
            raise TimeoutError(f"memu-py worker timed out after {timeout_s:.1f}s")
        if err_box:
            raise RuntimeError(f"memu-py worker pipe read error: {err_box[0]}") from err_box[0]
        raw = result_box[0] if result_box else ""
        if not raw.strip():
            rc = self._proc.poll()
            raise RuntimeError(f"memu-py worker exited unexpectedly (returncode={rc})")
        parsed = json.loads(raw)
        if not parsed.get("ok"):
            raise RuntimeError(f"memu-py worker error: {parsed.get('error', 'unknown error')}")
        return parsed

    def _ensure_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if "11434" in self.config.embed_base_url:
            ensure_ollama_model(self.config.embed_model, self.config.embed_base_url)

        self._base_usage_snapshot = self._load_persisted_usage()
        self.config.storage_dir.mkdir(parents=True, exist_ok=True)
        env = self._build_env()
        cmd = [*self.cmd_prefix, "-u", str(_WORKER_SCRIPT)]

        stderr_target: Any = subprocess.DEVNULL
        if self.config.logs_dir is not None:
            self.config.logs_dir.mkdir(parents=True, exist_ok=True)
            self._log_fh = (self.config.logs_dir / "memu_py_worker.log").open("a", encoding="utf-8")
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
        self._read_worker_reply(timeout_s=self.config.startup_timeout_s)

    def _rpc(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> Any:
        with self._lock:
            self._ensure_worker()
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            reply = self._read_worker_reply(timeout_s or self.config.request_timeout_s)
            return reply.get("result")

    def _usage_file(self) -> Path:
        return self.config.storage_dir / "memu_py_usage.json"

    def _load_persisted_usage(self) -> dict[str, Any]:
        p = self._usage_file()
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _merge_usage_phase(base: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
        out = {
            "chat_calls": int(base.get("chat_calls", 0)) + int(delta.get("chat_calls", 0)),
            "embed_calls": int(base.get("embed_calls", 0)) + int(delta.get("embed_calls", 0)),
            "chat_input_tokens": int(base.get("chat_input_tokens", 0)) + int(delta.get("chat_input_tokens", 0)),
            "chat_output_tokens": int(base.get("chat_output_tokens", 0)) + int(delta.get("chat_output_tokens", 0)),
            "chat_total_tokens": int(base.get("chat_total_tokens", 0)) + int(delta.get("chat_total_tokens", 0)),
            "embed_input_tokens": int(base.get("embed_input_tokens", 0)) + int(delta.get("embed_input_tokens", 0)),
            "input_tokens": int(base.get("input_tokens", 0)) + int(delta.get("input_tokens", 0)),
            "output_tokens": int(base.get("output_tokens", 0)) + int(delta.get("output_tokens", 0)),
            "cached_tokens": int(base.get("cached_tokens", 0)) + int(delta.get("cached_tokens", 0)),
            "reasoning_tokens": int(base.get("reasoning_tokens", 0)) + int(delta.get("reasoning_tokens", 0)),
            "total_tokens": int(base.get("total_tokens", 0)) + int(delta.get("total_tokens", 0)),
            "llm_latency_ms": round(float(base.get("llm_latency_ms", 0.0)) + float(delta.get("llm_latency_ms", 0.0)), 1),
            "by_step": dict(base.get("by_step") or {}),
        }
        for k, sv in (delta.get("by_step") or {}).items():
            prev = dict(out["by_step"].get(k) or {})
            out["by_step"][k] = {
                "calls": int(prev.get("calls", 0)) + int(sv.get("calls", 0)),
                "input_tokens": int(prev.get("input_tokens", 0)) + int(sv.get("input_tokens", 0)),
                "output_tokens": int(prev.get("output_tokens", 0)) + int(sv.get("output_tokens", 0)),
                "total_tokens": int(prev.get("total_tokens", 0)) + int(sv.get("total_tokens", 0)),
                "latency_ms": round(float(prev.get("latency_ms", 0.0)) + float(sv.get("latency_ms", 0.0)), 1),
            }
        return out

    def _persist_usage_stats(self, current_worker_stats: dict[str, Any]) -> dict[str, Any]:
        persisted = self._load_persisted_usage()
        base = dict(self._base_usage_snapshot)
        merged: dict[str, Any] = dict(persisted)
        for phase, delta in current_worker_stats.items():
            if isinstance(delta, dict):
                merged[phase] = self._merge_usage_phase(base.get(phase, {}), delta)
        if merged:
            self.config.storage_dir.mkdir(parents=True, exist_ok=True)
            self._usage_file().write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.usage_stats = merged
        return dict(merged)

    def get_usage_stats(self) -> dict[str, Any]:
        """Return internal LLM/embedding call & token stats captured inside the worker."""
        if self._proc is not None and self._proc.poll() is None:
            res = self._rpc({"cmd": "get_stats"})
            if isinstance(res, dict):
                return self._persist_usage_stats(res)
        return dict(self.usage_stats or self._load_persisted_usage())

    def reset_db(self) -> None:
        """Close worker handles and delete isolated memu-py SQLite storage directory before fresh runs."""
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
                        reply = self._read_worker_reply(timeout_s=5.0)
                        stats = (reply.get("result") or {}).get("stats")
                        if isinstance(stats, dict):
                            self._persist_usage_stats(stats)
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
        return session_to_memu_py_item(session)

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

        sessions_dir = self.config.storage_dir / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        artifacts: list[dict[str, Any]] = []
        total = len(sessions)

        for idx, session in enumerate(sessions, start=1):
            item = self.prepare_memorize_payload(session)
            session_file = sessions_dir / f"{item['document_id']}.json"
            session_file.write_text(json.dumps(item["messages"], ensure_ascii=False, indent=2), encoding="utf-8")

            s_t0 = time.monotonic()
            res = self._rpc(
                {
                    "cmd": "memorize_session",
                    "user_id": self.config.user_id,
                    "resource_url": str(session_file.resolve()),
                }
            )
            s_ms = (time.monotonic() - s_t0) * 1000.0
            items_cnt = int((res or {}).get("items_count") or 0)
            cats_cnt = int((res or {}).get("categories_count") or 0)
            if isinstance((res or {}).get("stats"), dict):
                self.usage_stats["memorize"] = dict(res["stats"])

            if progress_cb is not None:
                progress_cb({
                    "completed_sessions": idx,
                    "total_sessions": total,
                    "detail": f"{item['document_id'][:22]} (+{items_cnt} items)",
                })
            else:
                print(
                    f"[memu-py] session {idx}/{total} ({item['document_id']}) -> +{items_cnt} items, {cats_cnt} cats ({s_ms:.0f}ms)",
                    flush=True,
                )
            artifacts.append({
                "session": idx,
                "document_id": item["document_id"],
                "items_count": items_cnt,
                "categories_count": cats_cnt,
                "latency_ms": round(s_ms, 1),
            })

        elapsed_ms = (time.monotonic() - started) * 1000.0
        stats = self.get_usage_stats()
        if isinstance(stats.get("memorize"), dict):
            artifacts.append({"usage_summary": stats["memorize"]})
        return MemorizeReport(
            sessions_ingested=total,
            batches=total,
            latency_ms=elapsed_ms,
            artifacts=artifacts,
        )

    def list_stored_memories(self) -> list[dict[str, Any]]:
        res = self._rpc({"cmd": "list_stored", "user_id": self.config.user_id})
        if not isinstance(res, dict):
            return []

        out: list[dict[str, Any]] = []
        for cat in res.get("categories") or []:
            name = str(cat.get("name") or "category").strip()
            summary = str(cat.get("summary") or "").strip()
            if not summary:
                continue
            out.append({
                "track": "category",
                "name": f"category/{name}",
                "description": str(cat.get("description") or name),
                "content": summary,
            })

        items_by_res = res.get("items_by_resource") or {}
        for rid in sorted(items_by_res):
            units = items_by_res[rid]
            if not units:
                continue
            res_name = str(units[0].get("resource_name") or rid)
            lines = [
                f"- [{u.get('memory_type', 'item')}] {u.get('summary', '').strip()}"
                for u in units
                if str(u.get("summary") or "").strip()
            ]
            if not lines:
                continue
            out.append({
                "track": "item",
                "name": res_name,
                "description": f"memu-py extracted items from {res_name} ({len(lines)} items)",
                "content": "\n".join(lines),
            })

        return out

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        del topic, probe
        started = time.monotonic()
        raw = self._rpc(
            {
                "cmd": "retrieve",
                "user_id": self.config.user_id,
                "query": question,
                "phase": "retrieve",
            }
        )
        latency_ms = (time.monotonic() - started) * 1000.0
        chunks = _format_memu_py_retrieved_chunks(raw if isinstance(raw, dict) else None)
        return RetrieveResult(chunks=chunks, latency_ms=latency_ms, raw=raw if isinstance(raw, dict) else None)
