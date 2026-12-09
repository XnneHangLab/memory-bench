"""Hindsight adapter mapping canonical benchmark streams to local native Hindsight (pg0, no Docker)."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import MemorizeReport, MemoryAdapter, RetrieveResult, RetrievedChunk, flatten_messages_for_text
from .env import load_repo_dotenv, resolve_deepseek_api_key
from .memu import DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_EMBED_MODEL, ensure_ollama_model


def resolve_hindsight_command(hindsight_repo: str | Path | None = None) -> list[str]:
    """Resolve `hindsight-api` launcher without requiring global PATH installation."""
    if hindsight_repo is not None:
        repo = Path(hindsight_repo)
        for rel in ((".venv", "Scripts", "python.exe"), (".venv", "bin", "python")):
            cand = repo.joinpath(*rel)
            if cand.is_file():
                return [str(cand), "-m", "hindsight_api.main"]

    default_lab = Path(r"C:\lab\hindsight")
    for rel in ((".venv", "Scripts", "python.exe"), (".venv", "bin", "python")):
        cand = default_lab.joinpath(*rel)
        if cand.is_file():
            return [str(cand), "-m", "hindsight_api.main"]

    if bin_path := shutil.which("hindsight-api"):
        return [bin_path]
    return [sys.executable, "-m", "hindsight_api.main"]


def session_to_hindsight_item(session: dict[str, Any]) -> dict[str, Any]:
    """Convert one canonical replay session into a Hindsight `retain` memory item.

    Uses Hindsight's native JSON conversation-turn array format so `chunk_text`
    splits cleanly at turn boundaries without leaking benchmark bucket/topic labels.
    """
    turns = flatten_messages_for_text(session.get("messages", []))
    if not turns:
        raise ValueError(f"Session {session.get('node_id')!r} produced no valid Hindsight turns")
    item: dict[str, Any] = {
        "content": json.dumps(turns, ensure_ascii=False),
        "document_id": f"{int(session.get('session_index', 0)):03d}_{session.get('node_id', 'session')}",
    }
    ts = session.get("simulated_timestamp")
    if ts:
        item["timestamp"] = ts
    return item


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _extract_pg0_instance_name(database_url: str) -> str | None:
    url = database_url.strip()
    if url == "pg0" or url.startswith("pg0?"):
        return "hindsight"
    if not url.startswith("pg0://"):
        return None
    rest = url[6:].split("?", 1)[0]
    if "@" in rest:
        rest = rest.rsplit("@", 1)[1]
    name = rest.split(":", 1)[0].strip()
    return name or "hindsight"


@dataclass
class HindsightConfig:
    """Native local configuration for Hindsight (`pg0-embedded`, Ollama `bge-m3`, DeepSeek LLM)."""

    hindsight_repo: Path = Path(r"C:\lab\hindsight")
    database_url: str = "pg0://memory-bench-storytalk"
    api_url: str | None = None
    bank_id: str = "storytalk"
    llm_provider: str = "deepseek"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-flash"
    llm_api_key: str | None = None
    llm_reasoning_effort: str | None = "none"
    embed_provider: str = "openai"
    embed_base_url: str = f"{DEFAULT_OLLAMA_BASE_URL}/v1"
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL
    embed_api_key: str = "ollama"
    reranker_provider: str = "rrf"
    enable_auto_consolidation: bool = True
    consolidate_after_memorize: bool = True
    batch_size: int = 3
    recall_budget: str = "mid"
    recall_max_tokens: int = 4096
    recall_top_k: int = 50
    recall_types: list[str] | None = None
    recall_include_chunks: bool = False
    fresh_db: bool = True
    startup_timeout_s: float = 120.0
    request_timeout_s: float = 480.0
    logs_dir: Path | None = None
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"Hindsight batch_size must be positive, got {self.batch_size}")
        if self.recall_top_k < 0:
            raise ValueError(f"Hindsight recall_top_k must be >= 0, got {self.recall_top_k}")

    @classmethod
    def from_env(
        cls,
        *,
        bank_id: str = "storytalk",
        database_url: str | None = None,
        logs_dir: Path | None = None,
        fresh_db: bool = True,
    ) -> HindsightConfig:
        """Build local non-Docker HindsightConfig aligned with `.env`, Ollama `bge-m3`, and `deepseek-flash`."""
        load_repo_dotenv()
        ollama_base = (os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
        ollama_v1 = ollama_base if ollama_base.endswith("/v1") else f"{ollama_base}/v1"
        embed_base = (os.environ.get("HINDSIGHT_API_EMBEDDINGS_OPENAI_BASE_URL") or ollama_v1).strip()
        embed_model = (
            os.environ.get("HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL")
            or os.environ.get("OLLAMA_EMBED_MODEL")
            or DEFAULT_OLLAMA_EMBED_MODEL
        ).strip()
        llm_base = (
            os.environ.get("HINDSIGHT_API_LLM_BASE_URL")
            or os.environ.get("BENCH_LLM_BASE_URL")
            or "https://api.deepseek.com/v1"
        ).strip()
        llm_model = (
            os.environ.get("HINDSIGHT_API_LLM_MODEL")
            or os.environ.get("BENCH_LLM_MODEL")
            or "deepseek-flash"
        ).strip()
        db_url = (database_url or os.environ.get("HINDSIGHT_API_DATABASE_URL") or f"pg0://memory-bench-{bank_id}").strip()
        api_url = (os.environ.get("HINDSIGHT_API_URL") or "").strip() or None
        repo = Path(os.environ.get("HINDSIGHT_REPO") or r"C:\lab\hindsight")
        auto_cons_raw = (os.environ.get("HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION") or "true").strip().lower()
        effort_raw = (
            os.environ.get("HINDSIGHT_API_LLM_REASONING_EFFORT")
            or os.environ.get("BENCH_LLM_REASONING_EFFORT")
            or "none"
        ).strip()
        return cls(
            hindsight_repo=repo,
            database_url=db_url,
            api_url=api_url,
            bank_id=bank_id,
            llm_provider=(os.environ.get("HINDSIGHT_API_LLM_PROVIDER") or "deepseek").strip(),
            llm_base_url=llm_base,
            llm_model=llm_model,
            llm_api_key=resolve_deepseek_api_key() or None,
            llm_reasoning_effort=effort_raw or None,
            embed_provider=(os.environ.get("HINDSIGHT_API_EMBEDDINGS_PROVIDER") or "openai").strip(),
            embed_base_url=embed_base,
            embed_model=embed_model,
            embed_api_key=(os.environ.get("HINDSIGHT_API_EMBEDDINGS_OPENAI_API_KEY") or "ollama").strip(),
            reranker_provider=(os.environ.get("HINDSIGHT_API_RERANKER_PROVIDER") or "rrf").strip(),
            recall_top_k=int((os.environ.get("HINDSIGHT_RECALL_TOP_K") or "50").strip()),
            enable_auto_consolidation=auto_cons_raw in ("1", "true", "yes"),
            fresh_db=fresh_db,
            logs_dir=logs_dir,
        )


class HindsightAdapter(MemoryAdapter):
    """Adapter driving native Hindsight (`pg0` + REST API, zero Docker) over canonical replay data."""

    name = "hindsight"

    def __init__(self, config: HindsightConfig) -> None:
        self.config = config
        self.cmd_prefix = resolve_hindsight_command(config.hindsight_repo)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self._workdir: tempfile.TemporaryDirectory[str] | None = None
        self._active_url: str | None = config.api_url.rstrip("/") if config.api_url else None
        atexit.register(self.close)

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["HINDSIGHT_API_DATABASE_URL"] = self.config.database_url
        env["HINDSIGHT_API_LLM_PROVIDER"] = self.config.llm_provider
        env["HINDSIGHT_API_LLM_MODEL"] = self.config.llm_model
        if self.config.llm_base_url:
            env["HINDSIGHT_API_LLM_BASE_URL"] = self.config.llm_base_url
        api_key = self.config.llm_api_key or resolve_deepseek_api_key()
        if api_key:
            env["HINDSIGHT_API_LLM_API_KEY"] = api_key
        if self.config.llm_reasoning_effort is not None:
            env["HINDSIGHT_API_LLM_REASONING_EFFORT"] = self.config.llm_reasoning_effort
        if "opencode.ai" in (self.config.llm_base_url or "").lower() and not env.get("HINDSIGHT_API_LLM_DEFAULT_HEADERS"):
            env["HINDSIGHT_API_LLM_DEFAULT_HEADERS"] = json.dumps(
                {
                    "x-opencode-session": f"memory-bench-hindsight-{self.config.bank_id}",
                    "User-Agent": "memory-bench/1.0",
                },
                ensure_ascii=False,
            )
        env["HINDSIGHT_API_EMBEDDINGS_PROVIDER"] = self.config.embed_provider
        env["HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"] = self.config.embed_model
        env["HINDSIGHT_API_EMBEDDINGS_OPENAI_BASE_URL"] = self.config.embed_base_url
        env["HINDSIGHT_API_EMBEDDINGS_OPENAI_API_KEY"] = self.config.embed_api_key
        env["HINDSIGHT_API_RERANKER_PROVIDER"] = self.config.reranker_provider
        env["HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION"] = "true" if self.config.enable_auto_consolidation else "false"
        env["HINDSIGHT_API_WORKERS"] = "1"
        env["HINDSIGHT_API_MCP_ENABLED"] = "false"
        env["HINDSIGHT_API_RUN_MIGRATIONS_ON_STARTUP"] = "true"
        # Bypass ambient HTTP proxy (e.g. 127.0.0.1:7897) when calling local Ollama or Hindsight API.
        existing_np = env.get("NO_PROXY", "")
        merged_np = ",".join(dict.fromkeys([x.strip() for x in f"127.0.0.1,localhost,{existing_np}".split(",") if x.strip()]))
        env["NO_PROXY"] = merged_np
        env["no_proxy"] = merged_np
        env.update(self.config.extra_env)
        return env

    def _http_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        if not self._active_url:
            raise RuntimeError("Hindsight API URL not active; call _ensure_server() or set config.api_url")
        url = f"{self._active_url}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout or self.config.request_timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Hindsight {method} {path} failed ({exc.code}): {detail[:800]}") from exc

    def _pg0_python(self) -> str:
        first = self.cmd_prefix[0].lower()
        if first.endswith("python.exe") or first.endswith("python"):
            return self.cmd_prefix[0]
        return sys.executable

    def _reset_pg0_instance(self) -> None:
        inst = _extract_pg0_instance_name(self.config.database_url)
        if not inst:
            return
        py = self._pg0_python()
        code = "import sys; from pg0 import Pg0; Pg0(name=sys.argv[1]).drop(force=True)"
        subprocess.run([py, "-c", code, inst], check=False, capture_output=True, text=True, timeout=30)

    def _stop_pg0_instance(self) -> None:
        if self.config.api_url:
            return
        inst = _extract_pg0_instance_name(self.config.database_url)
        if not inst:
            return
        py = self._pg0_python()
        code = "import sys; from pg0 import Pg0; Pg0(name=sys.argv[1]).stop()"
        subprocess.run([py, "-c", code, inst], check=False, capture_output=True, text=True, timeout=20)

    def reset_db(self) -> None:
        """Ensure isolated Hindsight storage starts spotless before `memorize()`."""
        self.close()
        if self.config.api_url:
            self._active_url = self.config.api_url.rstrip("/")
            try:
                self._http_json("DELETE", f"/v1/default/banks/{urllib.parse.quote(self.config.bank_id)}")
            except Exception:
                pass
            return
        self._reset_pg0_instance()

    def _ensure_server(self) -> str:
        if self._active_url and (self.config.api_url or (self._proc is not None and self._proc.poll() is None)):
            return self._active_url

        if self.config.embed_provider.lower() == "openai" and "11434" in self.config.embed_base_url:
            ensure_ollama_model(self.config.embed_model, self.config.embed_base_url)

        port = _find_free_port("127.0.0.1")
        # Run in an empty temp dir so hindsight_api's `find_dotenv(usecwd=True, override=True)`
        # cannot clobber per-run isolated env overrides.
        self._workdir = tempfile.TemporaryDirectory(prefix="hindsight-bench-cwd-")
        env = self._build_env()
        cmd = [*self.cmd_prefix, "--host", "127.0.0.1", "--port", str(port), "--no-access-log"]

        stdout_target: Any = subprocess.DEVNULL
        stderr_target: Any = subprocess.STDOUT
        if self.config.logs_dir is not None:
            self.config.logs_dir.mkdir(parents=True, exist_ok=True)
            self._log_fh = (self.config.logs_dir / "hindsight_server.log").open("wb")
            stdout_target = self._log_fh

        self._proc = subprocess.Popen(
            cmd,
            cwd=self._workdir.name,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout_target,
            stderr=stderr_target,
        )
        self._active_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + self.config.startup_timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"Hindsight server exited prematurely (code={self._proc.returncode})")
            try:
                req = urllib.request.Request(f"{self._active_url}/health", method="GET")
                with self._opener.open(req, timeout=2.0) as resp:
                    if resp.status == 200:
                        return self._active_url
            except Exception as exc:
                last_err = exc
            time.sleep(0.8)
        self.close()
        raise RuntimeError(f"Timed out waiting for Hindsight server on port {port}: {last_err}")

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=5)
            finally:
                self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None
        if self._workdir is not None:
            try:
                self._workdir.cleanup()
            except Exception:
                pass
            self._workdir = None
        if not self.config.api_url:
            self._active_url = None
            self._stop_pg0_instance()

    def _wait_bank_operations(self, *, timeout_s: float = 240.0) -> None:
        bank_q = urllib.parse.quote(self.config.bank_id)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            pending = self._http_json("GET", f"/v1/default/banks/{bank_q}/operations?status=pending")
            running = self._http_json("GET", f"/v1/default/banks/{bank_q}/operations?status=running")
            p_ops = pending.get("operations") or []
            r_ops = running.get("operations") or []
            if not p_ops and not r_ops:
                return
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for Hindsight background operations on bank={self.config.bank_id}")

    def prepare_memorize_payload(self, session: dict[str, Any]) -> dict[str, Any]:
        return session_to_hindsight_item(session)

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

        self._ensure_server()
        bank_q = urllib.parse.quote(self.config.bank_id)
        if self.config.fresh_db:
            self._http_json("PUT", f"/v1/default/banks/{bank_q}", {"name": self.config.bank_id})
        else:
            try:
                self._http_json("GET", f"/v1/default/banks/{bank_q}/memories/list?limit=1&offset=0")
            except Exception:
                self._http_json("PUT", f"/v1/default/banks/{bank_q}", {"name": self.config.bank_id})

        items = [self.prepare_memorize_payload(s) for s in sessions]
        batches = [items[i : i + self.config.batch_size] for i in range(0, len(items), self.config.batch_size)]
        started = time.monotonic()
        artifacts: list[dict[str, Any]] = []
        completed_sessions = 0
        total_sessions = len(sessions)

        for idx, batch in enumerate(batches, start=1):
            b_t0 = time.monotonic()
            resp = self._http_json(
                "POST",
                f"/v1/default/banks/{bank_q}/memories",
                {"items": batch, "async": False},
            )
            b_ms = (time.monotonic() - b_t0) * 1000.0
            completed_sessions += len(batch)
            if progress_cb is not None:
                progress_cb({
                    "completed_sessions": completed_sessions,
                    "total_sessions": total_sessions,
                    "detail": f"batch {idx}/{len(batches)} ({b_ms / 1000:.1f}s)",
                })
            else:
                print(
                    f"[hindsight] batch {idx}/{len(batches)} ({len(batch)} sessions) retained ({b_ms:.0f}ms)",
                    flush=True,
                )
            artifacts.append({
                "batch": idx,
                "document_ids": [it["document_id"] for it in batch],
                "items_count": resp.get("items_count", len(batch)),
                "usage": resp.get("usage"),
            })

        if self.config.consolidate_after_memorize:
            if progress_cb is not None:
                progress_cb({
                    "completed_sessions": completed_sessions,
                    "total_sessions": total_sessions,
                    "detail": "consolidating graph",
                })
            self._wait_bank_operations()
            cons = self._http_json("POST", f"/v1/default/banks/{bank_q}/consolidate", {})
            op_id = cons.get("operation_id")
            if op_id:
                self._wait_bank_operations()

        elapsed_ms = (time.monotonic() - started) * 1000.0
        return MemorizeReport(
            sessions_ingested=len(sessions),
            batches=len(batches),
            latency_ms=elapsed_ms,
            artifacts=artifacts,
        )

    def list_stored_memories(self) -> list[dict[str, Any]]:
        self._ensure_server()
        bank_q = urllib.parse.quote(self.config.bank_id)
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        offset = 0
        limit = 500
        while True:
            data = self._http_json("GET", f"/v1/default/banks/{bank_q}/memories/list?limit={limit}&offset={offset}")
            items = data.get("items") or []
            for it in items:
                ftype = str(it.get("fact_type") or it.get("type") or "memory")
                doc_id = str(it.get("document_id") or ("consolidated-observations" if ftype == "observation" else "bank"))
                grouped.setdefault((ftype, doc_id), []).append(it)
            total = int(data.get("total", len(items)))
            offset += len(items)
            if not items or offset >= total:
                break

        out: list[dict[str, Any]] = []
        for (ftype, doc_id), units in grouped.items():
            lines: list[str] = []
            for u in units:
                txt = str(u.get("text") or "").strip()
                if not txt:
                    continue
                ctx = str(u.get("context") or "").strip()
                lines.append(f"- {txt}" + (f" ({ctx})" if ctx else ""))
            if not lines:
                continue
            out.append({
                "track": ftype,
                "name": doc_id,
                "description": f"{ftype} units ({len(lines)} facts)",
                "content": "\n".join(lines),
            })
        return out

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        self._ensure_server()
        bank_q = urllib.parse.quote(self.config.bank_id)
        payload: dict[str, Any] = {
            "query": question,
            "budget": self.config.recall_budget,
            "max_tokens": self.config.recall_max_tokens,
        }
        if self.config.recall_types:
            payload["types"] = self.config.recall_types
        if self.config.recall_include_chunks:
            payload["include"] = {"chunks": {"max_tokens": 2048}}
        else:
            payload["include"] = {}

        started = time.monotonic()
        raw = self._http_json("POST", f"/v1/default/banks/{bank_q}/memories/recall", payload)
        latency_ms = (time.monotonic() - started) * 1000.0

        chunks: list[RetrievedChunk] = []
        raw_results = raw.get("results") or []
        limited_results = raw_results[: self.config.recall_top_k] if self.config.recall_top_k > 0 else raw_results
        for res in limited_results:
            text = str(res.get("text") or "").strip()
            if not text:
                continue
            scores_obj = res.get("scores") or {}
            score = scores_obj.get("final") if isinstance(scores_obj, dict) else None
            chunks.append(
                RetrievedChunk(
                    text=text,
                    source=str(res.get("document_id") or res.get("id") or ""),
                    score=float(score) if isinstance(score, (int, float)) else None,
                    track=str(res.get("type") or "memory"),
                    metadata={
                        "occurred_start": res.get("occurred_start"),
                        "mentioned_at": res.get("mentioned_at"),
                        "entities": res.get("entities"),
                    },
                )
            )
        return RetrieveResult(chunks=chunks, latency_ms=latency_ms, raw=raw)
