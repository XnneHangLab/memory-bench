"""memU adapter mapping canonical benchmark streams to `memu memorize` / `memu retrieve`."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import MemorizeReport, MemoryAdapter, RetrieveResult, RetrievedChunk

_MEMU_WORKER_SCRIPT = Path(__file__).resolve().with_name("_memu_worker.py")

MAX_MEMORIZE_SESSIONS = 10  # mirrors memu.cli.MAX_MEMORIZE_SESSIONS
_EMBED_ENV_KEYS = frozenset({
    "MEMU_EMBED_PROVIDER",
    "MEMU_EMBED_MODEL",
    "MEMU_BASE_URL",
    "MEMU_API_KEY",
    "MEMU_EMBED_BATCH_SIZE",
})


def session_to_memu_input(session: dict[str, Any]) -> dict[str, Any]:
    """Convert a canonical benchmark session into strict memU MemorizeInput schema 1.0.

    Matches C:\\lab\\memU\\src\\memu\\app\\memorize\\input.py:
      - MessageInput: {"type": "message", "role": "user"|"assistant", "content": non-empty str}
      - ToolCallInput: {"type": "tool_call", "name": str, "arguments": JsonValue}
      - ToolResultInput: {"type": "tool_result", "content": JsonValue, ["name"], ["is_error"]}
    """
    items: list[dict[str, Any]] = []
    pending_context: list[str] = []

    for msg in session.get("messages", []):
        role = msg.get("role")
        content = str(msg.get("content", "")).strip()

        if role == "custom_message":
            if content:
                pending_context.append(content)
            continue

        if role == "user":
            parts = []
            if pending_context:
                parts.extend(pending_context)
                pending_context.clear()
            if content:
                parts.append(content)
            joined = "\n\n".join(parts).strip()
            if joined:
                items.append({"type": "message", "role": "user", "content": joined})
            continue

        if role == "assistant":
            if pending_context:
                items.append({"type": "message", "role": "user", "content": "\n\n".join(pending_context)})
                pending_context.clear()
            if content:
                items.append({"type": "message", "role": "assistant", "content": content})
            for tc in msg.get("tool_calls", []):
                name = str(tc.get("name", "")).strip() or "tool"
                items.append({
                    "type": "tool_call",
                    "name": name,
                    "arguments": tc.get("arguments", {}),
                })
            continue

        if role == "toolResult":
            tr: dict[str, Any] = {
                "type": "tool_result",
                "content": str(msg.get("content", "")),
            }
            tname = str(msg.get("tool_name") or "").strip()
            if tname:
                tr["name"] = tname
            if "is_error" in msg:
                tr["is_error"] = bool(msg["is_error"])
            items.append(tr)

    if pending_context:
        items.append({"type": "message", "role": "user", "content": "\n\n".join(pending_context)})

    if not any(it.get("type") == "message" for it in items):
        raise ValueError(f"Session {session.get('node_id')!r} produced no valid memU message item")

    return {"schema_version": "1.0", "items": items}


def resolve_memu_command(memu_repo: str | Path | None = None) -> list[str]:
    """Resolve `memu` CLI invocation without requiring global PATH installation."""
    if memu_repo is not None:
        repo = Path(memu_repo)
        venv_py = repo / ".venv" / "Scripts" / "python.exe"
        if not venv_py.is_file():
            venv_py = repo / ".venv" / "bin" / "python"
        if venv_py.is_file():
            return [str(venv_py), "-m", "memu.cli"]

    default_lab = Path(r"C:\lab\memU")
    if (default_lab / ".venv" / "Scripts" / "python.exe").is_file():
        return [str(default_lab / ".venv" / "Scripts" / "python.exe"), "-m", "memu.cli"]

    if memu_bin := shutil.which("memu"):
        return [memu_bin]
    return [sys.executable, "-m", "memu.cli"]


def resolve_memu_python(memu_repo: str | Path | None = None) -> list[str]:
    """Resolve isolated Python interpreter inside `C:\\lab\\memU\\.venv` (or fallback)."""
    cmd = resolve_memu_command(memu_repo)
    first = Path(cmd[0]).name.lower()
    if first in ("python.exe", "python"):
        return [cmd[0]]
    return [sys.executable]


def load_memu_embed_env(env_file: Path) -> dict[str, str]:
    """Read ONLY embedding settings from a dotenv file (never MEMU_DB or MEMU_MEMORY_MODE)."""
    out: dict[str, str] = {}
    env_file = Path(env_file).expanduser()
    if not env_file.is_file():
        return out
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        k = key.strip()
        if k in _EMBED_ENV_KEYS:
            out[k] = val.strip().strip("\"'")
    return out


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_EMBED_MODEL = "bge-m3"


def ensure_ollama_model(
    model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    start_if_needed: bool = True,
    wait_seconds: float = 15.0,
) -> list[str]:
    """Ensure local Ollama daemon is running and `model` (e.g. bge-m3) is installed."""
    api_root = base_url.rstrip("/")
    if api_root.endswith("/v1"):
        api_root = api_root[:-3]
    tags_url = f"{api_root}/api/tags"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def fetch_tags() -> list[str]:
        with opener.open(tags_url, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]

    try:
        installed = fetch_tags()
    except (urllib.error.URLError, TimeoutError, OSError):
        if not start_if_needed:
            raise
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            raise RuntimeError("Ollama binary not found on PATH; install Ollama or pass --embed-preset env-file")
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                subprocess, "DETACHED_PROCESS", 0
            )
        else:
            popen_kwargs["start_new_session"] = True
        subprocess.Popen([ollama_bin, "serve"], **popen_kwargs)

        deadline = time.monotonic() + wait_seconds
        last_err: Exception | None = None
        installed = []
        while time.monotonic() < deadline:
            time.sleep(0.6)
            try:
                installed = fetch_tags()
                break
            except Exception as exc:
                last_err = exc
        else:
            raise RuntimeError(f"Timed out waiting for Ollama daemon at {tags_url}: {last_err}")

    want_base = model.split(":", 1)[0].lower()
    if not any(m.lower() == model.lower() or m.split(":", 1)[0].lower() == want_base for m in installed):
        raise RuntimeError(f"Ollama model {model!r} not found (installed={installed}); run `ollama pull {model}`")
    return installed


def resolve_pi_cli() -> tuple[str, str]:
    """Resolve `(node_exe, pi_cli_js)` so Windows avoids cmd-wrapper newline mangling."""
    node_exe = os.environ.get("PI_NODE_EXE") or shutil.which("node")
    if not node_exe:
        raise FileNotFoundError("Could not find `node` on PATH (or PI_NODE_EXE)")

    if explicit_js := os.environ.get("PI_CLI_JS"):
        p = Path(explicit_js)
        if p.is_file():
            return node_exe, str(p)

    candidates: list[Path] = []
    candidates.append(Path(node_exe).resolve().parent / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js")
    if pi_bin := shutil.which("pi"):
        candidates.append(Path(pi_bin).resolve().parent / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js")
    for cand in candidates:
        if cand.is_file():
            return node_exe, str(cand)
    raise FileNotFoundError("Could not find @earendil-works/pi-coding-agent/dist/bundle/cli.js")


@dataclass
class PiExecutor:
    """Sequential `pi` runner executing memU prepared self-evolve jobs cleanly on Windows."""

    model: str = "xnne-new/deepseek-flash"
    thinking: str = "off"
    tools: str = "read,bash,edit,write"
    timeout_seconds: int = 360
    logs_dir: Path | None = None

    def __call__(self, prepared: dict[str, Any], env: dict[str, str]) -> None:
        node_exe, cli_js = resolve_pi_cli()
        workspace = Path(prepared["workspace"])
        # Ensure empty track directories exist on batch 1 so `ls` / `read` jobs do not fail.
        for track_dir in ("memory", "skill"):
            (workspace / track_dir).mkdir(parents=True, exist_ok=True)

        exec_env = dict(env)
        extra_path_dirs: list[str] = []
        if memu_bin := shutil.which("memu"):
            extra_path_dirs.append(str(Path(memu_bin).resolve().parent))
        if git_bin := shutil.which("git"):
            git_bash_bin = Path(git_bin).resolve().parent.parent / "bin"
            if (git_bash_bin / "bash.exe").is_file():
                extra_path_dirs.insert(0, str(git_bash_bin))
                exec_env.setdefault("SHELL", str(git_bash_bin / "bash.exe"))
        if extra_path_dirs:
            exec_env["PATH"] = os.pathsep.join([*extra_path_dirs, exec_env.get("PATH", "")])

        prompt = prepared["executor_prompt"]
        # Use Python subprocess direct CreateProcess argv (no cmd.exe) so multiline prompts pass cleanly.
        cmd = [
            node_exe,
            cli_js,
            "--offline",
            "-p",
            "--no-session",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--tools",
            self.tools,
            "--thinking",
            self.thinking,
            "--model",
            self.model,
            prompt,
        ]
        started = time.monotonic()
        res = subprocess.run(
            cmd,
            cwd=str(workspace),
            env=exec_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_seconds,
        )
        elapsed_ms = (time.monotonic() - started) * 1000.0
        if self.logs_dir is not None:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.logs_dir / f"{prepared['run_id']}.log"
            log_file.write_text(
                f"returncode={res.returncode} elapsed_ms={elapsed_ms:.0f} jobs={len(prepared.get('jobs', []))}\n"
                f"--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}\n",
                encoding="utf-8",
                newline="\n",
            )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()[-800:]
            raise RuntimeError(f"PiExecutor failed for {prepared['run_id']} (exit={res.returncode}): {detail}")


@dataclass
class MemUConfig:
    """Isolated runtime configuration so benchmark runs never mutate user's ~/.memu store."""

    db_path: Path
    memu_repo: Path | None = None
    memory_mode: str = "local"
    embed_provider: str | None = None
    embed_model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    batch_size: int = MAX_MEMORIZE_SESSIONS
    max_batch_chars: int | None = None
    retrieve_top_k: int = 20
    resource_top_k: int = 5
    isolate_config: bool = True
    fresh_db: bool = True
    request_timeout_s: float = 180.0
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 1 <= self.batch_size <= MAX_MEMORIZE_SESSIONS:
            raise ValueError(f"memU batch_size must be in 1..{MAX_MEMORIZE_SESSIONS}, got {self.batch_size}")
        if self.max_batch_chars is not None and self.max_batch_chars < 1:
            raise ValueError(f"memU max_batch_chars must be positive, got {self.max_batch_chars}")
        if self.retrieve_top_k < 1:
            raise ValueError(f"memU retrieve_top_k must be >= 1, got {self.retrieve_top_k}")
        if self.resource_top_k < 1:
            raise ValueError(f"memU resource_top_k must be >= 1, got {self.resource_top_k}")

    @classmethod
    def for_ollama_bge_m3(
        cls,
        db_path: Path,
        *,
        model: str = DEFAULT_OLLAMA_EMBED_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        batch_size: int = MAX_MEMORIZE_SESSIONS,
        max_batch_chars: int | None = None,
        retrieve_top_k: int = 20,
        resource_top_k: int = 5,
        memu_repo: Path | None = None,
    ) -> MemUConfig:
        """Isolated 100% local SQLite + local Ollama embedding preset (`mode=local`, zero cloud calls)."""
        v1_url = base_url.rstrip("/")
        if not v1_url.endswith("/v1"):
            v1_url = f"{v1_url}/v1"
        return cls(
            db_path=db_path,
            memu_repo=memu_repo,
            memory_mode="local",
            embed_provider="openai",
            embed_model=model,
            base_url=v1_url,
            api_key="ollama",
            batch_size=batch_size,
            max_batch_chars=max_batch_chars,
            retrieve_top_k=retrieve_top_k,
            resource_top_k=resource_top_k,
            isolate_config=True,
            extra_env={"NO_PROXY": "127.0.0.1,localhost"},
        )


class MemUAdapter(MemoryAdapter):
    """Adapter driving `memu memorize prepare/commit` and native `MemoryService` retrieval."""

    name = "memu"

    def __init__(
        self,
        config: MemUConfig,
        *,
        executor: Callable[[dict[str, Any], dict[str, str]], None] | None = None,
    ) -> None:
        self.config = config
        self.cmd_prefix = resolve_memu_command(config.memu_repo)
        self.py_cmd = resolve_memu_python(config.memu_repo)
        self.executor = executor
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        atexit.register(self.close)

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self.config.isolate_config:
            self.config.db_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_file = self.config.db_path.parent / "memu_bench_isolated.toml"
            if not cfg_file.exists():
                cfg_file.write_text("# Isolated config for memory-bench runs\n", encoding="utf-8")
            env["MEMU_CONFIG"] = str(cfg_file)
        env["MEMU_MEMORY_MODE"] = self.config.memory_mode
        env["MEMU_DB"] = str(self.config.db_path)
        env["MEMU_EVENTS_BASE_URL"] = ""  # disable telemetry during benchmark runs
        env["MEMU_TEMPLATE_BASE_URL"] = ""  # keep offline-safe & skip 24h remote template check
        if self.config.embed_provider:
            env["MEMU_EMBED_PROVIDER"] = self.config.embed_provider
        if self.config.embed_model:
            env["MEMU_EMBED_MODEL"] = self.config.embed_model
        if self.config.base_url:
            env["MEMU_BASE_URL"] = self.config.base_url
        if self.config.api_key:
            env["MEMU_API_KEY"] = self.config.api_key
        env.update(self.config.extra_env)
        return env

    def _common_cli_flags(self) -> list[str]:
        flags = ["--db", str(self.config.db_path), "--json"]
        if self.config.embed_provider:
            flags.extend(["--provider", self.config.embed_provider])
        if self.config.embed_model:
            flags.extend(["--embed-model", self.config.embed_model])
        if self.config.base_url:
            flags.extend(["--base-url", self.config.base_url])
        if self.config.api_key:
            flags.extend(["--api-key", self.config.api_key])
        return flags

    def _run_cli(self, subargs: list[str], *, env: dict[str, str] | None = None) -> dict[str, Any]:
        cmd = [*self.cmd_prefix, *subargs]
        res = subprocess.run(
            cmd,
            env=env or self._build_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        if res.returncode != 0:
            raise RuntimeError(f"memu CLI failed ({' '.join(subargs[:3])}): {res.stderr.strip() or res.stdout.strip()}")
        return json.loads(res.stdout) if res.stdout.strip() else {}

    def prepare_memorize_payload(self, session: dict[str, Any]) -> dict[str, Any]:
        return session_to_memu_input(session)

    def export_memorize_batches(self, sessions: list[dict[str, Any]], out_dir: Path) -> list[list[Path]]:
        """Materialize strict MemorizeInput JSON files grouped by batch_size and optional max_batch_chars."""
        out_dir.mkdir(parents=True, exist_ok=True)
        payload_entries: list[tuple[Path, int]] = []
        for idx, session in enumerate(sessions, start=1):
            payload = self.prepare_memorize_payload(session)
            serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            fname = f"{idx:03d}_{session.get('topic', 'topic')}_{session.get('node_id', 'node')}.json"
            target = out_dir / fname
            target.write_text(serialized, encoding="utf-8", newline="\n")
            payload_entries.append((target, len(serialized)))

        batches: list[list[Path]] = []
        current: list[Path] = []
        current_chars = 0
        max_chars = self.config.max_batch_chars
        for path, size in payload_entries:
            exceeds_count = len(current) >= self.config.batch_size
            exceeds_chars = max_chars is not None and current and (current_chars + size > max_chars)
            if exceeds_count or exceeds_chars:
                batches.append(current)
                current = []
                current_chars = 0
            current.append(path)
            current_chars += size
        if current:
            batches.append(current)

        manifest = {
            "total_sessions": len(sessions),
            "batch_size": self.config.batch_size,
            "max_batch_chars": max_chars,
            "batches": [[str(p.name) for p in batch] for batch in batches],
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        return batches

    def _read_worker_reply(self, timeout_s: float) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("memU worker process is not running")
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
            raise TimeoutError(f"memU worker timed out after {timeout_s:.1f}s")
        if err_box:
            raise RuntimeError(f"memU worker pipe read error: {err_box[0]}") from err_box[0]
        raw = result_box[0] if result_box else ""
        if not raw.strip():
            rc = self._proc.poll()
            raise RuntimeError(f"memU worker exited unexpectedly (returncode={rc})")
        parsed = json.loads(raw)
        if not parsed.get("ok"):
            raise RuntimeError(f"memU worker error: {parsed.get('error', 'unknown error')}")
        return parsed

    def _ensure_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = self._build_env()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        cmd = [*self.py_cmd, "-u", str(_MEMU_WORKER_SCRIPT)]
        self._proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        cfg_payload = {
            "cmd": "init",
            "config": {
                "memory_mode": self.config.memory_mode,
                "db_path": str(self.config.db_path),
                "config_path": env.get("MEMU_CONFIG"),
                "embed_provider": self.config.embed_provider,
                "embed_model": self.config.embed_model,
                "base_url": self.config.base_url,
                "api_key": self.config.api_key,
                "retrieve_top_k": self.config.retrieve_top_k,
                "resource_top_k": self.config.resource_top_k,
            },
        }
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(cfg_payload, ensure_ascii=False) + "\n")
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

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    try:
                        self._proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                        self._proc.stdin.flush()
                    except Exception:
                        pass
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=3)
                except Exception:
                    pass
            finally:
                self._proc = None

    def reset_db(self) -> None:
        """Delete the isolated SQLite store (plus WAL/SHM sidecars) so every rerun starts spotless."""
        self.close()
        for p in (self.config.db_path, Path(f"{self.config.db_path}-wal"), Path(f"{self.config.db_path}-shm")):
            if p.exists():
                p.unlink()

    def memorize(self, sessions: list[dict[str, Any]]) -> MemorizeReport:
        if not sessions:
            return MemorizeReport(sessions_ingested=0, batches=0)
        if self.executor is None:
            raise RuntimeError(
                "MemUAdapter.memorize() requires an `executor(prepared_json, env)` callback to execute "
                "self-evolve jobs between `memu memorize prepare` and `memu memorize commit`; "
                "use `export_memorize_batches()` for offline payload preparation."
            )

        self.config.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.config.fresh_db:
            self.reset_db()
        env = self._build_env()
        flags = self._common_cli_flags()
        started = time.monotonic()
        artifacts: list[dict[str, Any]] = []

        with tempfile.TemporaryDirectory(prefix="memu-bench-inputs-") as tmp:
            batches = self.export_memorize_batches(sessions, Path(tmp))
            for b_idx, batch_files in enumerate(batches, start=1):
                b_started = time.monotonic()
                prepared = self._run_cli(["memorize", "prepare", *[str(p) for p in batch_files], *flags], env=env)
                run_id = prepared["run_id"]
                print(
                    f"[memu] batch {b_idx}/{len(batches)} ({len(batch_files)} sessions) -> {run_id}",
                    flush=True,
                )
                try:
                    self.executor(prepared, env)
                    committed = self._run_cli(["memorize", "commit", run_id, *flags], env=env)
                    b_ms = (time.monotonic() - b_started) * 1000.0
                    print(
                        f"[memu] batch {b_idx}/{len(batches)} committed ({b_ms:.0f}ms, files={len(committed.get('recall_files', []))})",
                        flush=True,
                    )
                    artifacts.append({"run_id": run_id, "sessions": [p.name for p in batch_files], "committed": committed})
                except BaseException:
                    try:
                        self._run_cli(["memorize", "discard", run_id, "--json"], env=env)
                    except Exception:
                        pass
                    raise

        elapsed_ms = (time.monotonic() - started) * 1000.0
        return MemorizeReport(
            sessions_ingested=len(sessions),
            batches=len(batches),
            latency_ms=elapsed_ms,
            artifacts=artifacts,
        )

    def list_stored_memories(self) -> list[dict[str, Any]]:
        if self.config.memory_mode == "local" and _MEMU_WORKER_SCRIPT.is_file():
            res = self._rpc({"cmd": "list_files"})
            return list((res or {}).get("recall_files", []))
        res = self._run_cli(["list-files", *self._common_cli_flags()])
        return list(res.get("recall_files", []))

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
        if self.config.memory_mode == "local" and _MEMU_WORKER_SCRIPT.is_file():
            with self._lock:
                self._ensure_worker()
                assert self._proc is not None and self._proc.stdin is not None
                started = time.monotonic()
                self._proc.stdin.write(json.dumps({"cmd": "retrieve", "query": question}, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
                reply = self._read_worker_reply(self.config.request_timeout_s)
                latency_ms = (time.monotonic() - started) * 1000.0
                raw = dict(reply.get("result") or {})
        else:
            started = time.monotonic()
            raw = self._run_cli(["retrieve", question, *self._common_cli_flags()])
            latency_ms = (time.monotonic() - started) * 1000.0

        files_by_id = {f["id"]: f for f in raw.get("files", []) if "id" in f}
        chunks: list[RetrievedChunk] = []
        matched_file_ids: set[str] = set()

        for seg in raw.get("segments", []):
            fid = seg.get("recall_file_id")
            fmeta = files_by_id.get(fid, {})
            if fid:
                matched_file_ids.add(fid)
            source = fmeta.get("name") or fmeta.get("description") or str(fid or "")
            desc = fmeta.get("description")
            text = f"[{desc}]\n{seg.get('text', '')}" if desc else str(seg.get("text", ""))
            chunks.append(
                RetrievedChunk(
                    text=text,
                    source=source,
                    score=seg.get("score"),
                    track=str(seg.get("track") or fmeta.get("track") or ""),
                    metadata={"updated_at": fmeta.get("updated_at"), "created_at": fmeta.get("created_at")},
                )
            )

        for fid, fmeta in files_by_id.items():
            if fid in matched_file_ids:
                continue
            body = fmeta.get("content") or fmeta.get("description") or ""
            if body:
                chunks.append(
                    RetrievedChunk(
                        text=str(body),
                        source=str(fmeta.get("name") or fid),
                        score=fmeta.get("score"),
                        track=str(fmeta.get("track") or ""),
                    )
                )

        for res_item in raw.get("resources", []):
            cap = res_item.get("caption") or ""
            path = res_item.get("url") or res_item.get("local_path") or ""
            text = f"{cap} ({path})".strip()
            if text:
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        source=str(path),
                        score=res_item.get("score"),
                        track="resource",
                    )
                )

        return RetrieveResult(chunks=chunks, latency_ms=latency_ms, raw=raw)
