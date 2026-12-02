"""memU adapter mapping canonical benchmark streams to `memu memorize` / `memu retrieve`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import MemorizeReport, MemoryAdapter, RetrieveResult, RetrievedChunk

MAX_MEMORIZE_SESSIONS = 10  # mirrors memu.cli.MAX_MEMORIZE_SESSIONS


def session_to_memu_input(session: dict[str, Any]) -> dict[str, Any]:
    """Convert a canonical benchmark session into strict memU MemorizeInput schema 1.0.

    Matches C:\\lab\\memU\\src\\memu\\app\\memorize\\input.py:
      - MessageInput: {"type": "message", "role": "user"|"assistant", "content": non-empty str}
      - ToolCallInput: {"type": "tool_call", "name": str, "arguments": JsonValue}
      - ToolResultInput: {"type": "tool_result", "content": JsonValue, ["name"], ["is_error"]}
    """
    items: list[dict[str, Any]] = []
    pending_context: list[str] = []

    ts = session.get("simulated_timestamp")
    prefix = f"[session_timestamp: {ts}]\n" if ts else ""

    for msg in session.get("messages", []):
        role = msg.get("role")
        content = str(msg.get("content", "")).strip()

        if role == "custom_message":
            ctype = msg.get("custom_type", "context")
            if content:
                pending_context.append(f"[custom_message:{ctype}]\n{content}")
            continue

        if role == "user":
            parts = []
            if prefix:
                parts.append(prefix.rstrip())
                prefix = ""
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
            if prefix:
                items.append({"type": "message", "role": "user", "content": prefix.strip()})
                prefix = ""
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
    isolate_config: bool = True
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 1 <= self.batch_size <= MAX_MEMORIZE_SESSIONS:
            raise ValueError(f"memU batch_size must be in 1..{MAX_MEMORIZE_SESSIONS}, got {self.batch_size}")


class MemUAdapter(MemoryAdapter):
    """Adapter driving `memu memorize prepare/commit` and `memu retrieve` over canonical bench data."""

    name = "memu"

    def __init__(
        self,
        config: MemUConfig,
        *,
        executor: Callable[[dict[str, Any], dict[str, str]], None] | None = None,
    ) -> None:
        self.config = config
        self.cmd_prefix = resolve_memu_command(config.memu_repo)
        self.executor = executor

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
        """Materialize strict MemorizeInput JSON files grouped in batches <= 10 sessions."""
        out_dir.mkdir(parents=True, exist_ok=True)
        payload_paths: list[Path] = []
        for idx, session in enumerate(sessions, start=1):
            payload = self.prepare_memorize_payload(session)
            fname = f"{idx:03d}_{session.get('topic', 'topic')}_{session.get('node_id', 'node')}.json"
            target = out_dir / fname
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
            payload_paths.append(target)

        batches = [
            payload_paths[i : i + self.config.batch_size]
            for i in range(0, len(payload_paths), self.config.batch_size)
        ]
        manifest = {
            "total_sessions": len(sessions),
            "batch_size": self.config.batch_size,
            "batches": [[str(p.name) for p in batch] for batch in batches],
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        return batches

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
        env = self._build_env()
        flags = self._common_cli_flags()
        started = time.monotonic()
        artifacts: list[dict[str, Any]] = []

        with tempfile.TemporaryDirectory(prefix="memu-bench-inputs-") as tmp:
            batches = self.export_memorize_batches(sessions, Path(tmp))
            for batch_files in batches:
                prepared = self._run_cli(["memorize", "prepare", *[str(p) for p in batch_files], *flags], env=env)
                run_id = prepared["run_id"]
                try:
                    self.executor(prepared, env)
                    committed = self._run_cli(["memorize", "commit", run_id, *flags], env=env)
                    artifacts.append({"run_id": run_id, "committed": committed})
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
        res = self._run_cli(["list-files", *self._common_cli_flags()])
        return list(res.get("recall_files", []))

    def retrieve(self, question: str, *, topic: str = "", probe: dict[str, Any] | None = None) -> RetrieveResult:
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
