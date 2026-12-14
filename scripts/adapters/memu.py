"""memU adapter mapping canonical benchmark streams to `memu memorize` / `memu retrieve`."""

from __future__ import annotations

import atexit
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import MemorizeReport, MemoryAdapter, RetrieveResult, RetrievedChunk

_MEMU_WORKER_SCRIPT = Path(__file__).resolve().with_name("_memu_worker.py")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def _tokenize_cjk_bm25(text: str) -> list[str]:
    """Mixed ASCII-word + CJK bigram tokenizer (zero external dict dependencies)."""
    if not text:
        return []
    tokens = _ASCII_WORD_RE.findall(text.lower())
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


class _SimpleBM25Okapi:
    """Minimal Okapi BM25 scorer matching rank_bm25.BM25Okapi defaults (k1=1.5, b=0.75)."""

    def __init__(self, corpus: list[list[str]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_freqs: list[dict[str, int]] = []
        self.doc_lens: list[int] = []
        df: dict[str, int] = {}
        for doc in corpus:
            self.doc_lens.append(len(doc))
            freqs: dict[str, int] = {}
            for tok in doc:
                freqs[tok] = freqs.get(tok, 0) + 1
            self.doc_freqs.append(freqs)
            for tok in freqs:
                df[tok] = df.get(tok, 0) + 1
        self.avgdl = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 1.0
        self.idf: dict[str, float] = {
            tok: math.log(((self.corpus_size - cnt + 0.5) / (cnt + 0.5)) + 1.0)
            for tok, cnt in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        if not self.corpus_size or not query_tokens:
            return [0.0] * self.corpus_size
        scores = [0.0] * self.corpus_size
        for q_tok in query_tokens:
            idf = self.idf.get(q_tok)
            if idf is None or idf <= 0.0:
                continue
            for idx, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(q_tok, 0)
                if not tf:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1.0) / denom)
        return scores

MAX_MEMORIZE_SESSIONS = 10  # mirrors memu.cli.MAX_MEMORIZE_SESSIONS
VALID_MEMU_TRACKS = ("memory", "skill")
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


def _normalize_memu_tracks(tracks: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    if tracks is None:
        return ("memory",)
    normalized = tuple(dict.fromkeys(str(t).strip().lower() for t in tracks if str(t).strip()))
    if not normalized:
        raise ValueError("memU tracks must not be empty")
    invalid = [t for t in normalized if t not in VALID_MEMU_TRACKS]
    if invalid:
        raise ValueError(f"Unsupported memU tracks {invalid}; expected subset of {VALID_MEMU_TRACKS}")
    return normalized


def _classify_prepared_job_track(job_path: Path) -> str:
    """Classify one `memu memorize prepare` job `.txt` file into `memory`, `skill`, or `resource`."""
    try:
        text = job_path.read_text(encoding="utf-8")
    except OSError:
        return "memory"
    if "verify-resources" in text or "resources.md" in text:
        return "resource"
    if "reusable **skills**" in text or "_full.jsonl" in text:
        return "skill"
    return "memory"


def _filter_prepared_jobs_for_tracks(
    prepared: dict[str, Any],
    tracks: tuple[str, ...],
) -> tuple[list[str], str]:
    """Keep only prepared jobs belonging to enabled `tracks` and rebuild the verbatim prompt."""
    allowed = set(_normalize_memu_tracks(tracks))
    raw_jobs = [str(p) for p in (prepared.get("jobs") or [])]
    if allowed == set(VALID_MEMU_TRACKS):
        return raw_jobs, str(prepared["executor_prompt"])

    kept: list[str] = []
    for raw_path in raw_jobs:
        jpath = Path(raw_path)
        jtrack = _classify_prepared_job_track(jpath)
        if jtrack == "resource":
            if "skill" in allowed:
                kept.append(raw_path)
        elif jtrack in allowed:
            kept.append(raw_path)

    jobs_block = "\n".join(f"{idx}. {path}" for idx, path in enumerate(kept, start=1))
    prompt = (
        "Process this prepared memU self-evolve run in one agent session.\n"
        "Read and carry out every job file below in the listed order:\n"
        f"{jobs_block}\n"
        "Run one job at a time. Do not parallelize, skip, or reorder jobs. "
        "If any job fails, stop and report failure. Do not run `memu memorize commit`. "
        "Report success only after every job has completed."
    )
    return kept, prompt


@dataclass
class PiExecutor:
    """Sequential `pi` runner executing memU prepared self-evolve jobs cleanly on Windows."""

    model: str = "xnne-new/deepseek-flash"
    thinking: str = "off"
    tools: str = "read,bash,edit,write"
    tracks: tuple[str, ...] = ("memory",)
    timeout_seconds: int = 360
    logs_dir: Path | None = None
    include_descriptions: bool = False

    def _inject_description_index(self, kept_jobs: list[str], workspace: Path, enabled_tracks: tuple[str, ...]) -> None:
        existing = _read_existing_recall_mirrors(workspace, tracks=enabled_tracks)
        catalog_lines: list[str] = []
        for track in enabled_tracks:
            for item in existing.get(track, []):
                desc = item.get("description") or "(no description)"
                catalog_lines.append(
                    f"- `{track}/{item['filename']}` | name: `{item['name']}` | description: {desc}"
                )
        catalog_block = "\n".join(catalog_lines) if catalog_lines else "(no existing files yet)"
        replacement = (
            "Existing files index (`filename` + `description` as of batch start; also run `ls` to spot any files "
            "created or updated by earlier jobs in this batch):\n\n"
            f"{catalog_block}\n\n"
            "Review the **file names and descriptions first**. Only read a memory's full body if its name or "
            "description looks related to what the session covers — skip the rest."
        )
        old_pattern = re.compile(
            r"Read the \*\*file names first\*\*\. Only read a memory's full body if its name looks\s+"
            r"related to what the session covers — skip the rest\."
        )
        for raw_path in kept_jobs:
            jpath = Path(raw_path)
            if not jpath.is_file():
                continue
            text = jpath.read_text(encoding="utf-8")
            updated, count = old_pattern.subn(replacement, text, count=1)
            if count > 0:
                jpath.write_text(updated, encoding="utf-8", newline="\n")

    def __call__(self, prepared: dict[str, Any], env: dict[str, str]) -> None:
        enabled_tracks = _normalize_memu_tracks(self.tracks)
        kept_jobs, prompt = _filter_prepared_jobs_for_tracks(prepared, enabled_tracks)
        if not kept_jobs:
            return
        node_exe, cli_js = resolve_pi_cli()
        workspace = Path(prepared["workspace"])
        # Ensure empty track directories exist on batch 1 so `ls` / `read` jobs do not fail.
        for track_dir in enabled_tracks:
            (workspace / track_dir).mkdir(parents=True, exist_ok=True)
        if self.include_descriptions:
            self._inject_description_index(kept_jobs, workspace, enabled_tracks)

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
                f"returncode={res.returncode} elapsed_ms={elapsed_ms:.0f} "
                f"tracks={','.join(enabled_tracks)} jobs={len(kept_jobs)}/{len(prepared.get('jobs', []))}\n"
                f"--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}\n",
                encoding="utf-8",
                newline="\n",
            )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()[-800:]
            raise RuntimeError(f"PiExecutor failed for {prepared['run_id']} (exit={res.returncode}): {detail}")


def _extract_json_object_from_text(text: str) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _resolve_direct_llm_endpoint(
    model_spec: str = "xnne-new/deepseek-flash",
    *,
    provider_override: str | None = None,
) -> tuple[str, str, str, str]:
    """Resolve `(provider, model_id, base_url, api_key)` from env or `~/.pi/agent/models.json`."""
    env_key = os.environ.get("BENCH_LLM_API_KEY")
    env_url = os.environ.get("BENCH_LLM_BASE_URL")
    if "/" in model_spec:
        spec_provider, spec_model = model_spec.split("/", 1)
    else:
        spec_provider, spec_model = "", model_spec
    pname = provider_override or spec_provider or os.environ.get("BENCH_LLM_PROVIDER") or "xnne-new"
    mname = os.environ.get("BENCH_LLM_MODEL") or spec_model or "deepseek-flash"

    if env_key and env_url:
        return pname, mname, env_url.rstrip("/"), env_key

    models_json = Path.home() / ".pi" / "agent" / "models.json"
    if models_json.is_file():
        data = json.loads(models_json.read_text(encoding="utf-8"))
        prov = data.get("providers", {}).get(pname)
        if prov and prov.get("apiKey") and prov.get("baseUrl"):
            return pname, mname, str(prov["baseUrl"]).rstrip("/"), str(prov["apiKey"])
    raise RuntimeError(
        f"Missing LLM credentials for DirectLLMExecutor (provider={pname!r}); "
        "configure ~/.pi/agent/models.json or BENCH_LLM_BASE_URL/BENCH_LLM_API_KEY"
    )


def _format_jsonl_session(path: Path) -> tuple[str, bool]:
    """Format one prepared JSONL transcript compactly and report whether any tool items exist."""
    lines_out: list[str] = []
    has_tools = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        item = json.loads(raw_line)
        itype = item.get("type")
        if itype == "message":
            role = str(item.get("role") or "user")
            content = str(item.get("content") or "").strip()
            if content:
                lines_out.append(f"{role}: {content}")
        elif itype == "tool_call":
            has_tools = True
            args_txt = json.dumps(item.get("arguments", {}), ensure_ascii=False)
            lines_out.append(f"[tool_call {item.get('name', 'tool')}] {args_txt[:400]}")
        elif itype == "tool_result":
            has_tools = True
            res_txt = item.get("content")
            if not isinstance(res_txt, str):
                res_txt = json.dumps(res_txt, ensure_ascii=False)
            lines_out.append(f"[tool_result {item.get('name', 'tool')}] {res_txt[:400]}")
    return "\n".join(lines_out).strip(), has_tools


def _read_existing_recall_mirrors(
    workspace: Path,
    *,
    tracks: tuple[str, ...] = VALID_MEMU_TRACKS,
) -> dict[str, list[dict[str, str]]]:
    """Read current mirrored recall markdown files from `workspace` for enabled `tracks`."""
    enabled = _normalize_memu_tracks(tracks)
    out: dict[str, list[dict[str, str]]] = {t: [] for t in enabled}
    for track in enabled:
        tdir = workspace / track
        if not tdir.is_dir():
            continue
        for md_path in sorted(tdir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            name = md_path.stem
            desc = ""
            body = text
            if text.startswith("---\n"):
                parts = re.split(r"^---\n", text, maxsplit=2, flags=re.MULTILINE)
                if len(parts) == 3:
                    _, fm, body = parts
                    for fline in fm.splitlines():
                        k, sep, v = fline.partition(":")
                        if not sep:
                            continue
                        if k.strip() == "name" and v.strip():
                            name = v.strip()
                        elif k.strip() == "description":
                            desc = v.strip()
            out[track].append({
                "filename": md_path.name,
                "name": name,
                "description": desc,
                "content": body.strip(),
            })
    return out


def _sanitize_kebab_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\-]+", "-", str(raw_name or "").strip().lower()).strip("-")
    return re.sub(r"-{2,}", "-", cleaned)


def _apply_direct_recall_writes(
    workspace: Path,
    operations: list[dict[str, Any]],
    *,
    allowed_tracks: tuple[str, ...] = VALID_MEMU_TRACKS,
) -> list[dict[str, str]]:
    """Validate and atomically write LLM-proposed recall markdown updates into `workspace`."""
    allowed = set(_normalize_memu_tracks(allowed_tracks))
    written: list[dict[str, str]] = []
    for op in operations:
        if not isinstance(op, dict):
            continue
        track = str(op.get("track") or "").strip().lower()
        if track not in allowed:
            continue
        safe_name = _sanitize_kebab_name(str(op.get("name") or ""))
        if not safe_name:
            continue
        desc = " ".join(str(op.get("description") or "").splitlines()).strip()
        content = str(op.get("content") or "").strip()
        clear_flag = bool(op.get("empty"))

        out_dir = workspace / track
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{safe_name}.md"
        if not content:
            if track == "memory" and clear_flag and out_path.exists():
                payload = f"---\nname: {safe_name}\ndescription: {desc}\nempty: true\n---\n"
                out_path.write_text(payload, encoding="utf-8", newline="\n")
                written.append({"track": track, "name": safe_name, "action": "cleared"})
            continue

        payload = f"---\nname: {safe_name}\ndescription: {desc}\n---\n{content}\n"
        out_path.write_text(payload, encoding="utf-8", newline="\n")
        written.append({"track": track, "name": safe_name, "action": "upserted"})
    return written


@dataclass
class DirectLLMExecutor:
    """Single-shot direct-LLM executor replacing Pi's multi-turn file-tool ReAct loop.

    Reads the batch transcripts and current `memory/` + `skill/` markdown files in Python,
    makes ONE structured Responses API call per batch, and writes validated updates directly
    into `prepared["workspace"]` for `memu memorize commit` (zero changes to upstream `memU`).
    """

    model: str = "xnne-new/deepseek-flash"
    provider: str | None = None
    reasoning_effort: str | None = "none"
    tracks: tuple[str, ...] = ("memory",)
    inline_existing_char_budget: int = 48000
    timeout_seconds: int = 120
    retries: int = 3
    logs_dir: Path | None = None
    last_stats: dict[str, Any] = field(default_factory=dict, init=False)
    cumulative_stats: dict[str, int] = field(
        default_factory=lambda: {
            "batches": 0,
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
            "files_written": 0,
        },
        init=False,
    )

    def _build_batch_prompt(self, workspace: Path) -> tuple[str, str]:
        enabled = _normalize_memu_tracks(self.tracks)
        include_skill = "skill" in enabled
        existing = _read_existing_recall_mirrors(workspace, tracks=enabled)
        all_existing = [
            {"track": track, **item}
            for track in enabled
            for item in existing.get(track, [])
        ]
        total_existing_chars = sum(len(it["content"]) + len(it["description"]) for it in all_existing)

        input_dir = workspace / "input"
        pattern = "*_full.jsonl" if include_skill else "[0-9]*.jsonl"
        transcript_files = sorted(
            (p for p in input_dir.glob(pattern) if include_skill or not p.stem.endswith("_full")),
            key=lambda p: int(p.stem.split("_", 1)[0]) if p.stem.split("_", 1)[0].isdigit() else 9999,
        )
        sessions_text: list[str] = []
        for idx, tpath in enumerate(transcript_files, start=1):
            mem_path = input_dir / f"{idx}.jsonl"
            formatted, _has_tools = _format_jsonl_session(tpath)
            if not formatted and mem_path.is_file() and tpath != mem_path:
                formatted, _ = _format_jsonl_session(mem_path)
            if formatted:
                sessions_text.append(f"### Session {idx}\n{formatted}")

        if total_existing_chars <= self.inline_existing_char_budget:
            existing_block = json.dumps(all_existing, ensure_ascii=False, indent=2)
        else:
            batch_blob = "\n".join(sessions_text).lower()
            ranked = sorted(
                all_existing,
                key=lambda it: sum(
                    1
                    for tok in re.findall(r"[a-z0-9\u4e00-\u9fff]{2,}", f"{it['name']} {it['description']}".lower())
                    if tok in batch_blob
                ),
                reverse=True,
            )
            top_names = {(it["track"], it["name"]) for it in ranked[:12]}
            compact_existing = [
                it
                if (it["track"], it["name"]) in top_names
                else {
                    "track": it["track"],
                    "name": it["name"],
                    "description": it["description"],
                    "content": "(omitted; unchanged unless matched)",
                }
                for it in all_existing
            ]
            existing_block = json.dumps(compact_existing, ensure_ascii=False, indent=2)

        track_rule_lines = []
        if "memory" in enabled:
            track_rule_lines.append(
                "- `memory` track: mine what happened in each session into durable, reusable user memory — "
                "small markdown files that record stable facts about the user, their projects, and how they like to work. "
                "Do nothing (no-op) if a session records nothing durable worth keeping (it just followed known preferences, "
                "or is too task-specific to reuse). Do not invent a memory to justify the run."
            )
        if include_skill:
            track_rule_lines.append(
                "- `skill` track: mine repeatable workflows for a task family into durable, reusable skills. "
                "Do nothing (no-op) if the session just fulfilled a one-off request without a repeatable new workflow."
            )
        track_union = "|".join(enabled)
        instructions = (
            "You are the self-evolve memory pass for an agent's workspace. "
            f"Given existing markdown files ({', '.join(f'`{t}`' for t in enabled)}) plus a batch of new sessions, "
            "carry out the same decisions in ONE JSON response instead of shell/file tool steps.\n\n"
            "Rules:\n"
            + "\n".join(track_rule_lines)
            + "\n"
            "- For each session, pick no-op, patch existing file(s) in place preserving unrelated content (re-using the exact existing kebab-case `name`), or create a new file under a meaningful kebab-case `name`.\n"
            "- Style: use prose or bullet points (not Markdown tables). Write each fact on one physical line as a complete statement "
            "with its subject, meaning, and necessary scope or conditions. Include dates only to establish validity/scope or historical recall. Avoid bare references such as 'same as above'.\n"
            "- Output ONLY a valid JSON object matching:\n"
            '{"decisions":[{"session":1,"status":"no-op|patched|created","note":"short summary"}],'
            f'"files":[{{"track":"{track_union}","name":"kebab-case-name","description":"one-line summary","content":"full markdown body"}}]}}'
        )
        user_prompt = (
            f"## Existing Recall Files ({len(all_existing)} files)\n"
            f"{existing_block}\n\n"
            f"## New Sessions in This Batch ({len(sessions_text)} sessions)\n"
            + "\n\n".join(sessions_text)
        )
        return instructions, user_prompt

    def _call_llm_json(
        self,
        instructions: str,
        prompt_text: str,
        *,
        session_id: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], float]:
        _pname, model_id, base_url, api_key = _resolve_direct_llm_endpoint(
            self.model, provider_override=self.provider
        )
        payload: dict[str, Any] = {
            "model": model_id,
            "instructions": instructions,
            "input": prompt_text,
        }
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = f"{base_url}/responses"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "memory-bench/1.0",
        }
        if "opencode.ai" in base_url.lower() or session_id:
            headers["x-opencode-session"] = session_id or f"memory-bench-{uuid.uuid4().hex[:12]}"
        last_exc: Exception | None = None
        for attempt in range(1, self.retries + 1):
            started = time.monotonic()
            req = urllib.request.Request(
                url,
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                llm_ms = (time.monotonic() - started) * 1000.0
                texts = [
                    part.get("text", "")
                    for item in raw.get("output", [])
                    for part in item.get("content", [])
                    if part.get("type") in ("output_text", "text")
                ]
                parsed = _extract_json_object_from_text("\n".join(t for t in texts if t))
                return parsed, raw.get("usage", {}), llm_ms
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(1.5 * attempt)
        raise RuntimeError(f"DirectLLMExecutor failed after {self.retries} attempts: {last_exc}")

    def __call__(self, prepared: dict[str, Any], env: dict[str, str]) -> None:
        del env
        enabled = _normalize_memu_tracks(self.tracks)
        workspace = Path(prepared["workspace"])
        for track_dir in enabled:
            (workspace / track_dir).mkdir(parents=True, exist_ok=True)

        started = time.monotonic()
        instructions, prompt_text = self._build_batch_prompt(workspace)
        run_tag = str(prepared.get("run_id") or uuid.uuid4().hex[:12])
        parsed, usage, llm_ms = self._call_llm_json(
            instructions,
            prompt_text,
            session_id=f"memory-bench-memu-{run_tag}",
        )
        written = _apply_direct_recall_writes(
            workspace, list(parsed.get("files") or []), allowed_tracks=enabled
        )
        elapsed_ms = (time.monotonic() - started) * 1000.0

        details = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        cached_tok = int(details.get("cached_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))

        self.last_stats = {
            "run_id": prepared.get("run_id"),
            "llm_ms": round(llm_ms, 1),
            "elapsed_ms": round(elapsed_ms, 1),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_tokens": cached_tok,
            "total_tokens": tot_tok,
            "written": written,
            "decisions": parsed.get("decisions") or [],
        }
        self.cumulative_stats["batches"] += 1
        self.cumulative_stats["llm_calls"] += 1
        self.cumulative_stats["input_tokens"] += in_tok
        self.cumulative_stats["output_tokens"] += out_tok
        self.cumulative_stats["cached_tokens"] += cached_tok
        self.cumulative_stats["total_tokens"] += tot_tok
        self.cumulative_stats["files_written"] += len(written)

        if self.logs_dir is not None:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.logs_dir / f"{prepared['run_id']}.json"
            log_file.write_text(json.dumps(self.last_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@dataclass
class DirectTwoStepExecutor(DirectLLMExecutor):
    """Two-step direct-LLM executor using only `filename + description + chars` for routing.

    Stage 1 sees ONLY `(track, filename, name, chars, description)` of existing files plus the new
    batch sessions and selects `read_files` (existing files whose body is needed for patching/inspection).
    If `read_files` is empty, Stage 1 finishes in 1 call (no-op or pure new creates).
    Otherwise Stage 2 loads ONLY the requested files' full content and outputs all Patches + Creates
    together in one final JSON response, with an automatic repair pass if `decisions` conflicts with
    an empty `files` array.
    """

    soft_file_chars: int = 1200
    hard_split_chars: int = 1500
    memory_contract: str | None = None

    def _collect_batch_sessions(self, workspace: Path, enabled: tuple[str, ...]) -> list[str]:
        include_skill = "skill" in enabled
        input_dir = workspace / "input"
        pattern = "*_full.jsonl" if include_skill else "[0-9]*.jsonl"
        transcript_files = sorted(
            (p for p in input_dir.glob(pattern) if include_skill or not p.stem.endswith("_full")),
            key=lambda p: int(p.stem.split("_", 1)[0]) if p.stem.split("_", 1)[0].isdigit() else 9999,
        )
        sessions_text: list[str] = []
        for idx, tpath in enumerate(transcript_files, start=1):
            mem_path = input_dir / f"{idx}.jsonl"
            formatted, _has_tools = _format_jsonl_session(tpath)
            if not formatted and mem_path.is_file() and tpath != mem_path:
                formatted, _ = _format_jsonl_session(mem_path)
            if formatted:
                sessions_text.append(f"### Session {idx}\n{formatted}")
        return sessions_text

    def _track_rule_lines(self, enabled: tuple[str, ...]) -> list[str]:
        lines = []
        if "memory" in enabled:
            lines.append(
                "- `memory` track: extract durable, reusable USER-SPECIFIC memory across ALL domains "
                "(engineering/projects, literary/film/music tastes & personal motifs, communication/style feedback, "
                "personal background/habits, and explicit fact or premise corrections).\n"
                "  * CAPTURE (`created` / `patched` / `need_read`) when the user reveals their own signal: "
                "shares personal aesthetic tastes, cross-work comparisons/self-projections, or sustained multi-turn critique; "
                "interrupts or pushes back against vague or generic answers (e.g., rejecting textbook/high-level summaries "
                "or pivoting to a preferred framing); confuses or corrects an author/plot/fact attribution; "
                "or establishes real project architecture, debugging traps, or workflow habits.\n"
                "  * MUST BE `no-op` for plain 1–2 turn objective encyclopedia/plot/syntax lookups where the user ONLY asks a factual question "
                "and reveals no personal stance, pushback, mistake/correction, or project constraint — EVEN IF the topic involves literature, "
                "music, or a famous creator already in memory (e.g., asking publication dates, award citations, synopses, prototypes, or background trivia -> `no-op`).\n"
                "  * DOMAIN-TOPIC NAMING CONVENTION: keep `name` as lowercase ASCII kebab-case prefixed by `<domain>-<topic>-<anchor>` "
                "(e.g., `lit-<author-or-work>-<focus>`, `music-<topic>`, `blog-<site>-<topic>`, `proj-<project>-<area>`, `profile-<area>`, `ops-<tool>-<issue>`) "
                "so related files cluster together alphabetically and Stage 1 can easily spot sibling entries in the same domain/topic. "
                "NEVER create catch-all umbrella names like `lit-misc`, `user-literary-discussion-tastes`, `user-coding-preferences`, or `misc-notes`.\n"
                f"  * ANTI-SNOWBALLING & FIDELITY SPLIT: keep each file focused on ONE cohesive topic/work/sub-problem (~300–{self.soft_file_chars} chars). "
                "NEVER summarize away concrete scenes, specific counter-corrections, quantitative evidence/paths, or explicit causal/trigger links "
                "(what triggers what vs nearby habits) just to save length. If adding new content to an existing file would mix distinct works or push it "
                f"past ~{self.hard_split_chars} chars, keep the existing file untouched and create a dedicated sibling file sharing the same "
                "`<domain>-<topic>` prefix (e.g. `<domain>-<topic>-<subfocus>`) instead of bloating or lossy compression.\n"
                "  * MULTI-BRANCH LONG SESSIONS -> MULTI-FILE SPLIT: when a single long conversation covers >= 2 independently retrievable threads "
                "(distinct works, translator/adaptation comparisons, concrete scene motifs/details, or factual scope boundaries), split the takeaways "
                "into 2–4 focused sibling files sharing a common `<domain>-<topic>` prefix (e.g., `<domain>-<topic>-themes`, `<domain>-<topic>-details`, "
                "`<domain>-<topic>-editions`) in `files` rather than collapsing the whole session into one thin ~500-char catch-all summary that drops "
                "concrete details.\n"
                "  * EXPLICIT VERDICTS, CHOICES & SCOPE LIMITS: NEVER dilute stances or comparisons into neutral summaries like 'compared A and B' or "
                "'discussed X vs Y'. Always record the explicit directional verdict (e.g., '明确偏好 A 而非 B，原因是……', 'prefers early period X over Y'), "
                "exact correction pairs ('误记 X -> 纠正为 Y'), and explicit scope exclusions ('仅限作品 A，不适用于 B').\n"
                "  * LANGUAGE PARITY: write both `description` and `content` in the primary natural language of the conversation "
                "(keep `name` ASCII kebab-case, and for Chinese conversations write Chinese descriptions/content rather than translating titles or concepts into English)."
            )
            if self.memory_contract and self.memory_contract.strip():
                lines.append(
                    "- `memory_contract` (user-defined preferences for what to keep vs skip):\n"
                    f"  {self.memory_contract.strip()}"
                )
        if "skill" in enabled:
            lines.append(
                "- `skill` track: mine repeatable workflows for a task family into durable, reusable skills. "
                "Do nothing (no-op) if the session just fulfilled a one-off request without a repeatable new workflow."
            )
        return lines

    def _build_stage1_prompt(
        self,
        all_existing: list[dict[str, str]],
        sessions_text: list[str],
        enabled: tuple[str, ...],
    ) -> tuple[str, str]:
        index_items = [
            {
                "track": it["track"],
                "name": it["name"],
                "chars": len(it["content"]),
                "description": it["description"],
            }
            for it in all_existing
        ]
        index_block = json.dumps(index_items, ensure_ascii=False, indent=2)
        track_union = "|".join(enabled)
        instructions = (
            "You are Stage 1 (Memory Worthiness & File Lookup) of the self-evolve memory pass for a personal companion & engineering workspace.\n"
            "First evaluate EACH session in this batch independently for user-specific durable memory value, using ONLY the "
            f"`filename + chars + description` index of existing files ({', '.join(f'`{t}`' for t in enabled)}) to check what already exists.\n\n"
            "Rules:\n"
            + "\n".join(self._track_rule_lines(enabled))
            + "\n"
            "- IMPORTANT (`description` is only an index, NOT proof of coverage): you have NOT seen existing file bodies. "
            "Never mark a valuable session `no-op` by guessing that 'an existing file probably already covers this'. "
            f"Whenever a valuable session belongs to the SAME specific work/subject/project as an existing index entry whose `chars` < {self.soft_file_chars}, "
            "add its exact `name` to `read_files` and set that session's status to `need_read` so Stage 2 can inspect and patch it.\n"
            f"- If an existing entry is already >= {self.soft_file_chars} chars OR the valuable session is about a DIFFERENT work/author/module, "
            "do NOT request `read_files` just to bloat it — plan a dedicated new focused file (`create`) instead.\n"
            "- CRITICAL CONSISTENCY: Every session marked `create` MUST have one or more corresponding focused objects in `files` when `read_files` is empty (`[]`) — multi-branch long sessions SHOULD emit 2–4 sibling files sharing a `<domain>-<topic>` prefix. "
            "If `read_files` is non-empty, leave `files` as `[]` and Stage 2 will emit ALL patched and created files together.\n"
            "- Never put an existing file's `name` inside `files` in Stage 1 (its full body is not loaded yet).\n"
            "- Style for any emitted `files`: use prose or bullet points (not Markdown tables). Write each fact on one physical line as a complete statement with its subject, meaning, and necessary scope or conditions. Include dates only to establish validity/scope or historical recall. Avoid bare references such as 'same as above'.\n"
            "- Output ONLY a valid JSON object matching:\n"
            '{"decisions":[{"session":1,"status":"no-op|create|need_read","note":"short summary"}],'
            '"read_files":["existing-kebab-case-name"],'
            f'"files":[{{"track":"{track_union}","name":"new-kebab-case-name","description":"one-line summary","content":"full markdown body"}}]}}'
        )
        user_prompt = (
            f"## Existing Recall Index ({len(index_items)} files — filename, chars & description only; bodies NOT loaded)\n"
            f"{index_block}\n\n"
            f"## New Sessions in This Batch ({len(sessions_text)} sessions)\n"
            + "\n\n".join(sessions_text)
        )
        return instructions, user_prompt

    def _build_stage2_prompt(
        self,
        all_existing: list[dict[str, str]],
        loaded_names: set[tuple[str, str]],
        sessions_text: list[str],
        enabled: tuple[str, ...],
    ) -> tuple[str, str]:
        loaded_files = [
            {
                "track": it["track"],
                "name": it["name"],
                "chars": len(it["content"]),
                "description": it["description"],
                "content": it["content"],
            }
            for it in all_existing
            if (it["track"], it["name"]) in loaded_names
        ]
        unloaded_index = [
            {
                "track": it["track"],
                "name": it["name"],
                "chars": len(it["content"]),
                "description": it["description"],
                "content": "(not loaded; do NOT overwrite)",
            }
            for it in all_existing
            if (it["track"], it["name"]) not in loaded_names
        ]
        track_union = "|".join(enabled)
        instructions = (
            "You are Stage 2 (Final Memory Merge & Create) of the self-evolve memory pass for a personal companion & engineering workspace.\n"
            "Full contents of the requested existing files are now loaded below. Re-evaluate the whole batch cleanly and emit ALL Patch and Create updates in ONE JSON response.\n\n"
            "Rules:\n"
            + "\n".join(self._track_rule_lines(enabled))
            + "\n"
            "- For each session, pick `no-op`, `patched` (re-using the exact `name` of a file from `Loaded Full Files` below, preserving unrelated content), or `created` (a genuinely new focused kebab-case `name` not in the existing index).\n"
            "- CRITICAL: NEVER emit an unloaded file in `files` — only patch files in `Loaded Full Files`. If no loaded file actually matches a valuable session's specific work or topic (distinct creators, works, or subsystems), DO NOT mark `patched` — mark `created` and emit a new dedicated file in `files`!\n"
            f"- ANTI-SNOWBALLING: keep each patched file <= ~{self.hard_split_chars} chars. If patching a loaded file would mix distinct works or exceed ~{self.hard_split_chars} chars, keep the loaded file untouched and emit a new dedicated file (`created`) instead.\n"
            "- MANDATORY OUTPUT CHECK: For EVERY session whose final `decisions[].status` is `created` or `patched`, you MUST include one or more corresponding file objects in "
            '"files" (multi-branch long sessions SHOULD split into 2–4 focused sibling files sharing a `<domain>-<topic>` prefix; never output `decisions` with `created`/`patched` while leaving `"files": []`).\n'
            "- Style: use prose or bullet points (not Markdown tables). Write each fact on one physical line as a complete statement with its subject, meaning, and necessary scope or conditions. Include dates only to establish validity/scope or historical recall. Avoid bare references such as 'same as above'.\n"
            "- Output ONLY a valid JSON object matching:\n"
            '{"decisions":[{"session":1,"status":"no-op|patched|created","note":"short summary"}],'
            f'"files":[{{"track":"{track_union}","name":"kebab-case-name","description":"one-line summary","content":"full markdown body"}}]}}'
        )
        user_prompt = (
            f"## Loaded Full Files for Inspection / Patching ({len(loaded_files)} files)\n"
            f"{json.dumps(loaded_files, ensure_ascii=False, indent=2)}\n\n"
            f"## Other Existing Files Index ({len(unloaded_index)} files — content not loaded)\n"
            f"{json.dumps(unloaded_index, ensure_ascii=False, indent=2)}\n\n"
            f"## New Sessions in This Batch ({len(sessions_text)} sessions)\n"
            + "\n\n".join(sessions_text)
        )
        return instructions, user_prompt

    def __call__(self, prepared: dict[str, Any], env: dict[str, str]) -> None:
        del env
        enabled = _normalize_memu_tracks(self.tracks)
        workspace = Path(prepared["workspace"])
        for track_dir in enabled:
            (workspace / track_dir).mkdir(parents=True, exist_ok=True)

        started = time.monotonic()
        existing = _read_existing_recall_mirrors(workspace, tracks=enabled)
        all_existing = [
            {"track": track, **item}
            for track in enabled
            for item in existing.get(track, [])
        ]
        sessions_text = self._collect_batch_sessions(workspace, enabled)

        run_tag = str(prepared.get("run_id") or uuid.uuid4().hex[:12])
        memu_sess_id = f"memory-bench-memu-{run_tag}"

        inst1, prompt1 = self._build_stage1_prompt(all_existing, sessions_text, enabled)
        parsed1, usage1, llm_ms1 = self._call_llm_json(inst1, prompt1, session_id=memu_sess_id)

        existing_lookup: dict[str, tuple[str, str]] = {}
        for it in all_existing:
            key_pair = (it["track"], it["name"])
            existing_lookup[it["name"].lower()] = key_pair
            existing_lookup[it["filename"].lower()] = key_pair
            existing_lookup[_sanitize_kebab_name(it["name"])] = key_pair

        requested_raw = [str(x).strip() for x in (parsed1.get("read_files") or []) if str(x).strip()]
        # Safety: if Stage 1 tried to emit an existing file directly without requesting read_files, force Stage 2 load.
        for op in (parsed1.get("files") or []):
            if isinstance(op, dict):
                cand = _sanitize_kebab_name(str(op.get("name") or ""))
                if cand in existing_lookup:
                    requested_raw.append(cand)

        loaded_names: set[tuple[str, str]] = set()
        loaded_display: list[str] = []
        for req in requested_raw:
            norm = req.lower()
            if norm.endswith(".md"):
                norm_stem = norm[:-3]
            else:
                norm_stem = norm
            matched = (
                existing_lookup.get(norm)
                or existing_lookup.get(norm_stem)
                or existing_lookup.get(_sanitize_kebab_name(norm_stem))
            )
            if matched and matched not in loaded_names:
                loaded_names.add(matched)
                loaded_display.append(matched[1])

        llm_calls = 1
        llm_ms2 = 0.0
        usage2: dict[str, Any] = {}
        final_parsed = parsed1
        if loaded_names:
            inst2, prompt2 = self._build_stage2_prompt(all_existing, loaded_names, sessions_text, enabled)
            final_parsed, usage2, llm_ms2 = self._call_llm_json(inst2, prompt2, session_id=memu_sess_id)
            llm_calls = 2

        existing_keys = {(it["track"], it["name"]) for it in all_existing}

        def _extract_safe_ops(parsed_obj: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
            ops: list[dict[str, Any]] = []
            skipped: list[str] = []
            for op in (parsed_obj.get("files") or []):
                if not isinstance(op, dict):
                    continue
                tr = str(op.get("track") or "").strip().lower()
                if tr not in enabled:
                    if len(enabled) == 1:
                        tr = enabled[0]
                    else:
                        continue
                raw_name = str(op.get("name") or "").strip()
                if raw_name.lower().endswith(".md"):
                    raw_name = raw_name[:-3]
                sname = _sanitize_kebab_name(raw_name)
                if sname.endswith("-md") and (tr, sname[:-3]) in existing_keys:
                    sname = sname[:-3]
                if not sname:
                    continue
                content = str(op.get("content") or "").strip()
                if not content and not (tr == "memory" and bool(op.get("empty"))):
                    continue
                if (tr, sname) in existing_keys and (tr, sname) not in loaded_names:
                    skipped.append(sname)
                    continue
                op_clean = dict(op)
                op_clean["track"] = tr
                op_clean["name"] = sname
                ops.append(op_clean)
            return ops, skipped

        safe_ops, skipped_unloaded = _extract_safe_ops(final_parsed)
        has_write_decision = any(
            str(d.get("status") or "").strip().lower() in ("create", "created", "patch", "patched")
            for d in (final_parsed.get("decisions") or [])
            if isinstance(d, dict)
        )
        repair_usage: dict[str, Any] = {}
        repair_ms = 0.0
        repaired = False
        if has_write_decision and not safe_ops:
            repaired = True
            rep_inst, rep_prompt = self._build_stage2_prompt(all_existing, loaded_names, sessions_text, enabled)
            rep_prompt += (
                "\n\n## REPAIR NOTICE (Consistency Error)\n"
                "Your previous output marked one or more sessions as `created` or `patched`, yet returned `files: []` "
                "(or targeted unloaded files: " + (", ".join(skipped_unloaded) or "none") + "). "
                "Do NOT drop `files`: if a session needs memory and no Loaded Full File matches it, emit a brand-new "
                "focused file (`created`) in `files`; if a Loaded Full File matches (and chars < "
                f"{self.hard_split_chars}), emit the full patched file in `files`."
            )
            rep_parsed, repair_usage, repair_ms = self._call_llm_json(rep_inst, rep_prompt, session_id=memu_sess_id)
            llm_calls += 1
            rep_ops, rep_skipped = _extract_safe_ops(rep_parsed)
            if rep_ops or not rep_skipped:
                final_parsed = rep_parsed
                safe_ops = rep_ops
                skipped_unloaded = rep_skipped

        written = _apply_direct_recall_writes(workspace, safe_ops, allowed_tracks=enabled)
        elapsed_ms = (time.monotonic() - started) * 1000.0

        def _u(u: dict[str, Any]) -> tuple[int, int, int, int]:
            det = u.get("input_tokens_details") if isinstance(u.get("input_tokens_details"), dict) else {}
            i = int(u.get("input_tokens") or 0)
            o = int(u.get("output_tokens") or 0)
            c = int(det.get("cached_tokens") or 0)
            t = int(u.get("total_tokens") or (i + o))
            return i, o, c, t

        i1, o1, c1, t1 = _u(usage1)
        i2, o2, c2, t2 = _u(usage2)
        i3, o3, c3, t3 = _u(repair_usage)
        in_tok, out_tok, cached_tok, tot_tok = i1 + i2 + i3, o1 + o2 + o3, c1 + c2 + c3, t1 + t2 + t3

        self.last_stats = {
            "run_id": prepared.get("run_id"),
            "llm_calls": llm_calls,
            "stage1_llm_ms": round(llm_ms1, 1),
            "stage2_llm_ms": round(llm_ms2, 1),
            "repair_llm_ms": round(repair_ms, 1),
            "repaired": repaired,
            "llm_ms": round(llm_ms1 + llm_ms2 + repair_ms, 1),
            "elapsed_ms": round(elapsed_ms, 1),
            "read_files_requested": requested_raw,
            "loaded_files": loaded_display,
            "skipped_unloaded": skipped_unloaded,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_tokens": cached_tok,
            "total_tokens": tot_tok,
            "written": written,
            "decisions": final_parsed.get("decisions") or [],
        }
        self.cumulative_stats["batches"] += 1
        self.cumulative_stats["llm_calls"] += llm_calls
        self.cumulative_stats["input_tokens"] += in_tok
        self.cumulative_stats["output_tokens"] += out_tok
        self.cumulative_stats["cached_tokens"] += cached_tok
        self.cumulative_stats["total_tokens"] += tot_tok
        self.cumulative_stats["files_written"] += len(written)

        if self.logs_dir is not None:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.logs_dir / f"{prepared['run_id']}.json"
            log_file.write_text(json.dumps(self.last_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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
    bm25_hybrid: bool = False
    tracks: tuple[str, ...] = ("memory",)
    isolate_config: bool = True
    fresh_db: bool = True
    request_timeout_s: float = 180.0
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tracks = _normalize_memu_tracks(self.tracks)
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
        bm25_hybrid: bool = False,
        tracks: tuple[str, ...] = ("memory",),
        memu_repo: Path | None = None,
        fresh_db: bool = True,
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
            bm25_hybrid=bm25_hybrid,
            tracks=tracks,
            isolate_config=True,
            fresh_db=fresh_db,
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
        self._bm25_cache: dict[str, Any] | None = None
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
                "tracks": list(self.config.tracks),
                "resource_enabled": "skill" in self.config.tracks,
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
        self._bm25_cache = None
        for p in (self.config.db_path, Path(f"{self.config.db_path}-wal"), Path(f"{self.config.db_path}-shm")):
            if p.exists():
                p.unlink()

    def memorize(
        self,
        sessions: list[dict[str, Any]],
        *,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> MemorizeReport:
        if not sessions:
            return MemorizeReport(sessions_ingested=0, batches=0)
        if self.executor is None:
            raise RuntimeError(
                "MemUAdapter.memorize() requires an `executor(prepared_json, env)` callback to execute "
                "self-evolve jobs between `memu memorize prepare` and `memu memorize commit`; "
                "use `export_memorize_batches()` for offline payload preparation."
            )

        if hasattr(self.executor, "tracks"):
            self.executor.tracks = self.config.tracks
        self.config.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.config.fresh_db:
            self.reset_db()
        else:
            self._bm25_cache = None
        env = self._build_env()
        flags = self._common_cli_flags()
        started = time.monotonic()
        artifacts: list[dict[str, Any]] = []
        completed_sessions = 0
        total_sessions = len(sessions)

        with tempfile.TemporaryDirectory(prefix="memu-bench-inputs-") as tmp:
            batches = self.export_memorize_batches(sessions, Path(tmp))
            for b_idx, batch_files in enumerate(batches, start=1):
                b_started = time.monotonic()
                prepared = self._run_cli(["memorize", "prepare", *[str(p) for p in batch_files], *flags], env=env)
                run_id = prepared["run_id"]
                if progress_cb is not None:
                    progress_cb({
                        "completed_sessions": completed_sessions,
                        "total_sessions": total_sessions,
                        "detail": f"batch {b_idx}/{len(batches)} ({len(batch_files)}s)",
                    })
                else:
                    print(
                        f"[memu] batch {b_idx}/{len(batches)} ({len(batch_files)} sessions) -> {run_id}",
                        flush=True,
                    )
                try:
                    self.executor(prepared, env)
                    committed = self._run_cli(["memorize", "commit", run_id, *flags], env=env)
                    b_ms = (time.monotonic() - b_started) * 1000.0
                    completed_sessions += len(batch_files)
                    if progress_cb is not None:
                        progress_cb({
                            "completed_sessions": completed_sessions,
                            "total_sessions": total_sessions,
                            "detail": f"batch {b_idx}/{len(batches)} · {len(committed.get('recall_files', []))} files ({b_ms / 1000:.1f}s)",
                        })
                    else:
                        print(
                            f"[memu] batch {b_idx}/{len(batches)} committed ({b_ms:.0f}ms, files={len(committed.get('recall_files', []))})",
                            flush=True,
                        )
                    art = {"run_id": run_id, "sessions": [p.name for p in batch_files], "committed": committed}
                    if getattr(self.executor, "last_stats", None):
                        art["executor_stats"] = dict(self.executor.last_stats)
                    artifacts.append(art)
                except BaseException:
                    try:
                        self._run_cli(["memorize", "discard", run_id, "--json"], env=env)
                    except Exception:
                        pass
                    raise

        elapsed_ms = (time.monotonic() - started) * 1000.0
        self._bm25_cache = None
        return MemorizeReport(
            sessions_ingested=len(sessions),
            batches=len(batches),
            latency_ms=elapsed_ms,
            artifacts=artifacts,
        )

    def list_stored_memories(self) -> list[dict[str, Any]]:
        allowed = set(self.config.tracks)
        if self.config.memory_mode == "local" and _MEMU_WORKER_SCRIPT.is_file():
            res = self._rpc({"cmd": "list_files"})
            files = list((res or {}).get("recall_files", []))
        else:
            res = self._run_cli(["list-files", *self._common_cli_flags()])
            files = list(res.get("recall_files", []))
        return [f for f in files if f.get("track") in allowed]

    def _ensure_bm25_index(self) -> dict[str, Any] | None:
        if self._bm25_cache is not None:
            return self._bm25_cache
        db_path = self.config.db_path
        if not db_path.is_file():
            return None
        allowed = set(self.config.tracks)
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        except Exception:
            conn = sqlite3.connect(str(db_path))
        try:
            files_meta: dict[str, dict[str, Any]] = {}
            for row in conn.execute(
                "SELECT id, name, track, description, content, updated_at, created_at FROM memu_recall_files"
            ).fetchall():
                fid, name, track, desc, content, updated_at, created_at = row
                if str(track or "") not in allowed:
                    continue
                files_meta[str(fid)] = {
                    "id": str(fid),
                    "name": str(name or ""),
                    "track": str(track or ""),
                    "description": str(desc or ""),
                    "content": str(content or ""),
                    "updated_at": updated_at,
                    "created_at": created_at,
                }
            if not files_meta:
                return None

            doc_entries: list[tuple[str, str, list[str]]] = []
            for fid, fmeta in files_meta.items():
                hdr = f"{fmeta['name']} {fmeta['description']}".strip()
                htoks = _tokenize_cjk_bm25(hdr)
                if htoks:
                    doc_entries.append((fid, fmeta["description"] or fmeta["name"], htoks))

            for row in conn.execute(
                "SELECT recall_file_id, track, text FROM memu_recall_file_segments"
            ).fetchall():
                rfid, track, text = row
                fid = str(rfid or "")
                if fid not in files_meta:
                    continue
                if track and str(track) not in allowed:
                    continue
                stext = str(text or "").strip()
                if not stext:
                    continue
                fmeta = files_meta[fid]
                stoks = _tokenize_cjk_bm25(f"{fmeta['name']} {fmeta['description']}\n{stext}")
                if stoks:
                    doc_entries.append((fid, stext, stoks))
        finally:
            conn.close()

        if not doc_entries:
            return None
        bm25 = _SimpleBM25Okapi([toks for _, _, toks in doc_entries])
        self._bm25_cache = {"files": files_meta, "docs": doc_entries, "bm25": bm25}
        return self._bm25_cache

    def _bm25_rank_files(self, query: str, *, max_files: int) -> tuple[list[str], dict[str, float], dict[str, list[str]]]:
        cache = self._ensure_bm25_index()
        if not cache:
            return [], {}, {}
        q_toks = _tokenize_cjk_bm25(query)
        if not q_toks:
            return [], {}, {}
        scores = cache["bm25"].get_scores(q_toks)
        best_by_file: dict[str, float] = {}
        segs_by_file: dict[str, list[tuple[float, str]]] = {}
        for sc, (fid, stext, _) in zip(scores, cache["docs"]):
            if sc <= 0.0:
                continue
            if sc > best_by_file.get(fid, 0.0):
                best_by_file[fid] = float(sc)
            segs_by_file.setdefault(fid, []).append((float(sc), stext))

        ranked = sorted(best_by_file.items(), key=lambda kv: (-kv[1], kv[0]))[:max_files]
        file_order = [fid for fid, _ in ranked]
        top_segs = {
            fid: [txt for _, txt in sorted(segs_by_file.get(fid, []), key=lambda x: -x[0]) if txt]
            for fid in file_order
        }
        return file_order, dict(ranked), top_segs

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

        raw_files = list(raw.get("files") or [])
        files_by_id = {f["id"]: f for f in raw_files if isinstance(f, dict) and "id" in f}
        top_k = max(1, int(self.config.retrieve_top_k))
        inline_max_chars = 1500

        segments_by_file: dict[str, list[dict[str, Any]]] = {}
        orphan_segments: list[dict[str, Any]] = []
        for seg in raw.get("segments", []):
            if not isinstance(seg, dict):
                continue
            fid = seg.get("recall_file_id")
            if fid and fid in files_by_id:
                segments_by_file.setdefault(str(fid), []).append(seg)
            else:
                orphan_segments.append(seg)

        bm25_segs_by_file: dict[str, list[str]] = {}
        bm25_scores: dict[str, float] = {}
        if self.config.bm25_hybrid:
            b_started = time.monotonic()
            bm25_order, bm25_scores, bm25_segs_by_file = self._bm25_rank_files(
                question, max_files=max(top_k * 4, 20)
            )
            latency_ms += (time.monotonic() - b_started) * 1000.0
            if self._bm25_cache:
                for fid, fmeta in self._bm25_cache["files"].items():
                    files_by_id.setdefault(fid, fmeta)

            vec_order = [str(f["id"]) for f in raw_files if isinstance(f, dict) and f.get("id")]
            vec_ranks = {fid: idx for idx, fid in enumerate(vec_order)}
            bm25_ranks = {fid: idx for idx, fid in enumerate(bm25_order)}
            rrf_k = 60.0
            candidates = list(dict.fromkeys([*vec_order, *bm25_order]))
            fused_rows: list[tuple[float, float, str]] = []
            for fid in candidates:
                rrf = 0.0
                if fid in vec_ranks:
                    rrf += 1.0 / (rrf_k + vec_ranks[fid])
                if fid in bm25_ranks:
                    rrf += 1.0 / (rrf_k + bm25_ranks[fid])
                fused_rows.append((rrf, bm25_scores.get(fid, 0.0), fid))
            fused_rows.sort(key=lambda item: (-item[0], -item[1], item[2]))
            ordered_files = [files_by_id[fid] for _, _, fid in fused_rows if fid in files_by_id]
        else:
            ordered_files = raw_files

        chunks: list[RetrievedChunk] = []
        selected_file_ids: set[str] = set()

        # Primary path: roll up segment candidates into up to `retrieve_top_k` distinct files,
        # preserving descending max-segment score order returned by MemoryService._collect_files
        # (or RRF-fused vector + BM25 order when bm25_hybrid=True).
        for fmeta in ordered_files:
            if len(chunks) >= top_k:
                break
            fid = str(fmeta.get("id") or "")
            if fid and fid in selected_file_ids:
                continue
            segs = sorted(
                segments_by_file.get(fid, []),
                key=lambda s: float(s.get("score") or 0.0),
                reverse=True,
            )
            desc = str(fmeta.get("description") or "").strip()
            content = str(fmeta.get("content") or "").strip()
            if content and (len(content) <= inline_max_chars or (not segs and not bm25_segs_by_file.get(fid))):
                body = content
            else:
                seg_texts: list[str] = []
                for seg in segs[:2]:
                    stext = str(seg.get("text") or "").strip()
                    if stext and stext not in seg_texts:
                        seg_texts.append(stext)
                for btext in bm25_segs_by_file.get(fid, [])[:2]:
                    if len(seg_texts) >= 2:
                        break
                    if btext and btext not in seg_texts:
                        seg_texts.append(btext)
                body = "\n".join(seg_texts) or content or desc
            if not body:
                continue
            if fid:
                selected_file_ids.add(fid)
            source = str(fmeta.get("name") or desc or fid)
            score = fmeta.get("score")
            if score is None and segs:
                score = segs[0].get("score")
            if score is None and fid in bm25_scores:
                score = bm25_scores[fid]
            track = str(fmeta.get("track") or (segs[0].get("track") if segs else "") or "")
            text = f"[{desc}]\n{body}" if (desc and body != desc and not body.startswith(f"[{desc}]")) else body
            chunks.append(
                RetrievedChunk(
                    text=text,
                    source=source,
                    score=score,
                    track=track,
                    metadata={
                        "updated_at": fmeta.get("updated_at"),
                        "created_at": fmeta.get("created_at"),
                        "file_id": fid or None,
                        "segments_matched": len(segs),
                    },
                )
            )

        # Fallback for callers/tests providing only `segments` without `files` metadata:
        # group orphan segments by `recall_file_id` (or unique key) without exceeding `top_k` files.
        if orphan_segments and len(chunks) < top_k:
            orphan_groups: dict[str, list[dict[str, Any]]] = {}
            for idx, seg in enumerate(orphan_segments):
                key = str(seg.get("recall_file_id") or f"__seg_{idx}")
                orphan_groups.setdefault(key, []).append(seg)
            for key, segs in orphan_groups.items():
                if len(chunks) >= top_k:
                    break
                if key in selected_file_ids:
                    continue
                segs_sorted = sorted(segs, key=lambda s: float(s.get("score") or 0.0), reverse=True)
                seg_texts = [str(s.get("text") or "").strip() for s in segs_sorted[:2] if str(s.get("text") or "").strip()]
                body = "\n".join(seg_texts)
                if not body:
                    continue
                selected_file_ids.add(key)
                chunks.append(
                    RetrievedChunk(
                        text=body,
                        source=key,
                        score=segs_sorted[0].get("score"),
                        track=str(segs_sorted[0].get("track") or ""),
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
