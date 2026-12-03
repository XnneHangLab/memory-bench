"""Lightweight `.env` loader for the memory-bench repository root."""

from __future__ import annotations

import os
from pathlib import Path

_LOADED = False


def parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a `.env` file without mutating `os.environ`."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        k = key.strip()
        if not k:
            continue
        v = val.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        out[k] = v
    return out


def load_repo_dotenv(dotenv_path: Path | None = None, *, force: bool = False) -> Path | None:
    """Load `<repo>/.env` into `os.environ` using `setdefault` so explicit shell env wins."""
    global _LOADED
    if _LOADED and not force:
        return None
    target = dotenv_path or (Path(__file__).resolve().parents[2] / ".env")
    _LOADED = True
    if not target.is_file():
        return None
    for key, value in parse_dotenv_file(target).items():
        if key not in os.environ or not os.environ[key].strip():
            if value != "":
                os.environ[key] = value
    return target


def resolve_deepseek_api_key() -> str:
    """Resolve API key from env (`.env` / shell) or `~/.pi/agent/models.json` (`xnne-new`)."""
    load_repo_dotenv()
    for key_name in ("HINDSIGHT_API_LLM_API_KEY", "BENCH_LLM_API_KEY"):
        val = os.environ.get(key_name, "").strip()
        if val:
            return val
    models_json = Path.home() / ".pi" / "agent" / "models.json"
    if models_json.is_file():
        import json

        data = json.loads(models_json.read_text(encoding="utf-8"))
        prov_name = os.environ.get("BENCH_LLM_PROVIDER", "xnne-new").strip() or "xnne-new"
        prov = data.get("providers", {}).get(prov_name) or {}
        key = str(prov.get("apiKey") or "").strip()
        if key:
            return key
    return ""
