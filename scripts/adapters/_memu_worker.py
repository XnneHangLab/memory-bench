"""Persistent JSON-line stdio worker driving native `memU` `MemoryService` in its isolated `.venv`.

Runs inside `C:\\lab\\memU\\.venv` so:
1. Segment vector search can oversample candidates (`max(file_top_k * 4, 20)`) before `MemUAdapter.retrieve()`
   rolls segments up into up to `file_top_k` (default 5) distinct files — preventing one multi-segment file
   from starving sibling files out of top-5 recall.
2. Repeated queries measure true SQLite + vector retrieval latency without subprocess cold-starts.

Protocol:
  stdin:  one JSON object per line `{"cmd": "init"|"retrieve"|"list_files"|"close", ...}`
  stdout: one JSON object per line `{"ok": true, "result": ...}` or `{"ok": false, "error": ...}`
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


def _apply_worker_env(cfg: dict[str, Any]) -> None:
    os.environ["MEMU_MEMORY_MODE"] = str(cfg.get("memory_mode") or "local")
    os.environ["MEMU_DB"] = str(cfg["db_path"])
    os.environ["MEMU_EVENTS_BASE_URL"] = ""
    os.environ["MEMU_TEMPLATE_BASE_URL"] = ""
    if cfg.get("config_path"):
        os.environ["MEMU_CONFIG"] = str(cfg["config_path"])
    existing_np = os.environ.get("NO_PROXY", "")
    merged_np = ",".join(
        dict.fromkeys([x.strip() for x in f"127.0.0.1,localhost,{existing_np}".split(",") if x.strip()])
    )
    os.environ["NO_PROXY"] = merged_np
    os.environ["no_proxy"] = merged_np


def _build_service(cfg: dict[str, Any]) -> Any:
    _apply_worker_env(cfg)
    # Prevent `scripts/adapters/memu.py` in `sys.path[0]` from shadowing the real `memu` package.
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != script_dir]

    from memu.app import MemoryService
    from memu.app.settings import ProgressiveRetrieveConfig
    from memu.env import database_config, embedding_profile

    profile = dict(embedding_profile())
    if cfg.get("embed_provider"):
        profile["provider"] = cfg["embed_provider"]
    if cfg.get("embed_model"):
        profile["embed_model"] = cfg["embed_model"]
    if cfg.get("base_url"):
        profile["base_url"] = cfg["base_url"]
    if cfg.get("api_key"):
        profile["api_key"] = cfg["api_key"]

    file_top_k = max(1, int(cfg.get("retrieve_top_k", 5)))
    # Oversample segment hits so a single multi-segment file cannot crowd out sibling distinct files.
    segment_top_k = max(file_top_k * 4, 20)
    resource_top_k = max(1, int(cfg.get("resource_top_k", 5)))
    raw_tracks = cfg.get("tracks")
    tracks = [str(t) for t in raw_tracks] if raw_tracks else None
    resource_enabled = bool(cfg.get("resource_enabled", True if tracks is None else ("skill" in tracks)))
    file_cfg: dict[str, Any] = {"enabled": True, "top_k": segment_top_k}
    if tracks is not None:
        file_cfg["tracks"] = tracks
    pr_cfg = ProgressiveRetrieveConfig(
        file=file_cfg,
        resource={"enabled": resource_enabled, "top_k": resource_top_k},
    )
    return MemoryService(
        embedding_profiles={"default": profile},
        database_config=database_config(str(cfg["db_path"])),
        progressive_retrieve_config=pr_cfg,
    )


async def _list_all_files(service: Any) -> dict[str, Any]:
    all_files: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        page = await service.list_all_recall_files(cursor=cursor, limit=100)
        all_files.extend(page.get("recall_files") or [])
        cursor = page.get("next_cursor")
        if not cursor:
            break
    return {"recall_files": all_files}


def main() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    real_stdout = sys.stdout
    service = None
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def reply(payload: dict[str, Any]) -> None:
        real_stdout.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        real_stdout.flush()

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd == "init":
                    with redirect_stdout(sys.stderr):
                        service = _build_service(req["config"])
                    reply({"ok": True, "result": {"ready": True}})
                elif cmd == "retrieve":
                    if service is None:
                        raise RuntimeError("Worker not initialized")
                    with redirect_stdout(sys.stderr):
                        res = loop.run_until_complete(service.progressive_retrieve(str(req["query"])))
                    reply({"ok": True, "result": res})
                elif cmd == "list_files":
                    if service is None:
                        raise RuntimeError("Worker not initialized")
                    with redirect_stdout(sys.stderr):
                        res = loop.run_until_complete(_list_all_files(service))
                    reply({"ok": True, "result": res})
                elif cmd == "close":
                    reply({"ok": True, "result": {"closed": True}})
                    break
                else:
                    raise ValueError(f"Unknown command: {cmd!r}")
            except Exception as exc:
                reply({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        with redirect_stdout(sys.stderr):
            try:
                loop.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
