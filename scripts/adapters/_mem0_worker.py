"""Persistent JSON-line stdio worker driving native Mem0 in its isolated `.venv`.

Runs inside `C:\\lab\\mem0\\.venv` (no Docker) with:
- Embedded on-disk Qdrant (`path=.../qdrant`)
- Local SQLite history DB (`.../history.db`)
- Local Ollama `bge-m3` embeddings (`NO_PROXY=127.0.0.1,localhost`)
- DeepSeek LLM (`deepseek-flash`, `is_reasoning_model=True`, `reasoning_effort="none"`)

Protocol:
  stdin:  one JSON object per line `{"cmd": "memorize_session"|"get_all"|"search"|"close", ...}`
  stdout: one JSON object per line `{"ok": true, "result": ...}` or `{"ok": false, "error": ...}`
Any library prints/warnings are redirected to stderr so stdout stays strictly JSON-line clean.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


def _apply_worker_env(cfg: dict[str, Any]) -> None:
    storage_dir = Path(cfg["storage_dir"])
    storage_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MEM0_DIR"] = str(storage_dir)
    os.environ["MEM0_TELEMETRY"] = "false"
    # Prevent `mem0.llms.openai.OpenAILLM` from silently routing DeepSeek calls through OpenRouter.
    os.environ.pop("OPENROUTER_API_KEY", None)
    os.environ.pop("OPENROUTER_API_BASE", None)
    # Bypass ambient Windows HTTP proxies for loopback Ollama calls.
    existing_np = os.environ.get("NO_PROXY", "")
    merged_np = ",".join(
        dict.fromkeys([x.strip() for x in f"127.0.0.1,localhost,{existing_np}".split(",") if x.strip()])
    )
    os.environ["NO_PROXY"] = merged_np
    os.environ["no_proxy"] = merged_np


def _build_memory(cfg: dict[str, Any]) -> Any:
    _apply_worker_env(cfg)
    # Prevent `scripts/adapters/mem0.py` in `sys.path[0]` from shadowing the real `mem0` package.
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != script_dir]
    # Keep Mem0 warnings visible in worker stderr log (never on stdout JSON-RPC).
    logging.getLogger("mem0").setLevel(logging.WARNING)

    from mem0 import Memory
    from mem0.configs.base import MemoryConfig

    storage_dir = Path(cfg["storage_dir"])
    qdrant_dir = storage_dir / "qdrant"
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    history_db = storage_dir / "history.db"

    llm_cfg: dict[str, Any] = {
        "model": cfg["llm_model"],
        "api_key": cfg["llm_api_key"],
        "openai_base_url": cfg["llm_base_url"],
    }
    if cfg.get("llm_reasoning_effort") is not None:
        llm_cfg["is_reasoning_model"] = True
        llm_cfg["reasoning_effort"] = cfg["llm_reasoning_effort"]

    mem_cfg = MemoryConfig(
        history_db_path=str(history_db),
        vector_store={
            "provider": "qdrant",
            "config": {
                "collection_name": cfg.get("collection_name", "mem0_bench"),
                "path": str(qdrant_dir),
                "on_disk": True,
                "embedding_model_dims": int(cfg.get("embed_dims", 1024)),
            },
        },
        embedder={
            "provider": cfg.get("embed_provider", "openai"),
            "config": {
                "model": cfg["embed_model"],
                "api_key": cfg.get("embed_api_key", "ollama"),
                "openai_base_url": cfg["embed_base_url"],
                "embedding_dims": int(cfg.get("embed_dims", 1024)),
            },
        },
        llm={
            "provider": cfg.get("llm_provider", "openai"),
            "config": llm_cfg,
        },
    )
    memory = Memory(mem_cfg)
    if (
        "opencode.ai" in str(cfg.get("llm_base_url") or "").lower()
        and hasattr(memory, "llm")
        and hasattr(memory.llm, "client")
        and hasattr(memory.llm.client, "with_options")
    ):
        memory.llm.client = memory.llm.client.with_options(
            default_headers={
                "x-opencode-session": str(cfg.get("session_id") or "memory-bench-mem0"),
                "User-Agent": "memory-bench/1.0",
            }
        )
    return memory


def _read_entity_rows(memory: Any, user_id: str, top_k: int = 5000) -> list[dict[str, Any]]:
    try:
        listed = memory.entity_store.list(filters={"user_id": user_id}, top_k=top_k)
    except Exception:
        return []
    rows = listed[0] if isinstance(listed, (list, tuple)) and listed and isinstance(listed[0], list) else listed
    out: list[dict[str, Any]] = []
    for row in rows or []:
        payload = getattr(row, "payload", None) or {}
        name = str(payload.get("data") or "").strip()
        if not name:
            continue
        linked = [str(mid) for mid in (payload.get("linked_memory_ids") or []) if mid]
        out.append({
            "id": str(getattr(row, "id", "") or ""),
            "name": name,
            "entity_type": str(payload.get("entity_type") or "").strip(),
            "linked_memory_ids": linked,
        })
    return out


def _close_memory(memory: Any) -> None:
    if memory is None:
        return
    try:
        memory.close()
    except Exception:
        pass
    try:
        vs = getattr(memory, "vector_store", None)
        client = getattr(vs, "client", None)
        if client is not None and hasattr(client, "close"):
            client.close()
    except Exception:
        pass
    try:
        es = getattr(memory, "_entity_store", None)
        es_client = getattr(es, "client", None)
        if es_client is not None and hasattr(es_client, "close"):
            es_client.close()
    except Exception:
        pass


def main() -> int:
    proto_out = sys.stdout
    # Redirect any stray stdout from third-party libraries to stderr during worker setup & calls.
    with redirect_stdout(sys.stderr):
        init_line = sys.stdin.readline()
        if not init_line:
            return 0
        init_req = json.loads(init_line)
        cfg = init_req["config"]
        memory = None
        try:
            memory = _build_memory(cfg)
            proto_out.write(json.dumps({"ok": True, "ready": True}, ensure_ascii=False) + "\n")
            proto_out.flush()

            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                req = json.loads(line)
                cmd = req.get("cmd")
                try:
                    if cmd == "ping":
                        res: Any = {"pong": True}
                    elif cmd == "memorize_session":
                        res = memory.add(
                            req["messages"],
                            user_id=req["user_id"],
                            metadata=req.get("metadata") or None,
                            infer=bool(req.get("infer", True)),
                        )
                    elif cmd == "get_all":
                        res = memory.get_all(
                            filters={"user_id": req["user_id"]},
                            top_k=int(req.get("top_k", 5000)),
                        )
                        if isinstance(res, dict):
                            res["entities"] = _read_entity_rows(
                                memory,
                                req["user_id"],
                                top_k=int(req.get("entity_limit", 5000)),
                            )
                    elif cmd == "search":
                        res = memory.search(
                            query=req["query"],
                            filters={"user_id": req["user_id"]},
                            top_k=int(req.get("top_k", 20)),
                            threshold=float(req.get("threshold", 0.1)),
                            rerank=bool(req.get("rerank", False)),
                        )
                    elif cmd == "close":
                        _close_memory(memory)
                        memory = None
                        proto_out.write(json.dumps({"ok": True, "closed": True}, ensure_ascii=False) + "\n")
                        proto_out.flush()
                        return 0
                    else:
                        raise ValueError(f"Unknown worker command: {cmd!r}")
                    proto_out.write(json.dumps({"ok": True, "result": res}, ensure_ascii=False) + "\n")
                    proto_out.flush()
                except Exception as exc:
                    proto_out.write(
                        json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False) + "\n"
                    )
                    proto_out.flush()
        except Exception as exc:
            proto_out.write(
                json.dumps({"ok": False, "error": f"WorkerInitError: {type(exc).__name__}: {exc}"}, ensure_ascii=False)
                + "\n"
            )
            proto_out.flush()
            return 1
        finally:
            _close_memory(memory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
