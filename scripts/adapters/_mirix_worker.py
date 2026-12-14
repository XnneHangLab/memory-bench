"""Persistent JSON-line stdio worker driving native MIRIX (SQLite mode, zero Docker) in `C:\\lab\\MIRIX\\.venv`.

Runs an in-process FastAPI/Uvicorn server (`mirix.server.rest_api:app`) + `MirixClient`
on a single asyncio event loop so SQLite (`aiosqlite`) connections stay single-loop clean
and `engine.dispose()` closes file handles cleanly before epoch snapshots.

Protocol:
  stdin:  one JSON object per line `{"cmd": "ping"|"memorize_session"|"retrieve"|"list_components"|"close", ...}`
  stdout: one JSON object per line `{"ok": true, "result": ...}` or `{"ok": false, "error": ...}`
Any library prints/warnings are redirected to stderr so stdout stays strictly JSON-line clean.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _apply_worker_env(cfg: dict[str, Any]) -> None:
    storage_dir = Path(cfg["storage_dir"]).resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)
    images_dir = storage_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    tiktoken_dir = storage_dir / "tiktoken"
    tiktoken_dir.mkdir(parents=True, exist_ok=True)

    os.environ["MIRIX_DIR"] = str(storage_dir)
    os.environ["MIRIX_IMAGES_DIR"] = str(images_dir)
    os.environ["MEMGPT_CONFIG_PATH"] = str(storage_dir / "config")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(tiktoken_dir)

    # Force SQLite mode cleanly (never connect to ambient Postgres/PGlite/Redis/Neo4j).
    for pg_var in ("MIRIX_PG_URI", "MIRIX_PG_HOST", "MIRIX_PG_PORT", "MIRIX_PG_USER", "MIRIX_PG_PASSWORD", "MIRIX_PG_DB"):
        os.environ.pop(pg_var, None)
    os.environ["MIRIX_USE_PGLITE"] = "false"
    os.environ["MIRIX_REDIS_ENABLED"] = "false"
    os.environ["MIRIX_ENABLE_GRAPH_MEMORY"] = "false"
    os.environ["MIRIX_DISABLE_TRACING"] = "true"
    os.environ["MIRIX_LANGFUSE_ENABLED"] = "false"
    os.environ["MIRIX_LOG_TO_CONSOLE"] = "true"
    os.environ["MIRIX_LOG_LEVEL"] = "WARNING"

    llm_key = str(cfg.get("llm_api_key") or "").strip()
    llm_base = str(cfg.get("llm_base_url") or "").strip()
    if llm_key:
        os.environ["OPENAI_API_KEY"] = llm_key
    if llm_base:
        os.environ["OPENAI_API_BASE"] = llm_base

    embed_base = str(cfg.get("embed_base_url") or "").strip()
    if embed_base and str(cfg.get("embed_endpoint_type") or "").lower() == "ollama":
        os.environ["OLLAMA_BASE_URL"] = embed_base

    existing_np = os.environ.get("NO_PROXY", "")
    merged_np = ",".join(
        dict.fromkeys([x.strip() for x in f"127.0.0.1,localhost,{existing_np}".split(",") if x.strip()])
    )
    os.environ["NO_PROXY"] = merged_np
    os.environ["no_proxy"] = merged_np


def _read_stdin_line() -> str:
    return sys.stdin.readline()


async def _serve_and_loop(proto_out: Any, init_req: dict[str, Any]) -> int:
    cfg = init_req["config"]
    _apply_worker_env(cfg)

    # Prevent `scripts/adapters/mirix.py` in `sys.path[0]` from shadowing the `mirix` package.
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != script_dir]

    # Route all logging to stderr so stdout stays strictly JSON-line clean.
    for handler in list(logging.root.handlers):
        logging.root.removeHandler(handler)
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)

    storage_dir = Path(cfg["storage_dir"]).resolve()
    cfg_file = storage_dir / "config"
    if cfg_file.is_file():
        import configparser

        cp = configparser.ConfigParser()
        cp.read(cfg_file, encoding="utf-8")
        changed = False
        for sec in ("archival_storage", "recall_storage", "metadata_storage"):
            if cp.has_section(sec) and cp.get(sec, "path", fallback="") != str(storage_dir):
                cp.set(sec, "path", str(storage_dir))
                changed = True
        if changed:
            with cfg_file.open("w", encoding="utf-8") as fh:
                cp.write(fh)

    import mirix.constants as mirix_constants

    # `mirix.constants.MIRIX_DIR` defaults to `expanduser("~/.mirix")` at import time;
    # override before importing `mirix.config` / `mirix.server.server` so `sqlite.db` stays in `storage_dir`.
    mirix_constants.MIRIX_DIR = str(storage_dir)
    mirix_constants.MIRIX_DIR_TOOL_SANDBOX = str(storage_dir / "tool_sandbox_dir")

    import httpx
    import uvicorn
    from mirix.client import MirixClient
    from mirix.llm_api import openai_client as mirix_openai_client
    from mirix.observability.context import current_conversation_session
    from mirix.schemas.client import Client as PydanticClient
    from mirix.schemas.organization import Organization as PydanticOrganization
    from mirix.security.api_keys import generate_api_key
    from mirix.server import rest_api
    from mirix.server import server as server_mod
    from mirix.services.client_manager import ClientManager
    from mirix.services.organization_manager import OrganizationManager

    resolved_sqlite = Path(getattr(server_mod, "sqlite_db_path", "")).resolve()
    if resolved_sqlite.parent != storage_dir:
        raise RuntimeError(f"MIRIX sqlite_db_path escaped storage_dir: {resolved_sqlite} not in {storage_dir}")

    llm_base = str(cfg.get("llm_base_url") or "").strip()
    user_id = str(cfg.get("user_id") or "storytalk")
    if "opencode.ai" in llm_base.lower():
        orig_prepare = mirix_openai_client.OpenAIClient._prepare_client_kwargs

        async def _patched_prepare(self: Any) -> dict[str, Any]:
            kwargs = await orig_prepare(self)
            headers = dict(kwargs.get("default_headers") or {})
            sess = current_conversation_session.get() or f"memory-bench-mirix-{user_id}"
            headers.setdefault("x-opencode-session", str(sess)[:64])
            headers.setdefault("User-Agent", "memory-bench/1.0")
            kwargs["default_headers"] = headers
            return kwargs

        mirix_openai_client.OpenAIClient._prepare_client_kwargs = _patched_prepare  # type: ignore[method-assign]

    if cfg.get("zh_bm25_patch"):
        import re as _re

        from mirix.services import (
            episodic_memory_manager as _ep_mod,
            knowledge_vault_manager as _kv_mod,
            resource_memory_manager as _res_mod,
            semantic_memory_manager as _sem_mod,
            topic_extraction as _te_mod,
        )

        _cjk_run_re = _re.compile(r"[\u4e00-\u9fff]+")
        _ascii_word_re = _re.compile(r"[a-z0-9]{2,}")

        def _zh_bm25_tokenize(_self: Any, text: str) -> list[str]:
            if not text:
                return []
            toks = _ascii_word_re.findall(text.lower())
            for run in _cjk_run_re.findall(text):
                if len(run) == 1:
                    toks.append(run)
                else:
                    toks.extend(run[i : i + 2] for i in range(len(run) - 1))
            return toks

        for _cls in (
            _ep_mod.EpisodicMemoryManager,
            _sem_mod.SemanticMemoryManager,
            _res_mod.ResourceMemoryManager,
            _kv_mod.KnowledgeVaultManager,
        ):
            _cls._preprocess_text_for_bm25 = _zh_bm25_tokenize  # type: ignore[method-assign]

        _lang_rule = (
            " CRITICAL LANGUAGE RULE: Emit `goal`, `key_objects`, and `operations` strictly in the "
            "primary language of the conversation (e.g. Simplified Chinese for Chinese conversations; "
            "keep code/technical identifiers intact). Never translate Chinese descriptions or motifs into English."
        )
        _te_mod.EXTRACTION_SYSTEM_PROMPT = _te_mod.EXTRACTION_SYSTEM_PROMPT + _lang_rule
        _te_mod.EXTRACTION_INSTRUCTION = (
            _te_mod.EXTRACTION_INSTRUCTION
            + "\nCRITICAL: Keep `goal`, `key_objects`, and `operations` in the conversation's primary language "
            "(do NOT translate Chinese phrases into English)."
        )
        _props = _te_mod.EXTRACTION_TOOL.get("parameters", {}).get("properties", {})
        for _field in ("goal", "operations", "key_objects"):
            if _field in _props and isinstance(_props[_field], dict):
                _props[_field]["description"] = str(_props[_field].get("description") or "") + _lang_rule

        logging.getLogger("mirix_worker").warning("Experimental MIRIX zh_bm25_patch ENABLED (CJK 2-gram + same-lang topic extraction)")

    port = _find_free_port("127.0.0.1")
    uv_cfg = uvicorn.Config(rest_api.app, host="127.0.0.1", port=port, log_level="warning")
    uv_srv = uvicorn.Server(uv_cfg)
    serve_task = asyncio.create_task(uv_srv.serve())
    client: MirixClient | None = None

    try:
        async with httpx.AsyncClient(trust_env=False, timeout=2.0) as health_client:
            for _ in range(360):
                if serve_task.done():
                    exc = serve_task.exception()
                    raise RuntimeError(f"MIRIX uvicorn exited early: {exc}")
                try:
                    resp = await health_client.get(f"http://127.0.0.1:{port}/health")
                    if resp.status_code == 200:
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.25)
            else:
                raise RuntimeError("MIRIX server did not become healthy within 90s")

        org_mgr = OrganizationManager()
        client_mgr = ClientManager()
        org_id = str(cfg.get("org_id") or "mirix-bench-org")
        client_id = str(cfg.get("client_id") or "mirix-bench-client")
        try:
            await org_mgr.get_organization_by_id(org_id)
        except Exception:
            await org_mgr.create_organization(PydanticOrganization(id=org_id, name=org_id))

        try:
            await client_mgr.get_client_by_id(client_id)
        except Exception:
            await client_mgr.create_client(
                PydanticClient(
                    id=client_id,
                    name=client_id,
                    organization_id=org_id,
                    write_scope="read_write",
                    read_scopes=["read_write"],
                )
            )
        raw_key = generate_api_key()
        await client_mgr.set_client_api_key(client_id, raw_key)

        client = await MirixClient.create(
            api_key=raw_key,
            base_url=f"http://127.0.0.1:{port}",
            client_id=client_id,
            org_id=org_id,
            write_scope="read_write",
            read_scopes=["read_write"],
            timeout=float(cfg.get("request_timeout_s") or 600.0),
        )

        agents = list(
            cfg.get("agents")
            or [
                {
                    "core_memory_agent": {
                        "blocks": [
                            {"label": "human", "value": ""},
                            {"label": "persona", "value": "I am a helpful assistant."},
                        ]
                    }
                },
                "resource_memory_agent",
                "semantic_memory_agent",
                "episodic_memory_agent",
                "procedural_memory_agent",
                "knowledge_vault_memory_agent",
            ]
        )
        llm_config: dict[str, Any] = {
            "model": str(cfg["llm_model"]),
            "model_endpoint_type": str(cfg.get("llm_endpoint_type") or "openai"),
            "model_endpoint": llm_base or "https://api.openai.com/v1",
            "api_key": str(cfg["llm_api_key"]),
            "context_window": int(cfg.get("llm_context_window") or 128000),
        }
        embed_config: dict[str, Any] = {
            "embedding_model": str(cfg["embed_model"]),
            "embedding_endpoint_type": str(cfg.get("embed_endpoint_type") or "ollama"),
            "embedding_endpoint": str(cfg["embed_base_url"]),
            "embedding_dim": int(cfg.get("embed_dims") or 1024),
        }
        if cfg.get("embed_api_key"):
            embed_config["api_key"] = str(cfg["embed_api_key"])

        meta_agent = await client.initialize_meta_agent(
            config={
                "llm_config": llm_config,
                "embedding_config": embed_config,
                "meta_agent_config": {"agents": agents},
            },
            update_agents=False,
        )

        proto_out.write(
            json.dumps(
                {
                    "ok": True,
                    "ready": True,
                    "meta_agent_id": meta_agent.id if meta_agent else None,
                    "port": port,
                    "sqlite_db_path": str(resolved_sqlite),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        proto_out.flush()

        while True:
            raw_line = await asyncio.to_thread(_read_stdin_line)
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            cmd = req.get("cmd")
            try:
                if cmd == "ping":
                    res: Any = {"pong": True, "sqlite_db_path": str(resolved_sqlite)}
                elif cmd == "memorize_session":
                    sess_id = req.get("session_id")
                    tok = current_conversation_session.set(str(sess_id) if sess_id else None)
                    try:
                        add_kwargs: dict[str, Any] = {
                            "user_id": str(req["user_id"]),
                            "messages": req["messages"],
                            "chaining": bool(req.get("chaining", True)),
                            "async_add": False,
                            "use_cache": False,
                        }
                        if sess_id:
                            add_kwargs["session_id"] = str(sess_id)
                        if req.get("occurred_at"):
                            add_kwargs["occurred_at"] = str(req["occurred_at"])
                        res = await client.add(**add_kwargs)
                    finally:
                        current_conversation_session.reset(tok)
                elif cmd == "retrieve":
                    sess_id = req.get("session_id")
                    tok = current_conversation_session.set(str(sess_id) if sess_id else None)
                    try:
                        ret_kwargs: dict[str, Any] = {
                            "user_id": str(req["user_id"]),
                            "messages": req["messages"],
                            "limit": int(req.get("limit", 10)),
                            "use_cache": False,
                        }
                        if sess_id:
                            ret_kwargs["session_id"] = str(sess_id)
                        res = await client.retrieve_with_conversation(**ret_kwargs)
                    finally:
                        current_conversation_session.reset(tok)
                elif cmd == "list_components":
                    res = await client.list_memory_components(
                        user_id=str(req["user_id"]),
                        memory_type=str(req.get("memory_type") or "all"),
                        limit=int(req.get("limit", 5000)),
                    )
                elif cmd == "close":
                    proto_out.write(json.dumps({"ok": True, "closed": True}, ensure_ascii=False) + "\n")
                    proto_out.flush()
                    return 0
                else:
                    raise ValueError(f"Unknown MIRIX worker command: {cmd!r}")

                proto_out.write(json.dumps({"ok": True, "result": res}, ensure_ascii=False) + "\n")
                proto_out.flush()
            except Exception as exc:
                proto_out.write(
                    json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False) + "\n"
                )
                proto_out.flush()
        return 0
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass
        uv_srv.should_exit = True
        try:
            await asyncio.wait_for(serve_task, timeout=10.0)
        except Exception:
            serve_task.cancel()
            try:
                await serve_task
            except BaseException:
                pass
        try:
            await server_mod.engine.dispose()
        except Exception:
            pass


def main() -> int:
    proto_out = sys.stdout
    with redirect_stdout(sys.stderr):
        init_line = sys.stdin.readline()
        if not init_line:
            return 0
        try:
            init_req = json.loads(init_line)
            return asyncio.run(_serve_and_loop(proto_out, init_req))
        except Exception as exc:
            proto_out.write(
                json.dumps({"ok": False, "error": f"WorkerInitError: {type(exc).__name__}: {exc}"}, ensure_ascii=False)
                + "\n"
            )
            proto_out.flush()
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
