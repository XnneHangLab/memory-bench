"""Persistent JSON-line stdio worker driving native `memu-py` (`1.5.1`) `MemoryService`.

Runs inside an isolated Python 3.13 environment (`uv run --isolated --python 3.13 --with memu-py==1.5.1`)
so `memory_bench` stays on Python 3.12 without dependency conflicts.

Applies only the two minimal upstream compatibility shims needed for `memu-py==1.5.1` SQLite persistence
on modern SQLModel + Windows:
1. Override inherited `embedding: list[float] | None` with `Column(JSON, nullable=True)` (mirrors post-1.5.1 PR #401)
   so SQLModel does not fail with `ValueError: <class 'list'> has no matching SQLAlchemy type`.
2. Rename `sqlite_*` SQLite table names to `memu_*` so SQLite does not reject `sqlite_resources` as reserved.

All `memu-py` prompts, workflows (`memorize`, `retrieve` RAG pipeline with `route_intention=True`,
`sufficiency_check=True`, `category/item/resource` top_k=5), and memory types (`profile`, `event`) remain
100% unmodified out-of-the-box `memu-py==1.5.1` behavior.

Protocol:
  stdin:  one JSON object per line `{"cmd": "init"|"memorize_session"|"retrieve"|"list_stored"|"get_stats"|"close", ...}`
  stdout: one JSON object per line `{"ok": true, "result": ...}` or `{"ok": false, "error": ...}`
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


def _apply_worker_env(cfg: dict[str, Any]) -> None:
    storage_dir = Path(cfg["storage_dir"]).resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"
    existing_np = os.environ.get("NO_PROXY", "")
    merged_np = ",".join(
        dict.fromkeys([x.strip() for x in f"127.0.0.1,localhost,{existing_np}".split(",") if x.strip()])
    )
    os.environ["NO_PROXY"] = merged_np
    os.environ["no_proxy"] = merged_np
    # Clear dead ambient local proxy if requested so httpx/OpenAI SDK reach endpoints directly.
    if cfg.get("clear_proxy_env"):
        for pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ.pop(pk, None)


def _patch_memu_py_sqlite_compat() -> None:
    """Apply minimal SQLite schema compatibility fixes (PR #401 + non-reserved table names) for memu-py 1.5.1."""
    from sqlalchemy import JSON, MetaData, String, Text
    from sqlmodel import Column, DateTime, Field, SQLModel

    import memu.database.sqlite.models as m
    import memu.database.sqlite.schema as s
    import memu.database.sqlite.sqlite as sq
    from memu.database.models import MemoryCategory, MemoryItem, MemoryType, Resource

    class FixedSQLiteResourceModel(m.SQLiteBaseModelMixin, Resource):
        url: str = Field(sa_column=Column(String, nullable=False))
        modality: str = Field(sa_column=Column(String, nullable=False))
        local_path: str = Field(sa_column=Column(String, nullable=False))
        caption: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
        embedding: list[float] | None = Field(default=None, sa_column=Column(JSON, nullable=True))
        embedding_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))

    class FixedSQLiteMemoryItemModel(m.SQLiteBaseModelMixin, MemoryItem):
        resource_id: str | None = Field(sa_column=Column(String, nullable=True))
        memory_type: MemoryType = Field(sa_column=Column(String, nullable=False))
        summary: str = Field(sa_column=Column(Text, nullable=False))
        embedding: list[float] | None = Field(default=None, sa_column=Column(JSON, nullable=True))
        embedding_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
        happened_at: datetime.datetime | None = Field(default=None, sa_column=Column(DateTime, nullable=True))
        extra: dict[str, Any] = Field(default={}, sa_column=Column(JSON, nullable=True))

    class FixedSQLiteMemoryCategoryModel(m.SQLiteBaseModelMixin, MemoryCategory):
        name: str = Field(sa_column=Column(String, nullable=False, index=True))
        description: str = Field(sa_column=Column(Text, nullable=False))
        embedding: list[float] | None = Field(default=None, sa_column=Column(JSON, nullable=True))
        embedding_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
        summary: str | None = Field(default=None, sa_column=Column(Text, nullable=True))

    def fixed_get_sqlite_sqlalchemy_models(*, scope_model: type[Any] | None = None) -> s.SQLiteSQLAModels:
        scope = scope_model or m.BaseModel
        cached = s._MODEL_CACHE.get(scope)
        if cached:
            return cached

        metadata_obj = MetaData()
        resource_model = m.build_sqlite_table_model(
            scope,
            FixedSQLiteResourceModel,
            tablename="memu_resources",
            metadata=metadata_obj,
        )
        memory_category_model = m.build_sqlite_table_model(
            scope,
            FixedSQLiteMemoryCategoryModel,
            tablename="memu_memory_categories",
            metadata=metadata_obj,
        )
        memory_item_model = m.build_sqlite_table_model(
            scope,
            FixedSQLiteMemoryItemModel,
            tablename="memu_memory_items",
            metadata=metadata_obj,
        )
        category_item_model = m.build_sqlite_table_model(
            scope,
            m.SQLiteCategoryItemModel,
            tablename="memu_category_items",
            metadata=metadata_obj,
        )

        class SQLiteBase(SQLModel):
            __abstract__ = True
            metadata = metadata_obj

        models = s.SQLiteSQLAModels(
            Base=SQLiteBase,
            Resource=resource_model,
            MemoryCategory=memory_category_model,
            MemoryItem=memory_item_model,
            CategoryItem=category_item_model,
        )
        s._MODEL_CACHE[scope] = models
        return models

    for mod in (m, s):
        mod.SQLiteResourceModel = FixedSQLiteResourceModel  # type: ignore[attr-defined]
        mod.SQLiteMemoryItemModel = FixedSQLiteMemoryItemModel  # type: ignore[attr-defined]
        mod.SQLiteMemoryCategoryModel = FixedSQLiteMemoryCategoryModel  # type: ignore[attr-defined]
    s.get_sqlite_sqlalchemy_models = fixed_get_sqlite_sqlalchemy_models
    sq.get_sqlite_sqlalchemy_models = fixed_get_sqlite_sqlalchemy_models


def _patch_openai_sdk_client(cfg: dict[str, Any]) -> None:
    """Attach opencode headers, optional reasoning_effort, and direct httpx trust_env=False when needed."""
    import httpx
    from openai import AsyncOpenAI

    from memu.llm import openai_sdk as mod

    llm_base = str(cfg.get("llm_base_url") or "").lower()
    user_id = str(cfg.get("user_id") or "storytalk")
    reasoning_effort = cfg.get("llm_reasoning_effort")
    orig_init = mod.OpenAISDKClient.__init__
    orig_create_chat = None

    def patched_init(
        self: Any,
        *,
        base_url: str,
        api_key: str,
        chat_model: str,
        embed_model: str,
        embed_batch_size: int = 1,
    ) -> None:
        orig_init(
            self,
            base_url=base_url,
            api_key=api_key,
            chat_model=chat_model,
            embed_model=embed_model,
            embed_batch_size=embed_batch_size,
        )
        headers: dict[str, str] = {}
        if "opencode.ai" in base_url.lower() or "opencode.ai" in llm_base:
            headers["x-opencode-session"] = f"memory-bench-memu-py-{user_id}"
            headers["User-Agent"] = "memory-bench/1.0"
        http_client = httpx.AsyncClient(trust_env=False, timeout=180.0)
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            default_headers=headers or None,
            http_client=http_client,
            max_retries=4,
        )
        if reasoning_effort and "11434" not in base_url:
            orig_completions_create = self.client.chat.completions.create

            async def _create_with_effort(*args: Any, **kwargs: Any) -> Any:
                extra = dict(kwargs.get("extra_body") or {})
                extra.setdefault("reasoning_effort", reasoning_effort)
                kwargs["extra_body"] = extra
                return await orig_completions_create(*args, **kwargs)

            self.client.chat.completions.create = _create_with_effort  # type: ignore[method-assign]

    del orig_create_chat
    mod.OpenAISDKClient.__init__ = patched_init  # type: ignore[method-assign]


class _UsageStatsTracker:
    """Collect per-operation LLM & embedding call counts, tokens, and latency via MemoryService interceptors."""

    def __init__(self) -> None:
        self.phase: str = "init"
        self.by_phase: dict[str, dict[str, Any]] = {}

    def _bucket(self, phase: str) -> dict[str, Any]:
        return self.by_phase.setdefault(
            phase,
            {
                "chat_calls": 0,
                "embed_calls": 0,
                "chat_input_tokens": 0,
                "chat_output_tokens": 0,
                "chat_total_tokens": 0,
                "embed_input_tokens": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "llm_latency_ms": 0.0,
                "by_step": {},
            },
        )

    def on_after_llm(self, ctx: Any, req: Any, resp: Any, usage: Any) -> None:
        del resp
        b = self._bucket(self.phase)
        kind = getattr(req, "kind", None) or "chat"
        step_id = getattr(ctx, "step_id", None) or getattr(ctx, "operation", None) or "unknown"
        is_embed = kind == "embed"

        in_tok = int(getattr(usage, "input_tokens", None) or 0)
        out_tok = int(getattr(usage, "output_tokens", None) or 0)
        tot_tok = int(getattr(usage, "total_tokens", None) or (in_tok + out_tok))
        cached = int(getattr(usage, "cached_input_tokens", None) or 0)
        reasoning = int(getattr(usage, "reasoning_tokens", None) or 0)
        lat_ms = float(getattr(usage, "latency_ms", None) or 0.0)

        if is_embed:
            b["embed_calls"] += 1
            b["embed_input_tokens"] += in_tok
        else:
            b["chat_calls"] += 1
            b["chat_input_tokens"] += in_tok
            b["chat_output_tokens"] += out_tok
            b["chat_total_tokens"] += tot_tok
        b["input_tokens"] += in_tok
        b["output_tokens"] += out_tok
        b["cached_tokens"] += cached
        b["reasoning_tokens"] += reasoning
        b["total_tokens"] += tot_tok
        b["llm_latency_ms"] += lat_ms

        sb = b["by_step"].setdefault(
            f"{step_id}:{kind}",
            {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "latency_ms": 0.0},
        )
        sb["calls"] += 1
        sb["input_tokens"] += in_tok
        sb["output_tokens"] += out_tok
        sb["total_tokens"] += tot_tok
        sb["latency_ms"] += lat_ms


def _build_service(cfg: dict[str, Any], tracker: _UsageStatsTracker) -> Any:
    _apply_worker_env(cfg)
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != script_dir]

    _patch_memu_py_sqlite_compat()
    _patch_openai_sdk_client(cfg)

    from memu.app import MemoryService

    storage_dir = Path(cfg["storage_dir"]).resolve()
    db_path = storage_dir / "memu_py.sqlite3"
    resources_dir = storage_dir / "resources"
    resources_dir.mkdir(parents=True, exist_ok=True)

    llm_profiles = {
        "default": {
            "provider": "openai",
            "client_backend": "sdk",
            "base_url": str(cfg["llm_base_url"]).rstrip("/"),
            "api_key": str(cfg["llm_api_key"]),
            "chat_model": str(cfg["llm_model"]),
            "embed_model": str(cfg["embed_model"]),
            "embed_batch_size": int(cfg.get("embed_batch_size", 16)),
        },
        "embedding": {
            "provider": "openai",
            "client_backend": "sdk",
            "base_url": str(cfg["embed_base_url"]).rstrip("/"),
            "api_key": str(cfg.get("embed_api_key") or "ollama"),
            "chat_model": str(cfg["llm_model"]),
            "embed_model": str(cfg["embed_model"]),
            "embed_batch_size": int(cfg.get("embed_batch_size", 16)),
        },
    }

    retrieve_cfg: dict[str, Any] = {
        "method": str(cfg.get("retrieve_method") or "rag"),
        "route_intention": bool(cfg.get("route_intention", True)),
        "sufficiency_check": bool(cfg.get("sufficiency_check", True)),
        "category": {"enabled": True, "top_k": int(cfg.get("category_top_k", 5))},
        "item": {
            "enabled": True,
            "top_k": int(cfg.get("item_top_k", 5)),
            "ranking": str(cfg.get("item_ranking") or "similarity"),
        },
        "resource": {"enabled": True, "top_k": int(cfg.get("resource_top_k", 5))},
    }

    service = MemoryService(
        llm_profiles=llm_profiles,
        blob_config={"provider": "local", "resources_dir": str(resources_dir)},
        database_config={
            "metadata_store": {"provider": "sqlite", "dsn": f"sqlite:///{db_path.as_posix()}"},
            "vector_index": {"provider": "bruteforce"},
        },
        retrieve_config=retrieve_cfg,
    )
    service.database.load_existing()
    service.intercept_after_llm_call(tracker.on_after_llm, name="memu_py_bench_tracker")
    return service


async def _list_stored(service: Any, user_id: str) -> dict[str, Any]:
    where = {"user_id": user_id}
    cat_resp = await service.list_memory_categories(where=where)
    item_resp = await service.list_memory_items(where=where)
    resources_map = service.database.resource_repo.list_resources(where)
    res_url_by_id = {rid: Path(str(r.url)).stem for rid, r in resources_map.items()}

    categories_out = []
    for cat in cat_resp.get("categories") or []:
        summary = str(cat.get("summary") or "").strip()
        if not summary:
            continue
        categories_out.append({
            "id": cat.get("id"),
            "name": cat.get("name"),
            "description": cat.get("description") or "",
            "summary": summary,
        })

    items_by_res: dict[str, list[dict[str, Any]]] = {}
    for it in item_resp.get("items") or []:
        rid = str(it.get("resource_id") or "unknown")
        items_by_res.setdefault(rid, []).append({
            "id": it.get("id"),
            "memory_type": it.get("memory_type"),
            "summary": str(it.get("summary") or "").strip(),
            "resource_name": res_url_by_id.get(rid, rid),
        })

    return {
        "categories": categories_out,
        "items_by_resource": items_by_res,
        "total_items": len(item_resp.get("items") or []),
        "total_resources": len(resources_map),
    }


def main() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    real_stdout = sys.stdout
    service = None
    tracker = _UsageStatsTracker()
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
                        service = _build_service(req["config"], tracker)
                    reply({"ok": True, "result": {"ready": True}})
                elif cmd == "memorize_session":
                    if service is None:
                        raise RuntimeError("Worker not initialized")
                    tracker.phase = "memorize"
                    with redirect_stdout(sys.stderr):
                        res = loop.run_until_complete(
                            service.memorize(
                                resource_url=str(req["resource_url"]),
                                modality="conversation",
                                user={"user_id": str(req["user_id"])},
                            )
                        )
                    reply({
                        "ok": True,
                        "result": {
                            "items_count": len(res.get("items") or []),
                            "categories_count": sum(1 for c in (res.get("categories") or []) if c.get("summary")),
                            "stats": tracker.by_phase.get("memorize", {}),
                        },
                    })
                elif cmd == "retrieve":
                    if service is None:
                        raise RuntimeError("Worker not initialized")
                    tracker.phase = str(req.get("phase") or "retrieve")
                    with redirect_stdout(sys.stderr):
                        res = loop.run_until_complete(
                            service.retrieve(
                                queries=[{"role": "user", "content": {"text": str(req["query"])}}],
                                where={"user_id": str(req["user_id"])},
                            )
                        )
                    reply({"ok": True, "result": res})
                elif cmd == "list_stored":
                    if service is None:
                        raise RuntimeError("Worker not initialized")
                    with redirect_stdout(sys.stderr):
                        res = loop.run_until_complete(_list_stored(service, str(req["user_id"])))
                    reply({"ok": True, "result": res})
                elif cmd == "get_stats":
                    reply({"ok": True, "result": tracker.by_phase})
                elif cmd == "close":
                    with redirect_stdout(sys.stderr):
                        if service is not None:
                            try:
                                service.database.close()
                            except Exception:
                                pass
                    reply({"ok": True, "result": {"closed": True, "stats": tracker.by_phase}})
                    break
                else:
                    raise ValueError(f"Unknown command: {cmd!r}")
            except Exception as exc:
                reply({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        with redirect_stdout(sys.stderr):
            try:
                if service is not None:
                    service.database.close()
            except Exception:
                pass
            try:
                loop.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
