"""Memory framework adapters for Companion Memory Benchmark replay and probe evaluation."""

from .base import (
    FullHistoryAdapter,
    MemoryAdapter,
    MemorizeReport,
    NoMemoryAdapter,
    OracleAdapter,
    ProbePayload,
    RetrieveResult,
    RetrievedChunk,
    flatten_messages_for_text,
)
from .env import load_repo_dotenv, parse_dotenv_file, resolve_deepseek_api_key
from .hindsight import (
    HindsightAdapter,
    HindsightConfig,
    resolve_hindsight_command,
    session_to_hindsight_item,
)
from .memu import (
    MemUAdapter,
    MemUConfig,
    PiExecutor,
    ensure_ollama_model,
    load_memu_embed_env,
    session_to_memu_input,
)

__all__ = [
    "FullHistoryAdapter",
    "HindsightAdapter",
    "HindsightConfig",
    "MemUAdapter",
    "MemUConfig",
    "MemorizeReport",
    "MemoryAdapter",
    "NoMemoryAdapter",
    "OracleAdapter",
    "PiExecutor",
    "ProbePayload",
    "RetrieveResult",
    "RetrievedChunk",
    "ensure_ollama_model",
    "flatten_messages_for_text",
    "load_memu_embed_env",
    "load_repo_dotenv",
    "parse_dotenv_file",
    "resolve_deepseek_api_key",
    "resolve_hindsight_command",
    "session_to_hindsight_item",
    "session_to_memu_input",
]
