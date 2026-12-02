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
from .memu import MemUAdapter, session_to_memu_input

__all__ = [
    "FullHistoryAdapter",
    "MemUAdapter",
    "MemorizeReport",
    "MemoryAdapter",
    "NoMemoryAdapter",
    "OracleAdapter",
    "ProbePayload",
    "RetrieveResult",
    "RetrievedChunk",
    "flatten_messages_for_text",
    "session_to_memu_input",
]
