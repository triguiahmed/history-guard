"""Keep LangChain / LangGraph message histories inside the Anthropic and Bedrock protocol."""

from ._types import ProtocolViolationError, Repair, RepairKind, SanitizeResult
from .config import DEFAULT_CONFIG, GuardConfig
from .middleware import GuardMode, HistoryGuardMiddleware
from .sanitize import SYNTHETIC_MARKER, find_violations, sanitize_conversation, sanitize_messages

__all__ = [
    "DEFAULT_CONFIG",
    "SYNTHETIC_MARKER",
    "GuardConfig",
    "GuardMode",
    "HistoryGuardMiddleware",
    "ProtocolViolationError",
    "Repair",
    "RepairKind",
    "SanitizeResult",
    "find_violations",
    "sanitize_conversation",
    "sanitize_messages",
]

__version__ = "0.1.0"
