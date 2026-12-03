from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from langchain_core.messages import AnyMessage, SystemMessage


class RepairKind(str, Enum):
    """The class of protocol violation a repair addressed."""

    DANGLING_TOOL_CALL = "dangling_tool_call"
    """An assistant tool call had no tool result; a synthetic error result was added."""

    ORPHAN_TOOL_RESULT = "orphan_tool_result"
    """A tool result referenced no tool call in the history; it was dropped."""

    DUPLICATE_TOOL_RESULT = "duplicate_tool_result"
    """A second tool result for the same call id was dropped (the first one is kept)."""

    MISPLACED_TOOL_RESULT = "misplaced_tool_result"
    """A tool result was separated from its call by other messages; it was moved back."""

    INVALID_TOOL_CALL = "invalid_tool_call"
    """An unparseable tool call was removed from the assistant message and noted in text."""

    BLANK_TEXT_BLOCK = "blank_text_block"
    """Empty or whitespace-only text was removed from a message."""

    EMPTY_MESSAGE = "empty_message"
    """A message left with no content was dropped."""

    INLINE_SYSTEM_MESSAGE = "inline_system_message"
    """A system message inside the conversation was folded into the system prompt."""

    LEADING_NON_USER = "leading_non_user"
    """The conversation did not start with a user turn; a placeholder user turn was added."""


@dataclass(frozen=True, slots=True)
class Repair:
    """One change made to a message history.

    ``index`` is the position, in the list the caller passed in, of the message
    the repair concerns. For a synthetic tool result it is the index of the
    assistant message whose call went unanswered.
    """

    kind: RepairKind
    index: int
    detail: str
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class SanitizeResult:
    """The repaired history, the (possibly updated) system message and what changed."""

    messages: list[AnyMessage]
    system_message: SystemMessage | None
    repairs: tuple[Repair, ...] = field(default_factory=tuple)

    @property
    def changed(self) -> bool:
        return bool(self.repairs)

    def summary(self) -> str:
        counts = Counter(r.kind.value for r in self.repairs)
        return ", ".join(f"{kind}={n}" for kind, n in sorted(counts.items()))


class ProtocolViolationError(ValueError):
    """Raised in ``strict`` mode when a history would be rejected by the provider."""

    def __init__(self, repairs: tuple[Repair, ...]) -> None:
        self.repairs = repairs
        lines = "\n".join(f"  - [{r.kind.value}] messages[{r.index}]: {r.detail}" for r in repairs)
        super().__init__(f"Message history violates the provider protocol:\n{lines}")


InlineSystemPolicy = Literal["fold", "keep"]
