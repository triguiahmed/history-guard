from __future__ import annotations

from dataclasses import dataclass

from ._types import InlineSystemPolicy


@dataclass(frozen=True, slots=True)
class GuardConfig:
    """Text and policies used when repairing a history.

    The defaults are written for the model, not for a human: synthetic content
    tells the model plainly what happened so it does not assume a tool ran.
    """

    interrupted_tool_result: str = (
        "Tool call was not executed: it was interrupted or cancelled before a result "
        "was recorded. Do not assume it ran."
    )
    """Content of the synthetic error result added for an unanswered tool call."""

    invalid_tool_call_note: str = (
        "[Tool call `{name}` was not executed: its arguments could not be parsed.]"
    )
    """Text appended to an assistant message whose tool call could not be parsed.
    ``{name}`` is replaced with the tool name."""

    leading_user_placeholder: str = "(Earlier conversation omitted.)"
    """Content of the user turn added when a history starts with an assistant turn."""

    inline_system: InlineSystemPolicy = "fold"
    """What to do with ``SystemMessage``s that appear after the first conversation turn.

    ``"fold"`` appends them to the system prompt so their instructions survive
    (both provider serializers otherwise drop them silently). ``"keep"`` leaves
    them in place, for models configured with ``mid_conversation_system_messages``.
    """


DEFAULT_CONFIG = GuardConfig()
