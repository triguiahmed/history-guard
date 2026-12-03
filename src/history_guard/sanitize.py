"""Repair LangChain message histories so Anthropic and Bedrock accept them.

Every function here is pure: inputs are never mutated, and a history that is
already valid comes back as the same list, with no repairs.

The passes run in a fixed order, because later passes rely on earlier ones:

1. fold inline system messages into the system prompt
2. remove unparseable tool calls that the provider serializers disagree on
3. pair every tool call with exactly one tool result, directly after it
4. remove blank text and drop messages left empty
5. make sure the conversation opens with a user turn
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    InvalidToolCall,
    SystemMessage,
    ToolMessage,
)

from ._types import Repair, RepairKind, SanitizeResult
from .config import DEFAULT_CONFIG, GuardConfig

__all__ = ["SYNTHETIC_MARKER", "find_violations", "sanitize_conversation", "sanitize_messages"]

SYNTHETIC_MARKER = "history_guard"
"""Key set in ``response_metadata`` of every message this library creates."""

_TOOL_USE_BLOCK_TYPES = frozenset({"tool_use", "tool_call"})

_Item = tuple[int, AnyMessage]
"""(index in the caller's list, message)."""


# --------------------------------------------------------------------------- public API


def sanitize_conversation(
    messages: Sequence[AnyMessage],
    *,
    system_message: SystemMessage | None = None,
    config: GuardConfig = DEFAULT_CONFIG,
) -> SanitizeResult:
    """Repair a conversation whose system prompt is held separately.

    This is the shape ``create_agent`` uses: ``ModelRequest.messages`` excludes
    the system prompt, which lives in ``ModelRequest.system_message``.
    """
    items: list[_Item] = list(enumerate(messages))
    repairs: list[Repair] = []

    system = system_message
    if config.inline_system == "fold":
        items, system = _fold_inline_system(items, system, repairs)
    items, retired = _strip_invalid_tool_calls(items, config, repairs)
    items = _pair_tool_results(items, retired, config, repairs)
    items = _drop_blank_content(items, repairs)
    items = _ensure_leading_user(items, config, repairs)

    if not repairs:
        return SanitizeResult(list(messages), system_message, ())
    repairs.sort(key=lambda r: r.index)
    return SanitizeResult([m for _, m in items], system, tuple(repairs))


def sanitize_messages(
    messages: Sequence[AnyMessage], *, config: GuardConfig = DEFAULT_CONFIG
) -> SanitizeResult:
    """Repair a plain message list, as passed to ``chat_model.invoke(messages)``.

    Leading ``SystemMessage``s are treated as the system prompt and stay at the
    front of ``result.messages``. Repair indices refer to ``messages``.
    """
    lead = 0
    while lead < len(messages) and isinstance(messages[lead], SystemMessage):
        lead += 1
    head = list(messages[:lead])
    base = cast("SystemMessage", head.pop()) if head else None

    inner = sanitize_conversation(messages[lead:], system_message=base, config=config)
    if not inner.changed:
        return SanitizeResult(list(messages), base, ())

    repairs = tuple(Repair(r.kind, r.index + lead, r.detail, r.tool_call_id) for r in inner.repairs)
    system = [inner.system_message] if inner.system_message is not None else []
    return SanitizeResult([*head, *system, *inner.messages], inner.system_message, repairs)


def find_violations(
    messages: Sequence[AnyMessage], *, config: GuardConfig = DEFAULT_CONFIG
) -> tuple[Repair, ...]:
    """Return what ``sanitize_messages`` would change, without changing anything.

    Validation is defined as a dry run of repair, so the two can never disagree.
    """
    return sanitize_messages(messages, config=config).repairs


# --------------------------------------------------------------------------- passes


def _fold_inline_system(
    items: list[_Item], system: SystemMessage | None, repairs: list[Repair]
) -> tuple[list[_Item], SystemMessage | None]:
    kept: list[_Item] = []
    inline: list[SystemMessage] = []
    for idx, msg in items:
        if isinstance(msg, SystemMessage):
            inline.append(msg)
            repairs.append(
                Repair(RepairKind.INLINE_SYSTEM_MESSAGE, idx, "moved into the system prompt")
            )
        else:
            kept.append((idx, msg))
    if not inline:
        return items, system
    return kept, _merge_system(system, inline)


def _strip_invalid_tool_calls(
    items: list[_Item], config: GuardConfig, repairs: list[Repair]
) -> tuple[list[_Item], set[str]]:
    """Remove unparseable tool calls that the two serializers disagree about.

    An invalid tool call that is *also* a ``tool_use`` content block (how
    Anthropic and Bedrock responses carry it) is sent by both serializers, so
    it is paired like any other call. One that exists only in
    ``invalid_tool_calls`` (e.g. from another provider, via a fallback model)
    is sent as ``tool_use`` by langchain-anthropic but dropped by langchain-aws.
    No tool result is valid for both, and ``create_agent`` adds one anyway, so
    the call is removed, noted in text, and any result for it is retired.

    Returns the kept items and the retired call ids.
    """
    out: list[_Item] = []
    retired: set[str] = set()
    for idx, msg in items:
        if not (isinstance(msg, AIMessage) and msg.invalid_tool_calls):
            out.append((idx, msg))
            continue
        sent_by_both = {ref for ref, _ in _tool_call_refs(msg)}
        keep: list[InvalidToolCall] = []
        drop: list[InvalidToolCall] = []
        for call in msg.invalid_tool_calls:
            (keep if call.get("id") in sent_by_both else drop).append(call)
        if not drop:
            out.append((idx, msg))
            continue

        notes = []
        for call in drop:
            name = call.get("name") or "unknown"
            if call_id := call.get("id"):
                retired.add(call_id)
            notes.append(config.invalid_tool_call_note.format(name=name))
            repairs.append(
                Repair(
                    RepairKind.INVALID_TOOL_CALL,
                    idx,
                    f"removed unparseable call to {name!r} (and any result for it)",
                    call.get("id"),
                )
            )
        content = _append_text(msg.content, "\n".join(notes))
        out.append((idx, msg.model_copy(update={"content": content, "invalid_tool_calls": keep})))
    return out, retired


def _pair_tool_results(
    items: list[_Item], retired: set[str], config: GuardConfig, repairs: list[Repair]
) -> list[_Item]:
    # Results for retired (removed invalid) calls go silently: that repair is
    # already reported. Otherwise index the first result per call id; later
    # copies are duplicates.
    items = [
        (idx, msg)
        for idx, msg in items
        if not (isinstance(msg, ToolMessage) and msg.tool_call_id in retired)
    ]
    first_result: dict[str, int] = {}
    for pos, (idx, msg) in enumerate(items):
        if not isinstance(msg, ToolMessage):
            continue
        if msg.tool_call_id in first_result:
            repairs.append(
                Repair(
                    RepairKind.DUPLICATE_TOOL_RESULT,
                    idx,
                    "dropped a second result for the same tool call",
                    msg.tool_call_id,
                )
            )
        else:
            first_result[msg.tool_call_id] = pos

    # non_tool_before[p] = number of non-tool messages in items[:p]
    non_tool_before = [0]
    for _, msg in items:
        non_tool_before.append(non_tool_before[-1] + (not isinstance(msg, ToolMessage)))

    def separated(call_pos: int, result_pos: int) -> bool:
        if result_pos < call_pos:
            return True
        return non_tool_before[result_pos] - non_tool_before[call_pos + 1] > 0

    consumed: set[str] = set()
    out: list[_Item] = []
    for pos, (idx, msg) in enumerate(items):
        if isinstance(msg, ToolMessage):
            continue  # re-emitted after the call it answers, or dropped
        out.append((idx, msg))
        if not isinstance(msg, AIMessage):
            continue

        found: list[int] = []
        synthetic: list[ToolMessage] = []
        for call_id, name in _tool_call_refs(msg):
            result_pos = first_result.get(call_id)
            if result_pos is not None and call_id not in consumed:
                consumed.add(call_id)
                found.append(result_pos)
                if separated(pos, result_pos):
                    repairs.append(
                        Repair(
                            RepairKind.MISPLACED_TOOL_RESULT,
                            items[result_pos][0],
                            "moved directly after the tool call it answers",
                            call_id,
                        )
                    )
            else:
                synthetic.append(_synthetic_result(call_id, name, config))
                repairs.append(
                    Repair(
                        RepairKind.DANGLING_TOOL_CALL,
                        idx,
                        f"added an error result for unanswered call to {name!r}",
                        call_id,
                    )
                )
        out.extend(items[p] for p in sorted(found))
        out.extend((idx, tool_msg) for tool_msg in synthetic)

    for call_id, pos in first_result.items():
        if call_id not in consumed:
            repairs.append(
                Repair(
                    RepairKind.ORPHAN_TOOL_RESULT,
                    items[pos][0],
                    "dropped a result whose tool call is not in the history",
                    call_id,
                )
            )
    return out


def _drop_blank_content(items: list[_Item], repairs: list[Repair]) -> list[_Item]:
    out: list[_Item] = []
    for idx, msg in items:
        if isinstance(msg, SystemMessage):
            out.append((idx, msg))
            continue
        # An assistant message with literally no content ("" or []) is common:
        # Claude returns one when it has nothing to add. Both serializers already
        # handle it (Anthropic drops it, Bedrock sends a placeholder), so leave it
        # alone instead of reporting a repair on every such turn.
        if isinstance(msg, AIMessage) and not msg.content:
            out.append((idx, msg))
            continue

        content, removed = _strip_blank_text(msg.content)
        droppable = not isinstance(msg, ToolMessage) and not (
            isinstance(msg, AIMessage) and _tool_call_refs(msg)
        )
        if droppable and not content:
            repairs.append(
                Repair(RepairKind.EMPTY_MESSAGE, idx, f"dropped empty {msg.type} message")
            )
            continue
        if removed:
            repairs.append(Repair(RepairKind.BLANK_TEXT_BLOCK, idx, "removed blank text"))
            msg = msg.model_copy(update={"content": content})
        out.append((idx, msg))
    return out


def _ensure_leading_user(
    items: list[_Item], config: GuardConfig, repairs: list[Repair]
) -> list[_Item]:
    for pos, (idx, msg) in enumerate(items):
        if isinstance(msg, SystemMessage):
            continue
        if _is_user(msg):
            return items
        repairs.append(
            Repair(RepairKind.LEADING_NON_USER, idx, f"history started with a {msg.type} message")
        )
        placeholder = HumanMessage(
            config.leading_user_placeholder, response_metadata={SYNTHETIC_MARKER: "placeholder"}
        )
        return [*items[:pos], (idx, placeholder), *items[pos:]]
    return items


# --------------------------------------------------------------------------- helpers


def _tool_call_refs(msg: AIMessage) -> list[tuple[str, str]]:
    """(id, name) of every tool call the provider will see, in order, de-duplicated.

    Both serializers emit ``tool_use`` blocks from ``content`` as well as from
    ``tool_calls``, so both sources count.
    """
    refs: dict[str, str] = {}
    for call in msg.tool_calls:
        if call_id := call.get("id"):
            refs.setdefault(call_id, call["name"])
    if isinstance(msg.content, list):
        for block in msg.content:
            if (
                isinstance(block, dict)
                and block.get("type") in _TOOL_USE_BLOCK_TYPES
                and block.get("id")
            ):
                refs.setdefault(block["id"], block.get("name") or "unknown")
    return list(refs.items())


def _synthetic_result(call_id: str, name: str, config: GuardConfig) -> ToolMessage:
    return ToolMessage(
        content=config.interrupted_tool_result,
        tool_call_id=call_id,
        name=name,
        status="error",
        response_metadata={SYNTHETIC_MARKER: "synthetic_tool_result"},
    )


def _is_user(msg: BaseMessage) -> bool:
    return isinstance(msg, HumanMessage) or (isinstance(msg, ChatMessage) and msg.role == "user")


def _is_blank_text_block(block: Any) -> bool:
    if isinstance(block, str):
        return not block.strip()
    return (
        isinstance(block, dict)
        and block.get("type") == "text"
        and not str(block.get("text", "")).strip()
    )


def _strip_blank_text(content: str | list[Any]) -> tuple[str | list[Any], bool]:
    if isinstance(content, str):
        if content and not content.strip():
            return "", True
        return content, False
    kept = [b for b in content if not _is_blank_text_block(b)]
    return kept, len(kept) != len(content)


def _as_blocks(content: str | list[Any]) -> list[Any]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return [{"type": "text", "text": b} if isinstance(b, str) else b for b in content]


def _append_text(content: str | list[Any], text: str) -> str | list[Any]:
    if isinstance(content, str):
        return f"{content}\n\n{text}" if content.strip() else text
    return [*content, {"type": "text", "text": text}]


def _merge_system(base: SystemMessage | None, inline: list[SystemMessage]) -> SystemMessage:
    parts = [base, *inline] if base is not None else inline
    if all(isinstance(p.content, str) for p in parts):
        text = "\n\n".join(str(p.content) for p in parts if str(p.content).strip())
        merged: str | list[Any] = text
    else:
        merged = [block for p in parts for block in _as_blocks(p.content)]
    if base is None:
        return SystemMessage(content=merged)
    return base.model_copy(update={"content": merged})
