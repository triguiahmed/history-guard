"""Wire-level oracle for provider message rules.

Serializes LangChain messages with the *real* provider serializers from
``langchain-anthropic`` and ``langchain-aws`` and then checks the resulting
payload against the documented Messages API / Converse API rules.

This is the test oracle: the library under test never imports it. If the
serializers change behaviour in a future release, these checks, not our own
assumptions, decide whether a history would be rejected.
"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.messages import BaseMessage

Provider = Literal["anthropic", "bedrock"]
PROVIDERS: tuple[Provider, ...] = ("anthropic", "bedrock")


class ProviderBadRequest(Exception):
    """Stands in for the HTTP 400 / ValidationException a provider would return."""

    def __init__(self, provider: Provider, errors: list[str]) -> None:
        self.provider = provider
        self.errors = errors
        super().__init__(f"[{provider}] " + "; ".join(errors))


@dataclass
class _Block:
    kind: Literal["text", "tool_use", "tool_result", "other"]
    ref: str | None = None
    text: str | None = None


@dataclass
class _Msg:
    role: str
    blocks: list[_Block] = field(default_factory=list)


def _call_compat(fn: Any, messages: list[BaseMessage], **kwargs: Any) -> Any:
    # These are private functions whose keyword arguments vary across releases;
    # pass only the ones this installed version accepts.
    accepted = inspect.signature(fn).parameters
    return fn(messages, **{k: v for k, v in kwargs.items() if k in accepted})


def serialize(messages: list[BaseMessage], provider: Provider) -> list[dict[str, Any]]:
    """Return the ``messages`` array the provider SDK would send."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if provider == "anthropic":
            from langchain_anthropic.chat_models import _format_messages

            _, payload = _call_compat(_format_messages, messages, model="claude-sonnet-4-5")
            return payload  # type: ignore[no-any-return]
        from langchain_aws.chat_models.bedrock_converse import _messages_to_bedrock

        payload, _ = _call_compat(
            _messages_to_bedrock,
            messages,
            model_id="anthropic.claude-sonnet-4-5",
            provider="anthropic",
        )
        return payload  # type: ignore[no-any-return]


def _normalize(payload: list[dict[str, Any]], provider: Provider) -> list[_Msg]:
    out: list[_Msg] = []
    for raw in payload:
        msg = _Msg(role=raw["role"])
        content = raw["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for block in content:
            if provider == "anthropic":
                kind = block.get("type")
                if kind == "text":
                    msg.blocks.append(_Block("text", text=block.get("text", "")))
                elif kind == "tool_use":
                    msg.blocks.append(_Block("tool_use", ref=block["id"]))
                elif kind == "tool_result":
                    msg.blocks.append(_Block("tool_result", ref=block["tool_use_id"]))
                else:
                    msg.blocks.append(_Block("other"))
            else:
                if "text" in block:
                    msg.blocks.append(_Block("text", text=block["text"]))
                elif "toolUse" in block:
                    msg.blocks.append(_Block("tool_use", ref=block["toolUse"]["toolUseId"]))
                elif "toolResult" in block:
                    msg.blocks.append(_Block("tool_result", ref=block["toolResult"]["toolUseId"]))
                else:
                    msg.blocks.append(_Block("other"))
        out.append(msg)
    return out


def wire_errors(messages: list[BaseMessage], provider: Provider) -> list[str]:
    """Return every documented rule the serialized history breaks (empty = valid)."""
    try:
        payload = serialize(messages, provider)
    except ValueError as exc:  # the serializer itself refused the history
        return [f"serializer error: {exc}"]
    msgs = _normalize(payload, provider)
    errors: list[str] = []
    if not msgs:
        return ["conversation is empty"]
    if msgs[0].role != "user":
        errors.append("conversation must start with a user message")

    for i, m in enumerate(msgs):
        # Converse requires strict alternation; the Messages API combines
        # consecutive same-role turns itself.
        if provider == "bedrock" and i and msgs[i - 1].role == m.role:
            errors.append(f"messages.{i}: roles must alternate")
        # The Messages API exempts the optional final assistant message (prefill)
        # from the non-empty rule.
        prefill = i == len(msgs) - 1 and m.role == "assistant"
        if not m.blocks and not prefill:
            errors.append(f"messages.{i}: content must be non-empty")
        for b in m.blocks:
            if prefill and b.kind == "text" and b.text == "":
                continue
            if b.kind == "text" and not (b.text or "").strip():
                errors.append(f"messages.{i}: text content blocks must be non-whitespace")

        if m.role == "user":
            kinds = [b.kind for b in m.blocks]
            # Documented for the Messages API: tool_result blocks come FIRST.
            if provider == "anthropic" and "tool_result" in kinds:
                first_other = next((k for k, x in enumerate(kinds) if x != "tool_result"), None)
                last_result = max(k for k, x in enumerate(kinds) if x == "tool_result")
                if first_other is not None and first_other < last_result:
                    errors.append(f"messages.{i}: tool_result blocks must come first")
            prev_uses = (
                {b.ref for b in msgs[i - 1].blocks if b.kind == "tool_use"}
                if i and msgs[i - 1].role == "assistant"
                else set()
            )
            seen: set[str | None] = set()
            for b in m.blocks:
                if b.kind != "tool_result":
                    continue
                if b.ref in seen:
                    errors.append(f"messages.{i}: duplicate tool_result for {b.ref}")
                seen.add(b.ref)
                if b.ref not in prev_uses:
                    errors.append(f"messages.{i}: unexpected tool_use_id {b.ref} in tool_result")

        if m.role == "assistant":
            uses = [b.ref for b in m.blocks if b.kind == "tool_use"]
            if len(set(uses)) != len(uses):
                errors.append(f"messages.{i}: tool_use ids must be unique")
            if uses:
                nxt = msgs[i + 1] if i + 1 < len(msgs) else None
                answered = (
                    {b.ref for b in nxt.blocks if b.kind == "tool_result"}
                    if nxt is not None and nxt.role == "user"
                    else set()
                )
                missing = [u for u in uses if u not in answered]
                if missing:
                    errors.append(
                        f"messages.{i}: tool_use ids were found without tool_result "
                        f"blocks immediately after: {', '.join(map(str, missing))}"
                    )
    return errors


def assert_wire_valid(messages: list[BaseMessage]) -> None:
    for provider in PROVIDERS:
        errors = wire_errors(messages, provider)
        if errors:
            raise ProviderBadRequest(provider, errors)


def _anthropic_sends_invalid_tool_calls() -> bool:
    from langchain_core.messages import AIMessage, HumanMessage

    probe = AIMessage(
        "",
        invalid_tool_calls=[
            {"name": "f", "args": "{", "id": "probe", "error": "x", "type": "invalid_tool_call"}
        ],
    )
    return bool(wire_errors([HumanMessage("q"), probe, HumanMessage("q")], "anthropic"))


def _agent_patches_invalid_tool_calls() -> bool:
    import langchain.agents.factory as factory

    return hasattr(factory, "_patch_invalid_tool_calls")


# Version-dependent upstream behaviour. Newer langchain-anthropic sends invalid
# tool calls as tool_use blocks; newer langchain (1.4.x+) answers them itself.
ANTHROPIC_SENDS_INVALID_TOOL_CALLS = _anthropic_sends_invalid_tool_calls()
AGENT_PATCHES_INVALID_TOOL_CALLS = _agent_patches_invalid_tool_calls()
