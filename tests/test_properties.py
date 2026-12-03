"""Property tests: any history, however broken, comes out valid for both providers.

Hypothesis builds random histories from realistic fragments: parallel tool
calls, tool results referencing real and unknown ids, duplicates, unparseable
calls, blank text, inline system messages and assistant-first openings.
"""

from __future__ import annotations

from typing import Any

from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from history_guard import sanitize_messages

from ._fakes import tool_call
from ._wire import PROVIDERS, wire_errors

TEXTS = ["hello", "", "   ", "\n"]


@st.composite
def histories(draw: st.DrawFn) -> list[AnyMessage]:
    messages: list[AnyMessage] = []
    if draw(st.booleans()):
        messages.append(SystemMessage("You are helpful."))
    known_ids: list[str] = ["never_called"]
    for turn in range(draw(st.integers(1, 10))):
        kind = draw(st.sampled_from(["human", "ai", "tool", "tool", "system"]))
        if kind == "human":
            if draw(st.booleans()):
                messages.append(HumanMessage(draw(st.sampled_from(TEXTS))))
            else:
                blocks = [
                    {"type": "text", "text": draw(st.sampled_from(TEXTS))}
                    for _ in range(draw(st.integers(0, 2)))
                ]
                messages.append(HumanMessage(blocks))  # type: ignore[arg-type]
        elif kind == "ai":
            ids = [f"t{turn}_{k}" for k in range(draw(st.integers(0, 3)))]
            known_ids.extend(ids)
            in_blocks = draw(st.booleans())
            content: Any = draw(st.sampled_from(TEXTS))
            if in_blocks:
                content = [{"type": "text", "text": content}] + [
                    {"type": "tool_use", "id": i, "name": "f", "input": {}} for i in ids
                ]
            invalid = []
            if draw(st.integers(0, 4)) == 0:
                invalid = [
                    {
                        "name": "f",
                        "args": "{",
                        "id": f"bad{turn}",
                        "error": "json",
                        "type": "invalid_tool_call",
                    }
                ]
            messages.append(
                AIMessage(
                    content=content,
                    tool_calls=[tool_call("f", i) for i in ids],
                    invalid_tool_calls=invalid,
                )
            )
        elif kind == "tool":
            ref = draw(st.sampled_from(known_ids))
            messages.append(ToolMessage(draw(st.sampled_from(["ok", ""])), tool_call_id=ref))
        else:
            messages.append(SystemMessage("Inline note."))
    return messages


def _has_conversation(messages: list[AnyMessage]) -> bool:
    return any(not isinstance(m, SystemMessage) for m in messages)


SETTINGS = settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@SETTINGS
@given(histories())
def test_output_is_accepted_by_both_providers(messages: list[AnyMessage]) -> None:
    result = sanitize_messages(messages)
    assume(_has_conversation(result.messages))
    for provider in PROVIDERS:
        assert wire_errors(result.messages, provider) == [], provider


@SETTINGS
@given(histories())
def test_repair_is_idempotent(messages: list[AnyMessage]) -> None:
    once = sanitize_messages(messages)
    twice = sanitize_messages(once.messages)
    assert not twice.changed, twice.repairs
    assert twice.messages == once.messages


@SETTINGS
@given(histories())
def test_user_text_is_never_lost(messages: list[AnyMessage]) -> None:
    def user_texts(ms: list[AnyMessage]) -> list[str]:
        return [
            " ".join(m.text.split()) for m in ms if isinstance(m, HumanMessage) and m.text.strip()
        ]

    out = sanitize_messages(messages).messages
    assert set(user_texts(messages)) <= set(user_texts(out))


@st.composite
def well_formed_histories(draw: st.DrawFn) -> list[AnyMessage]:
    """Histories a correct agent loop produces: user, then calls + all results, ..."""
    messages: list[AnyMessage] = [SystemMessage("You are helpful.")]
    for turn in range(draw(st.integers(1, 6))):
        messages.append(HumanMessage(f"question {turn}"))
        for step in range(draw(st.integers(0, 3))):
            ids = [f"t{turn}_{step}_{k}" for k in range(draw(st.integers(1, 3)))]
            messages.append(
                AIMessage(
                    draw(st.sampled_from(["", "Let me check."])),
                    tool_calls=[tool_call("f", i) for i in ids],
                )
            )
            messages.extend(ToolMessage(f"result {i}", tool_call_id=i) for i in ids)
        messages.append(AIMessage(draw(st.sampled_from(["", "Here you go."]))))
    return messages


@SETTINGS
@given(well_formed_histories())
def test_well_formed_history_is_never_touched(messages: list[AnyMessage]) -> None:
    for provider in PROVIDERS:
        assert wire_errors(messages, provider) == []
    result = sanitize_messages(messages)
    assert not result.changed, result.repairs
    assert result.messages == messages
