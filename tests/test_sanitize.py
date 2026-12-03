"""One test per violation class.

Each case is checked three ways against the real provider serializers:
the history *is* rejected before repair (so the rule is not imaginary),
the expected repairs are reported, and the repaired history is accepted.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from history_guard import (
    SYNTHETIC_MARKER,
    GuardConfig,
    RepairKind,
    find_violations,
    sanitize_conversation,
    sanitize_messages,
)

from ._fakes import tool_call
from ._wire import ANTHROPIC_SENDS_INVALID_TOOL_CALLS, PROVIDERS, Provider, wire_errors

K = RepairKind


def ai_calls(*ids: str, content: str | list = "") -> AIMessage:
    return AIMessage(content=content, tool_calls=[tool_call("lookup", i) for i in ids])


INVALID = {
    "name": "lookup",
    "args": '{"q": "trunc',
    "id": "bad1",
    "error": "json",
    "type": "invalid_tool_call",
}


@dataclass
class Case:
    id: str
    messages: list[AnyMessage]
    kinds: list[RepairKind]
    rejected_by: tuple[Provider, ...]


CASES = [
    Case(
        "dangling_tool_call",
        [HumanMessage("delete it"), ai_calls("c1"), HumanMessage("never mind")],
        [K.DANGLING_TOOL_CALL],
        ("anthropic", "bedrock"),
    ),
    Case(
        "parallel_calls_one_unanswered",
        [HumanMessage("q"), ai_calls("c1", "c2"), ToolMessage("r1", tool_call_id="c1")],
        [K.DANGLING_TOOL_CALL],
        ("anthropic", "bedrock"),
    ),
    Case(
        "dangling_at_end_of_history",
        [HumanMessage("q"), ai_calls("c1")],
        [K.DANGLING_TOOL_CALL],
        ("anthropic", "bedrock"),
    ),
    Case(
        "orphan_tool_result_after_trim",
        [ToolMessage("r", tool_call_id="gone"), HumanMessage("q")],
        [K.ORPHAN_TOOL_RESULT],
        ("anthropic", "bedrock"),
    ),
    Case(
        "duplicate_tool_result",
        [
            HumanMessage("q"),
            ai_calls("c1"),
            ToolMessage("first", tool_call_id="c1"),
            ToolMessage("retry", tool_call_id="c1"),
        ],
        [K.DUPLICATE_TOOL_RESULT],
        ("anthropic", "bedrock"),
    ),
    Case(
        "user_message_between_call_and_result",
        [
            HumanMessage("q"),
            ai_calls("c1"),
            HumanMessage("also, hurry"),
            ToolMessage("r", tool_call_id="c1"),
        ],
        [K.MISPLACED_TOOL_RESULT],
        ("anthropic",),
    ),
    Case(
        "unparseable_tool_call_unanswered",
        [HumanMessage("q"), AIMessage("", invalid_tool_calls=[INVALID]), HumanMessage("and?")],
        [K.INVALID_TOOL_CALL],
        # Older langchain-anthropic did not send invalid calls at all.
        ("anthropic",) if ANTHROPIC_SENDS_INVALID_TOOL_CALLS else (),
    ),
    Case(
        # What create_agent produces: it answers invalid calls itself, which
        # Bedrock then rejects because it never sent the tool_use.
        "unparseable_tool_call_answered_by_create_agent",
        [
            HumanMessage("q"),
            AIMessage("", invalid_tool_calls=[INVALID]),
            ToolMessage("malformed", tool_call_id="bad1", status="error"),
            HumanMessage("and?"),
        ],
        [K.INVALID_TOOL_CALL],
        ("bedrock",),
    ),
    Case(
        "history_starts_with_assistant",
        [AIMessage("Summary of earlier turns."), HumanMessage("continue")],
        [K.LEADING_NON_USER],
        ("anthropic", "bedrock"),
    ),
    Case(
        "whitespace_only_assistant_text",
        [HumanMessage("q"), AIMessage("   "), HumanMessage("q2")],
        [K.EMPTY_MESSAGE],
        ("anthropic",),
    ),
    Case(
        "blank_block_in_user_message",
        [HumanMessage([{"type": "text", "text": "  "}]), AIMessage("ok"), HumanMessage("q")],
        [K.EMPTY_MESSAGE, K.LEADING_NON_USER],
        ("anthropic",),
    ),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_violation_is_real_then_repaired(case: Case) -> None:
    for provider in case.rejected_by:
        assert wire_errors(case.messages, provider), f"{provider} should reject the input"

    result = sanitize_messages(case.messages)

    assert sorted(r.kind for r in result.repairs) == sorted(case.kinds)
    for provider in PROVIDERS:
        assert wire_errors(result.messages, provider) == []


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_repair_is_idempotent(case: Case) -> None:
    once = sanitize_messages(case.messages)
    twice = sanitize_messages(once.messages)
    assert not twice.changed
    assert twice.messages == once.messages


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_input_is_not_mutated(case: Case) -> None:
    before = [m.model_copy(deep=True) for m in case.messages]
    sanitize_messages(case.messages)
    assert case.messages == before


def test_valid_history_is_returned_unchanged() -> None:
    messages: list[AnyMessage] = [
        SystemMessage("be brief"),
        HumanMessage("q"),
        ai_calls("c1", "c2"),
        ToolMessage("r1", tool_call_id="c1"),
        ToolMessage("r2", tool_call_id="c2"),
        AIMessage("done"),
    ]
    result = sanitize_messages(messages)
    assert not result.changed
    assert result.messages == messages
    assert find_violations(messages) == ()


def test_empty_assistant_message_is_left_to_the_serializer() -> None:
    # Claude often returns an empty end_turn; both serializers handle it already.
    messages: list[AnyMessage] = [HumanMessage("q"), AIMessage(""), HumanMessage("q2")]
    assert not sanitize_messages(messages).changed
    for provider in PROVIDERS:
        assert wire_errors(messages, provider) == []


def test_synthetic_result_is_marked_as_error() -> None:
    result = sanitize_messages([HumanMessage("q"), ai_calls("c1"), HumanMessage("x")])
    synthetic = result.messages[2]
    assert isinstance(synthetic, ToolMessage)
    assert synthetic.tool_call_id == "c1"
    assert synthetic.status == "error"
    assert synthetic.name == "lookup"
    assert synthetic.response_metadata[SYNTHETIC_MARKER] == "synthetic_tool_result"
    assert result.repairs[0].index == 1
    assert result.repairs[0].tool_call_id == "c1"


def test_misplaced_result_moves_back_and_keeps_user_message() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("q"),
        ai_calls("c1"),
        HumanMessage("also"),
        ToolMessage("r", tool_call_id="c1"),
    ]
    out = sanitize_messages(messages).messages
    assert [type(m).__name__ for m in out] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "HumanMessage",
    ]
    assert out[2].content == "r"
    assert out[3].content == "also"


def test_parallel_results_keep_their_original_order() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("q"),
        ai_calls("a", "b", "c"),
        ToolMessage("rc", tool_call_id="c"),
        ToolMessage("ra", tool_call_id="a"),
        HumanMessage("next"),
    ]
    out = sanitize_messages(messages).messages
    assert [m.content for m in out[2:5]] == ["rc", "ra", GuardConfig().interrupted_tool_result]


def test_first_duplicate_wins() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("q"),
        ai_calls("c1"),
        ToolMessage("first", tool_call_id="c1"),
        ToolMessage("second", tool_call_id="c1"),
    ]
    out = sanitize_messages(messages).messages
    assert [m.content for m in out if isinstance(m, ToolMessage)] == ["first"]


def test_tool_use_only_in_content_blocks_is_paired() -> None:
    # Anthropic responses carry tool_use as content blocks; both serializers send them.
    ai = AIMessage(content=[{"type": "tool_use", "id": "t9", "name": "lookup", "input": {}}])
    result = sanitize_messages([HumanMessage("q"), ai, HumanMessage("x")])
    assert [r.kind for r in result.repairs] == [K.DANGLING_TOOL_CALL]
    for provider in PROVIDERS:
        assert wire_errors(result.messages, provider) == []


def test_invalid_call_only_in_invalid_tool_calls_is_removed_and_noted() -> None:
    ai = AIMessage(
        "Let me check.",
        tool_calls=[tool_call("lookup", "ok")],
        invalid_tool_calls=[INVALID],
    )
    messages: list[AnyMessage] = [
        HumanMessage("q"),
        ai,
        ToolMessage("r", tool_call_id="ok"),
        ToolMessage("malformed", tool_call_id="bad1", status="error"),
    ]
    result = sanitize_messages(messages)

    assert [r.kind for r in result.repairs] == [K.INVALID_TOOL_CALL]
    fixed = result.messages[1]
    assert isinstance(fixed, AIMessage)
    assert fixed.invalid_tool_calls == []
    assert [tc["id"] for tc in fixed.tool_calls] == ["ok"]
    assert fixed.text.startswith("Let me check.")
    assert "could not be parsed" in fixed.text
    assert [m.tool_call_id for m in result.messages if isinstance(m, ToolMessage)] == ["ok"]
    for provider in PROVIDERS:
        assert wire_errors(result.messages, provider) == []


def test_invalid_call_also_in_content_blocks_is_paired_not_removed() -> None:
    # How a truncated (max_tokens) Anthropic/Bedrock response looks after
    # create_agent answered it: both serializers send it, so it is already valid.
    ai = AIMessage(
        content=[
            {"type": "text", "text": "Searching."},
            {"type": "tool_use", "id": "bad1", "name": "lookup", "input": {}},
        ],
        invalid_tool_calls=[INVALID],
    )
    answered: list[AnyMessage] = [
        HumanMessage("q"),
        ai,
        ToolMessage("malformed", tool_call_id="bad1", status="error"),
    ]
    assert not sanitize_messages(answered).changed

    unanswered: list[AnyMessage] = [HumanMessage("q"), ai, HumanMessage("again")]
    result = sanitize_messages(unanswered)
    assert [r.kind for r in result.repairs] == [K.DANGLING_TOOL_CALL]
    for provider in PROVIDERS:
        assert wire_errors(result.messages, provider) == []


class TestInlineSystemMessages:
    messages: list[AnyMessage] = [  # noqa: RUF012
        SystemMessage("You are terse."),
        HumanMessage("a"),
        AIMessage("b"),
        SystemMessage("The user is on the free plan."),
        HumanMessage("c"),
    ]

    def test_folded_into_system_prompt(self) -> None:
        # Both serializers silently drop this message; folding keeps its instruction.
        result = sanitize_messages(self.messages)
        assert [r.kind for r in result.repairs] == [K.INLINE_SYSTEM_MESSAGE]
        assert result.repairs[0].index == 3
        assert result.messages[0].content == "You are terse.\n\nThe user is on the free plan."
        assert sum(isinstance(m, SystemMessage) for m in result.messages) == 1

    def test_keep_policy_leaves_them(self) -> None:
        result = sanitize_messages(self.messages, config=GuardConfig(inline_system="keep"))
        assert not result.changed

    def test_block_content_is_preserved(self) -> None:
        cached = SystemMessage(
            [{"type": "text", "text": "big prompt", "cache_control": {"type": "ephemeral"}}]
        )
        result = sanitize_conversation(
            [HumanMessage("a"), SystemMessage("note")], system_message=cached
        )
        assert result.system_message is not None
        assert result.system_message.content == [
            {"type": "text", "text": "big prompt", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "note"},
        ]

    def test_created_when_there_was_no_system_prompt(self) -> None:
        result = sanitize_conversation([HumanMessage("a"), SystemMessage("note")])
        assert result.system_message is not None
        assert result.system_message.content == "note"


def test_repair_indices_refer_to_caller_list() -> None:
    messages: list[AnyMessage] = [
        SystemMessage("s"),
        HumanMessage("q"),
        ToolMessage("r", tool_call_id="nope"),
        AIMessage("a"),
    ]
    (repair,) = find_violations(messages)
    assert repair.kind is K.ORPHAN_TOOL_RESULT
    assert repair.index == 2


def test_custom_placeholder_text() -> None:
    config = GuardConfig(
        interrupted_tool_result="cancelled", leading_user_placeholder="(continued)"
    )
    out = sanitize_messages([AIMessage("hi"), ai_calls("c1")], config=config).messages
    assert out[0].content == "(continued)"
    assert out[-1].content == "cancelled"


def test_trim_messages_output_is_repaired() -> None:
    """``trim_messages(strategy="last")`` can cut between a call and its result."""
    from langchain_core.messages.utils import trim_messages

    history: list[AnyMessage] = [
        HumanMessage("q"),
        ai_calls("c1"),
        ToolMessage("r", tool_call_id="c1"),
        AIMessage("a"),
        HumanMessage("q2"),
    ]
    trimmed = trim_messages(history, strategy="last", token_counter=len, max_tokens=3)
    result = sanitize_messages(trimmed)
    for provider in PROVIDERS:
        assert wire_errors(result.messages, provider) == []
    if isinstance(trimmed[0], ToolMessage):  # the upstream behaviour this guards against
        assert wire_errors(trimmed, "anthropic")
        assert {r.kind for r in result.repairs} == {K.ORPHAN_TOOL_RESULT, K.LEADING_NON_USER}
