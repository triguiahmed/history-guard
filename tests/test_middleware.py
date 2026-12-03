"""End-to-end tests through ``create_agent`` with a model that enforces the protocol.

Each scenario is a way real LangGraph agents end up with a broken history.
The test first shows the failure without the guard, then shows the same run
succeeding with it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from history_guard import (
    SYNTHETIC_MARKER,
    HistoryGuardMiddleware,
    ProtocolViolationError,
    RepairKind,
    SanitizeResult,
)

from ._fakes import StrictScriptedModel, tool_call
from ._wire import (
    AGENT_PATCHES_INVALID_TOOL_CALLS,
    ANTHROPIC_SENDS_INVALID_TOOL_CALLS,
    ProviderBadRequest,
)

CONFIG = {"configurable": {"thread_id": "thread-1"}}


def delete_file(path: str) -> str:
    """Delete a file."""
    return f"deleted {path}"


def search(query: str) -> str:
    """Search the docs."""
    return f"results for {query}"


# --------------------------------------------------------------------------- scenario 1
# A human-in-the-loop interrupt is abandoned: instead of resuming with a
# decision, the user sends a new message on the same thread. The AIMessage
# with the tool call is checkpointed, but its ToolMessage never is.


def _abandoned_interrupt_agent(guard: AgentMiddleware[Any, Any, Any] | None) -> Any:
    model = StrictScriptedModel(
        responses=[
            AIMessage("", tool_calls=[tool_call("delete_file", "call_1", path="/tmp/x")]),
            AIMessage("It is sunny."),
        ]
    )
    middleware: list[AgentMiddleware[Any, Any, Any]] = [
        HumanInTheLoopMiddleware({"delete_file": True})
    ]
    if guard is not None:
        middleware.append(guard)
    agent = create_agent(
        model,
        [delete_file],
        system_prompt="You are a careful assistant.",
        middleware=middleware,
        checkpointer=InMemorySaver(),
    )
    first = agent.invoke({"messages": [HumanMessage("delete /tmp/x")]}, CONFIG)
    assert first["__interrupt__"], "the tool call should pause for approval"
    return agent, model


def test_abandoned_interrupt_fails_without_guard() -> None:
    agent, _ = _abandoned_interrupt_agent(guard=None)
    with pytest.raises(ProviderBadRequest, match="tool_use ids were found without tool_result"):
        agent.invoke({"messages": [HumanMessage("never mind, weather?")]}, CONFIG)


def test_abandoned_interrupt_succeeds_with_guard() -> None:
    agent, model = _abandoned_interrupt_agent(guard=HistoryGuardMiddleware())

    result = agent.invoke({"messages": [HumanMessage("never mind, weather?")]}, CONFIG)

    assert result["messages"][-1].content == "It is sunny."
    sent = model.calls[-1]
    synthetic = [m for m in sent if isinstance(m, ToolMessage)]
    assert len(synthetic) == 1
    assert synthetic[0].tool_call_id == "call_1"
    assert synthetic[0].status == "error"


def test_guard_does_not_rewrite_checkpointed_state() -> None:
    agent, _ = _abandoned_interrupt_agent(guard=HistoryGuardMiddleware())
    agent.invoke({"messages": [HumanMessage("never mind, weather?")]}, CONFIG)

    stored = agent.get_state(CONFIG).values["messages"]
    assert not any(SYNTHETIC_MARKER in m.response_metadata for m in stored)
    assert [type(m).__name__ for m in stored] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
        "AIMessage",
    ]


async def test_async_path() -> None:
    model = StrictScriptedModel(responses=[AIMessage("ok")])
    agent = create_agent(model, [], middleware=[HistoryGuardMiddleware()])
    history = [
        HumanMessage("q"),
        AIMessage("", tool_calls=[tool_call("x", "c9")]),
        HumanMessage("?"),
    ]
    result = await agent.ainvoke({"messages": history})
    assert result["messages"][-1].content == "ok"


# --------------------------------------------------------------------------- scenario 2
# A model from another provider (say, the primary in a ModelFallbackMiddleware
# chain) emitted a truncated tool call: plain-string content, the call only in
# `invalid_tool_calls`. create_agent answers it with an error ToolMessage.
# langchain-aws drops the invalid call but keeps that result, so Bedrock
# rejects the orphaned toolResult. Anthropic accepts the same history.


def _foreign_truncated_call_history() -> list[Any]:
    truncated = AIMessage(
        "Searching.",
        invalid_tool_calls=[
            {
                "name": "search",
                "args": '{"query": "quarterly rev',
                "id": "call_trunc",
                "error": "Unterminated string",
                "type": "invalid_tool_call",
            }
        ],
        response_metadata={"finish_reason": "length"},
    )
    return [HumanMessage("find Q3 revenue"), truncated, HumanMessage("try again")]


@pytest.mark.parametrize("guarded", [False, True])
def test_truncated_tool_call_from_another_provider(guarded: bool) -> None:
    model = StrictScriptedModel(responses=[AIMessage("Retrying with a shorter query.")])
    agent = create_agent(model, [search], middleware=[HistoryGuardMiddleware()] if guarded else [])
    if not guarded:
        # Recent langchain (1.4.x+) answers the invalid call itself, and Bedrock rejects that
        # result; with older langchain it stays unanswered, and Anthropic rejects it.
        if not (AGENT_PATCHES_INVALID_TOOL_CALLS or ANTHROPIC_SENDS_INVALID_TOOL_CALLS):
            pytest.skip("installed langchain versions do not produce this violation")
        with pytest.raises(ProviderBadRequest):
            agent.invoke({"messages": _foreign_truncated_call_history()})
        return
    result = agent.invoke({"messages": _foreign_truncated_call_history()})
    assert result["messages"][-1].content == "Retrying with a shorter query."
    sent = model.calls[-1]
    assert not any(isinstance(m, ToolMessage) for m in sent)
    assert [type(m).__name__ for m in sent] == ["HumanMessage", "AIMessage", "HumanMessage"]
    assert "could not be parsed" in sent[1].text


def test_truncated_anthropic_tool_call_is_not_reported_twice() -> None:
    # With the tool_use also in content (how Anthropic/Bedrock responses look)
    # the call is paired like any other: answered by create_agent's own patch
    # on recent langchain, 1.4.x+ (guard stays silent), or by the guard on older versions.
    truncated = AIMessage(
        content=[
            {"type": "text", "text": "Searching."},
            {"type": "tool_use", "id": "toolu_trunc", "name": "search", "input": {}},
        ],
        invalid_tool_calls=[
            {
                "name": "search",
                "args": '{"query": "q',
                "id": "toolu_trunc",
                "error": "Unterminated string",
                "type": "invalid_tool_call",
            }
        ],
    )
    seen: list[SanitizeResult] = []
    model = StrictScriptedModel(responses=[AIMessage("ok")])
    agent = create_agent(
        model, [search], middleware=[HistoryGuardMiddleware(on_repair=seen.append)]
    )
    agent.invoke({"messages": [HumanMessage("q"), truncated, HumanMessage("again")]})
    kinds = [r.kind for result in seen for r in result.repairs]
    assert kinds in ([], [RepairKind.DANGLING_TOOL_CALL])


# --------------------------------------------------------------------------- scenario 3
# Code appends a SystemMessage to the thread mid-conversation (a policy
# reminder, a context switch). With a system prompt also set, the Anthropic
# serializer refuses the request outright.


@pytest.mark.parametrize("guarded", [False, True])
def test_inline_system_message(guarded: bool) -> None:
    model = StrictScriptedModel(responses=[AIMessage("Understood.")])
    agent = create_agent(
        model,
        [],
        system_prompt="You are terse.",
        middleware=[HistoryGuardMiddleware()] if guarded else [],
    )
    history = [
        HumanMessage("hi"),
        AIMessage("hello"),
        SystemMessage("The user has upgraded to the pro plan."),
        HumanMessage("what can I do now?"),
    ]
    if not guarded:
        with pytest.raises(ProviderBadRequest, match="non-consecutive system messages"):
            agent.invoke({"messages": history})
        return
    agent.invoke({"messages": history})
    system = model.calls[-1][0]
    assert isinstance(system, SystemMessage)
    assert "pro plan" in system.text
    assert "You are terse." in system.text


# --------------------------------------------------------------------------- scenario 4
# A naive "keep the last N messages" middleware cuts between a tool call and
# its result. The guard must run after it, so it sits last in the list.


class KeepLastN(AgentMiddleware):  # type: ignore[type-arg]  # 2 vs 3 type params across versions
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    def wrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        return handler(request.override(messages=request.messages[-self.n :]))


def _long_history() -> list[Any]:
    return [
        HumanMessage("first question"),
        AIMessage("", tool_calls=[tool_call("search", "c1", query="a")]),
        ToolMessage("result a", tool_call_id="c1"),
        AIMessage("Answer a."),
        HumanMessage("second question"),
    ]


@pytest.mark.parametrize("guarded", [False, True])
def test_trimming_middleware_orphans_tool_result(guarded: bool) -> None:
    model = StrictScriptedModel(responses=[AIMessage("Answer b.")])
    middleware: list[AgentMiddleware[Any, Any, Any]] = [KeepLastN(3)]
    if guarded:
        middleware.append(HistoryGuardMiddleware())
    agent = create_agent(model, [search], middleware=middleware)
    if not guarded:
        with pytest.raises(ProviderBadRequest, match="unexpected tool_use_id"):
            agent.invoke({"messages": _long_history()})
        return
    agent.invoke({"messages": _long_history()})
    assert [type(m).__name__ for m in model.calls[-1]] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
    ]


# --------------------------------------------------------------------------- modes


def _broken_history() -> list[Any]:
    return [
        HumanMessage("q"),
        AIMessage("", tool_calls=[tool_call("search", "c1")]),
        HumanMessage("?"),
    ]


def test_observe_mode_reports_but_does_not_repair(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[SanitizeResult] = []
    model = StrictScriptedModel(responses=[AIMessage("ok")])
    agent = create_agent(
        model, [search], middleware=[HistoryGuardMiddleware(mode="observe", on_repair=seen.append)]
    )
    with (
        caplog.at_level(logging.WARNING, logger="history_guard"),
        pytest.raises(ProviderBadRequest),
    ):
        agent.invoke({"messages": _broken_history()})

    assert [r.kind for r in seen[0].repairs] == [RepairKind.DANGLING_TOOL_CALL]
    assert "found 1 protocol violation(s)" in caplog.text
    assert "dangling_tool_call=1" in caplog.text


def test_strict_mode_raises_before_calling_the_model() -> None:
    model = StrictScriptedModel(responses=[AIMessage("ok")])
    agent = create_agent(model, [search], middleware=[HistoryGuardMiddleware(mode="strict")])
    with pytest.raises(ProtocolViolationError, match="dangling_tool_call") as info:
        agent.invoke({"messages": _broken_history()})
    assert info.value.repairs[0].tool_call_id == "c1"
    assert model.calls == []


def test_repair_mode_logs(caplog: pytest.LogCaptureFixture) -> None:
    model = StrictScriptedModel(responses=[AIMessage("ok")])
    agent = create_agent(model, [search], middleware=[HistoryGuardMiddleware()])
    with caplog.at_level(logging.WARNING, logger="history_guard"):
        agent.invoke({"messages": _broken_history()})
    record = next(r for r in caplog.records if r.name == "history_guard")
    assert record.history_guard_repairs == ["dangling_tool_call"]


def test_valid_history_passes_through_silently(caplog: pytest.LogCaptureFixture) -> None:
    model = StrictScriptedModel(
        responses=[
            AIMessage("", tool_calls=[tool_call("search", "c1", query="x")]),
            AIMessage("done"),
        ]
    )
    agent = create_agent(model, [search], middleware=[HistoryGuardMiddleware(mode="strict")])
    with caplog.at_level(logging.WARNING, logger="history_guard"):
        result = agent.invoke({"messages": [HumanMessage("go")]})
    assert result["messages"][-1].content == "done"
    assert caplog.text == ""


def test_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        HistoryGuardMiddleware(mode="fix")  # type: ignore[arg-type]
