"""Reproduce the abandoned-interrupt failure against a real model, then fix it.

A human-in-the-loop agent proposes a destructive tool call and pauses for
approval. Instead of approving or rejecting, the user sends a new message on
the same thread. The checkpointed history now holds a tool call with no result,
and the next model call is rejected by the API.

    uv sync                         # dev group includes langchain-anthropic / -aws
    export ANTHROPIC_API_KEY=...    # or AWS credentials for Bedrock
    uv run python examples/abandoned_interrupt.py anthropic:claude-sonnet-4-5
    uv run python examples/abandoned_interrupt.py bedrock_converse:<bedrock-model-id>
"""

from __future__ import annotations

import sys
import uuid
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from history_guard import HistoryGuardMiddleware


def delete_file(path: str) -> str:
    """Permanently delete the file at `path`."""
    return f"deleted {path}"


def run(model: BaseChatModel, *, guarded: bool) -> str:
    middleware: list[Any] = [HumanInTheLoopMiddleware({"delete_file": True})]
    if guarded:
        middleware.append(HistoryGuardMiddleware())  # last: closest to the model
    agent = create_agent(
        model,
        [delete_file],
        system_prompt="You manage files. Use tools when asked.",
        middleware=middleware,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused = agent.invoke({"messages": [HumanMessage("Delete /tmp/report.csv")]}, config)
    assert paused.get("__interrupt__"), "expected the delete to pause for approval"

    # The user ignores the approval prompt and changes the subject.
    change_of_mind = HumanMessage("Actually, never mind. What is 2+2?")
    result = agent.invoke({"messages": [change_of_mind]}, config)
    return str(result["messages"][-1].content)


def main(model_id: str) -> None:
    from langchain.chat_models import init_chat_model

    model = init_chat_model(model_id)
    try:
        run(model, guarded=False)
        print("without guard: no error (this provider/version accepted the history)")
    except Exception as exc:  # the provider's 400 / ValidationException
        print(f"without guard: {type(exc).__name__}: {exc}")
    print(f"with guard:    {run(model, guarded=True)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "anthropic:claude-sonnet-4-5")
