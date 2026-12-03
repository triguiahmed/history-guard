"""A scripted chat model that rejects histories the way Anthropic / Bedrock do."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from ._wire import assert_wire_valid


class StrictScriptedModel(BaseChatModel):
    """Returns scripted responses, but first validates the request on the wire.

    Every call is serialized with both the Anthropic and the Bedrock Converse
    serializers. If either payload breaks a provider rule, the call raises
    ``ProviderBadRequest`` instead of returning, just as the real API would.
    """

    responses: list[AIMessage]
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "strict-scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> StrictScriptedModel:  # type: ignore[override]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        assert_wire_valid(list(messages))
        if not self.responses:
            raise AssertionError("StrictScriptedModel ran out of scripted responses")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def tool_call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}
