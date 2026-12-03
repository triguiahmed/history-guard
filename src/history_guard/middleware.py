"""``AgentMiddleware`` that guards every model call made by a LangChain 1.x agent."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest
from langchain.agents.middleware.types import ContextT, ModelResponse, ResponseT
from langchain_core.messages import AIMessage

from ._types import ProtocolViolationError, SanitizeResult
from .config import DEFAULT_CONFIG, GuardConfig
from .sanitize import sanitize_conversation

__all__ = ["GuardMode", "HistoryGuardMiddleware"]

GuardMode = Literal["repair", "observe", "strict"]

_logger = logging.getLogger("history_guard")

if TYPE_CHECKING:
    _Base = AgentMiddleware[AgentState[Any], ContextT, ResponseT]
else:
    # AgentMiddleware takes 2 type parameters before langchain 1.3 and 3 after;
    # subscripting at runtime would break one or the other.
    _Base = AgentMiddleware


class HistoryGuardMiddleware(_Base):
    """Repair the message history right before each model call.

    The repair applies to the request only. The agent's checkpointed state is
    left untouched, so the stored thread remains an exact record of what
    happened, and the guard can be removed or reconfigured without migrating
    old threads.

    Put this middleware **last** in the ``middleware`` list. ``wrap_model_call``
    hooks nest in list order, so the last one is closest to the model and sees
    the request after every other middleware has edited it.

    Args:
        mode: ``"repair"`` (default) sends the repaired history. ``"observe"``
            reports what it would repair but sends the original, which is useful
            for measuring impact before rollout. ``"strict"`` raises
            ``ProtocolViolationError`` instead of calling the model, which is
            useful in tests and CI.
        config: Placeholder text and policies; see ``GuardConfig``.
        on_repair: Called with the ``SanitizeResult`` whenever something is
            repaired, for metrics or tracing. Exceptions it raises propagate.
        logger: Where to log repairs at WARNING level. Defaults to
            ``logging.getLogger("history_guard")``.
    """

    def __init__(
        self,
        *,
        mode: GuardMode = "repair",
        config: GuardConfig = DEFAULT_CONFIG,
        on_repair: Callable[[SanitizeResult], None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("repair", "observe", "strict"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode: GuardMode = mode
        self.config = config
        self.on_repair = on_repair
        self.logger = logger or _logger

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        return handler(self._guard(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        return await handler(self._guard(request))

    def _guard(self, request: ModelRequest[ContextT]) -> ModelRequest[ContextT]:
        result = sanitize_conversation(
            request.messages, system_message=request.system_message, config=self.config
        )
        if not result.changed:
            return request

        self.logger.warning(
            "history_guard %s %d protocol violation(s) before model call: %s",
            "found" if self.mode != "repair" else "repaired",
            len(result.repairs),
            result.summary(),
            extra={"history_guard_repairs": [r.kind.value for r in result.repairs]},
        )
        if self.on_repair is not None:
            self.on_repair(result)

        if self.mode == "strict":
            raise ProtocolViolationError(result.repairs)
        if self.mode == "observe":
            return request
        return request.override(messages=result.messages, system_message=result.system_message)
