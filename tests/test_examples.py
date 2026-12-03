"""Run the examples offline against the protocol-enforcing fake model."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest
from langchain_core.messages import AIMessage

from ._fakes import StrictScriptedModel, tool_call
from ._wire import ProviderBadRequest

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"


def _load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model() -> StrictScriptedModel:
    return StrictScriptedModel(
        responses=[
            AIMessage("", tool_calls=[tool_call("delete_file", "c1", path="/tmp/report.csv")]),
            AIMessage("4"),
        ]
    )


def test_abandoned_interrupt_example() -> None:
    example = _load("abandoned_interrupt")
    with pytest.raises(ProviderBadRequest):
        example.run(_model(), guarded=False)
    assert example.run(_model(), guarded=True) == "4"
