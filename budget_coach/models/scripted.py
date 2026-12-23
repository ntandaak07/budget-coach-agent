"""A model that plays back a script. Used by the tests and by `--demo`, so neither needs a key."""
from __future__ import annotations

from typing import Callable, Union

from .base import AssistantTurn, ToolSpec, Turn

Step = Union[AssistantTurn, Callable[[list[Turn]], AssistantTurn]]


class ScriptedModel:
    provider = "scripted"
    name = "scripted"

    def __init__(self, steps: list[Step]):
        self.steps = list(steps)
        self.requests: list[list[Turn]] = []

    def complete(self, system: str, turns: list[Turn], tools: list[ToolSpec]) -> AssistantTurn:
        self.requests.append(list(turns))
        if not self.steps:
            raise AssertionError("The script has no more turns.")
        step = self.steps.pop(0)
        turn = step(turns) if callable(step) else step
        turn.provider = self.provider
        return turn
