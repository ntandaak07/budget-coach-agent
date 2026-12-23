"""A provider-neutral conversation, so the agent loop does not care which model runs it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Union


@dataclass
class ToolCall:
    id: str
    name: str
    args: Any


@dataclass
class UserText:
    text: str


@dataclass
class AssistantTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # The provider's own form of this turn, sent back unchanged on the next request.
    # (Claude, for example, needs its thinking blocks returned exactly as it wrote them.)
    raw: Any = None
    provider: str = ""


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass
class ToolResults:
    results: list[ToolResult]


Turn = Union[UserText, AssistantTurn, ToolResults]


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict


class Model(Protocol):
    name: str

    def complete(self, system: str, turns: list[Turn], tools: list[ToolSpec]) -> AssistantTurn:
        """Return the model's next turn for this conversation."""
        ...


class ModelError(Exception):
    """The model could not be reached or answered with something unusable."""
