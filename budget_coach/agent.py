"""The agent loop: ask the model, run the tools it asks for, send the results back, repeat."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

from .models.base import (
    AssistantTurn, Model, ModelError, ToolCall, ToolResult, ToolResults, ToolSpec, Turn, UserText,
)
from .store import ugx
from .tools import ToolError, Toolbox

SYSTEM = """You are a budget coach for one person in Uganda. You help them understand their \
spending, plan purchases and stay within their budgets, using their own records.

Today is {today}. The current month is {month}. Amounts are whole Uganda shillings (UGX).

How to work:
- Get every figure from a tool. Never estimate or add up numbers yourself when a tool gives them.
- Read before you advise: look at the month summary, entries or shopping plan that the question is about.
- Tools that save data (add_expense, add_income, set_budget, add_shopping_item) ask the person to approve. \
If they decline, accept it and do not try again unless they ask.
- When the person tells you about money spent or received, record it with add_expense or add_income \
straight away: pick the closest category yourself and only ask if the amount is unclear.
- If the person asks for something your tools cannot do (for example deleting or editing an \
entry, another person's money, or a different currency), say so in one sentence straight away and \
say what you can do instead. Do not keep trying.
- Speak in plain words. Never show the person tool names or JSON.
- Answer briefly and plainly, with the key numbers first. Write amounts like UGX 25,000.
- You give budgeting help only. Do not recommend investments, loans or specific financial products."""


@dataclass
class Event:
    """Something the person may want to see while the agent works."""
    kind: str  # "tool_call", "tool_result", "declined"
    text: str


Confirm = Callable[[str], bool]


class Agent:
    def __init__(self, model: Model, toolbox: Toolbox, confirm: Confirm,
                 on_event: Callable[[Event], None] = lambda e: None, max_tool_rounds: int = 8,
                 time_limit: float | None = 300):
        self.model = model
        self.toolbox = toolbox
        self.confirm = confirm
        self.on_event = on_event
        self.max_tool_rounds = max_tool_rounds
        self.time_limit = time_limit  # seconds per question; None for no limit
        self._stop: str | None = None  # why the current question was stopped, if it was
        self.turns: list[Turn] = []
        self.specs = [ToolSpec(t.name, t.description, t.input_schema) for t in toolbox.specs()]

    @property
    def system(self) -> str:
        today = self.toolbox.today
        return SYSTEM.format(today=today.isoformat(), month=today.strftime("%Y-%m"))

    def stop(self, reason: str = "Stopped.") -> None:
        """Stop the current question from another thread: by the person, or when time runs out."""
        self._stop = reason
        cancel = getattr(self.model, "cancel", None)
        if cancel:
            cancel()  # drop the request in flight, where the provider allows it

    def ask(self, text: str) -> str:
        self._stop = None
        timer = None
        if self.time_limit:
            minutes = max(1, round(self.time_limit / 60))
            timer = threading.Timer(self.time_limit, self.stop, args=(
                f"That took longer than {minutes} minute{'s' if minutes > 1 else ''}, so I stopped. "
                "Try a shorter or simpler question.",))
            timer.daemon = True
            timer.start()
        try:
            return self._ask(text)
        except ModelError:
            if self._stop:
                return self._stop
            raise
        finally:
            if timer:
                timer.cancel()

    def _ask(self, text: str) -> str:
        self.turns.append(UserText(text))
        reply = self._next()
        rounds = 0
        while reply.tool_calls:
            if self._stop:
                self._skip(reply, "Not run: the question was stopped.")
                return self._stop
            rounds += 1
            if rounds > self.max_tool_rounds:
                # Every tool call must still get a result, or the conversation is invalid next time.
                self._skip(reply, "Not run: tool limit reached for this question.")
                return "I couldn't finish that within my tool limit. Try a narrower question."
            self.turns.append(ToolResults([self._run(call) for call in reply.tool_calls]))
            if self._stop:
                return self._stop
            reply = self._next()
        return reply.text

    def _skip(self, reply: AssistantTurn, why: str) -> None:
        # Every tool call must still get a result, or the conversation is invalid next time.
        self.turns.append(ToolResults([ToolResult(c.id, c.name, why, True) for c in reply.tool_calls]))

    def _next(self) -> AssistantTurn:
        reply = self.model.complete(self.system, self.turns, self.specs)
        self.turns.append(reply)
        return reply

    def _run(self, call: ToolCall) -> ToolResult:
        self.on_event(Event("tool_call", _show_call(call)))
        try:
            tool, args = self.toolbox.prepare(call.name, call.args)
        except ToolError as e:
            self.on_event(Event("tool_result", f"error: {e}"))
            return ToolResult(call.id, call.name, f"Error: {e}", is_error=True)

        if tool.writes:
            question = tool.describe(args) if tool.describe else f"Run {tool.name}"
            if not self.confirm(question):
                self.on_event(Event("declined", question))
                return ToolResult(call.id, call.name,
                                  "The person declined. Nothing was saved.")
        try:
            content = self.toolbox.run(tool, args)
        except ToolError as e:
            self.on_event(Event("tool_result", f"error: {e}"))
            return ToolResult(call.id, call.name, f"Error: {e}", is_error=True)
        self.on_event(Event("tool_result", "ok"))
        return ToolResult(call.id, call.name, content)


def _show_call(call: ToolCall) -> str:
    if not isinstance(call.args, dict):
        return f"{call.name}({call.args!r})"
    parts = []
    for k, v in call.args.items():
        if v is None:
            continue
        parts.append(f"{k}={ugx(v) if k in ('amount', 'estimate') and isinstance(v, int) else v}")
    return f"{call.name}({', '.join(parts)})"
