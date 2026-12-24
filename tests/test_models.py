import json
from types import SimpleNamespace as NS

from budget_coach.models.base import (
    AssistantTurn, ToolCall, ToolResult, ToolResults, ToolSpec, UserText,
)
from budget_coach.models.claude import ClaudeModel
from budget_coach.models.ollama import OllamaModel

SPEC = ToolSpec("month_summary", "Summary", {"type": "object", "properties": {}})


class FakeClaude:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def claude_response(blocks, stop="end_turn"):
    return NS(content=blocks, stop_reason=stop)


def test_claude_request_shape_and_tool_calls():
    blocks = [NS(type="thinking", thinking=""), NS(type="text", text="Checking."),
              NS(type="tool_use", id="tu_1", name="month_summary", input={"month": "2026-12"})]
    fake = FakeClaude([claude_response(blocks, "tool_use")])
    turn = ClaudeModel(client=fake).complete("sys", [UserText("hi")], [SPEC])
    req = fake.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in req["betas"]
    assert req["tools"][0]["input_schema"] == SPEC.input_schema
    assert turn.text == "Checking."
    assert turn.tool_calls == [ToolCall("tu_1", "month_summary", {"month": "2026-12"})]
    assert turn.raw is blocks  # thinking blocks kept to send back unchanged


def test_claude_sends_history_back_unchanged():
    raw = [NS(type="tool_use", id="tu_1", name="month_summary", input={})]
    fake = FakeClaude([claude_response([NS(type="text", text="Done.")])])
    turns = [UserText("hi"), AssistantTurn("", [ToolCall("tu_1", "month_summary", {})], raw, "claude"),
             ToolResults([ToolResult("tu_1", "month_summary", "{}", is_error=True)])]
    ClaudeModel(client=fake).complete("sys", turns, [SPEC])
    msgs = fake.calls[0]["messages"]
    assert msgs[1] == {"role": "assistant", "content": raw}
    assert msgs[2]["content"] == [{"type": "tool_result", "tool_use_id": "tu_1",
                                   "content": "{}", "is_error": True}]


def test_claude_never_runs_a_cut_off_tool_call():
    blocks = [NS(type="tool_use", id="tu_1", name="month_summary", input={})]
    turn = ClaudeModel(client=FakeClaude([claude_response(blocks, "max_tokens")])).complete(
        "sys", [UserText("hi")], [SPEC])
    assert turn.tool_calls == [] and "cut off" in turn.text


def test_claude_refusal_has_no_tool_calls():
    turn = ClaudeModel(client=FakeClaude([claude_response([], "refusal")])).complete(
        "sys", [UserText("hi")], [SPEC])
    assert turn.tool_calls == [] and "declined" in turn.text


def test_ollama_request_and_reply():
    sent = []

    def post(url, body, timeout):
        sent.append((url, body))
        return {"message": {"role": "assistant", "content": "<think>hmm</think> Sure.",
                            "tool_calls": [{"function": {"name": "month_summary",
                                                         "arguments": json.dumps({"month": "2026-12"})}}]}}

    model = OllamaModel(model="qwen3:4b", host="localhost:11434", post=post)
    turn = model.complete("sys", [UserText("hi")], [SPEC])
    url, body = sent[0]
    assert url == "http://localhost:11434/api/chat"
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["tools"][0]["function"]["name"] == "month_summary"
    assert "think" not in body  # left to the model
    assert turn.text == "Sure."
    assert turn.tool_calls[0].name == "month_summary"
    assert turn.tool_calls[0].args == {"month": "2026-12"}

    # Tool results go back as one `tool` message per call.
    turns = [UserText("hi"), turn, ToolResults([ToolResult(turn.tool_calls[0].id, "month_summary", "{}")])]
    model.complete("sys", turns, [SPEC])
    assert sent[1][1]["messages"][-1] == {"role": "tool", "tool_name": "month_summary", "content": "{}"}
