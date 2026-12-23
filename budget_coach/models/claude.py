"""Claude through the Anthropic SDK.

Credentials come from the environment: `ant auth login`, or ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import os

from .base import AssistantTurn, ModelError, ToolCall, ToolResults, ToolSpec, Turn, UserText

DEFAULT_MODEL = "claude-opus-5-5"


class ClaudeModel:
    provider = "claude"

    def __init__(self, model: str | None = None, effort: str | None = None, client=None):
        if client is None:
            import anthropic  # imported here so the free providers work without the SDK installed
            client = anthropic.Anthropic()
        self.client = client
        self.name = model or os.environ.get("BUDGET_COACH_MODEL") or DEFAULT_MODEL
        # Multi-step tool use over small data: medium is plenty and keeps each turn quick.
        self.effort = effort or os.environ.get("BUDGET_COACH_EFFORT") or "medium"

    def _messages(self, turns: list[Turn]) -> list[dict]:
        messages = []
        for turn in turns:
            if isinstance(turn, UserText):
                messages.append({"role": "user", "content": turn.text})
            elif isinstance(turn, AssistantTurn):
                if turn.provider != self.provider:
                    raise ModelError("This conversation was started with another model.")
                # Send Claude's own content back unchanged, thinking blocks included.
                messages.append({"role": "assistant", "content": turn.raw})
            elif isinstance(turn, ToolResults):
                messages.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content,
                     "is_error": r.is_error}
                    for r in turn.results
                ]})
        return messages

    def complete(self, system: str, turns: list[Turn], tools: list[ToolSpec]) -> AssistantTurn:
        import anthropic

        try:
            response = self.client.beta.messages.create(
                model=self.name,
                max_tokens=16000,
                system=system,
                tools=[{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                       for t in tools],
                messages=self._messages(turns),
                output_config={"effort": self.effort},
                # If a safety check declines a turn, the API retries it on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError:
            raise ModelError("Claude refused the credentials. Run `ant auth login` or set ANTHROPIC_API_KEY.")
        except anthropic.RateLimitError:
            raise ModelError("Claude is rate limiting this account. Wait a moment and ask again.")
        except anthropic.APIStatusError as e:
            raise ModelError(f"Claude returned an error ({e.status_code}): {e.message}")
        except anthropic.APIConnectionError:
            raise ModelError("Could not reach the Claude API. Check the internet connection.")

        text = "".join(b.text for b in response.content if b.type == "text")
        if response.stop_reason == "refusal":
            return AssistantTurn(text=text or "The model declined to answer that.",
                                 raw=response.content, provider=self.provider)
        calls = [ToolCall(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"]
        if response.stop_reason == "max_tokens":
            calls = []  # a cut-off tool call may be incomplete; never run it
            text += "\n\n(The answer was cut off.)"
        return AssistantTurn(text=text, tool_calls=calls, raw=response.content, provider=self.provider)
