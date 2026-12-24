import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from budget_coach.agent import Agent
from budget_coach.models.base import AssistantTurn, ModelError, ToolCall, ToolResults, UserText
from budget_coach.models.ollama import OllamaModel


class SlowModel:
    """Blocks until cancelled, like a model call that takes too long."""
    name = "slow"

    def __init__(self):
        self.cancelled = threading.Event()

    def complete(self, system, turns, tools):
        if not self.cancelled.wait(5):
            raise AssertionError("never cancelled")
        raise ModelError("Stopped.")

    def cancel(self):
        self.cancelled.set()


def test_time_limit_stops_a_slow_model(toolbox):
    agent = Agent(SlowModel(), toolbox, lambda q: True, time_limit=0.2)
    start = time.monotonic()
    answer = agent.ask("anything")
    assert time.monotonic() - start < 2
    assert "longer than 1 minute" in answer
    assert isinstance(agent.turns[-1], UserText)  # still a valid conversation to continue


def test_stop_from_another_thread(toolbox):
    agent = Agent(SlowModel(), toolbox, lambda q: True, time_limit=None)
    threading.Timer(0.1, agent.stop, args=("Stopped by you.",)).start()
    assert agent.ask("anything") == "Stopped by you."


def test_stop_between_steps_answers_pending_tool_calls(toolbox):
    class Once:
        name = "once"

        def complete(self, system, turns, tools):
            agent.stop("Stopped.")
            return AssistantTurn("", [ToolCall("a", "month_summary", {"month": "2026-12"})])

    agent = Agent(Once(), toolbox, lambda q: True)
    assert agent.ask("go") == "Stopped."
    assert isinstance(agent.turns[-1], ToolResults) and agent.turns[-1].results[0].is_error


def test_errors_are_still_raised_when_not_stopped(toolbox):
    class Broken:
        name = "broken"

        def complete(self, *a):
            raise ModelError("Could not reach Ollama.")

    with pytest.raises(ModelError, match="reach Ollama"):
        Agent(Broken(), toolbox, lambda q: True).ask("hi")


def test_ollama_cancel_drops_a_hanging_request():
    release = threading.Event()

    class Hang(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            release.wait(5)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hang)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    model = OllamaModel(host=f"http://127.0.0.1:{server.server_address[1]}")
    threading.Timer(0.2, model.cancel).start()
    start = time.monotonic()
    with pytest.raises(ModelError, match="Stopped"):
        model.complete("sys", [UserText("hi")], [])
    assert time.monotonic() - start < 2
    release.set()
    server.shutdown()
