import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from budget_coach.models.base import AssistantTurn, ToolCall
from budget_coach.models.scripted import ScriptedModel
from budget_coach.web import Session, serve


@pytest.fixture
def app(toolbox):
    def start(steps):
        session = Session(ScriptedModel(steps), toolbox)
        server = serve(session, port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        servers.append(server)
        return base
    servers = []
    yield start
    for s in servers:
        s.shutdown()


def get(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read())


def post(url, body, content_type="application/json"):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wait_for(base, predicate, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        data = get(f"{base}/api/events?after=0")
        if predicate(data):
            return data
        time.sleep(0.02)
    raise AssertionError("timed out")


def test_page_and_overview(app):
    base = app([])
    with urllib.request.urlopen(base + "/") as r:
        assert b"Budget Coach" in r.read()
    overview = get(base + "/api/overview")
    assert overview["model"] == "scripted" and overview["summary"]["month"] == "2026-12"
    assert overview["shopping"]["items"]


def test_question_runs_and_streams_events(app):
    base = app([AssistantTurn("", [ToolCall("a", "month_summary", {"month": "2026-12"})]),
                AssistantTurn("You're fine.")])
    assert post(base + "/api/ask", {"text": "How am I doing?"})[0] == 200
    data = wait_for(base, lambda d: not d["busy"] and d["events"][-1]["type"] == "answer")
    assert [e["type"] for e in data["events"]] == ["user", "tool_call", "tool_result", "answer"]
    assert data["events"][-1]["text"] == "You're fine."


@pytest.mark.parametrize("yes, saved", [(True, True), (False, False)])
def test_writes_wait_for_the_browser(app, store, yes, saved):
    base = app([AssistantTurn("", [ToolCall("a", "add_expense", {
                    "amount": 200000, "category": "Transport", "note": None, "day": None})]),
                AssistantTurn("Done.")])
    post(base + "/api/ask", {"text": "add 200k transport"})
    data = wait_for(base, lambda d: any(e["type"] == "confirm" for e in d["events"]))
    confirm = next(e for e in data["events"] if e["type"] == "confirm")
    assert confirm["text"] == "Record UGX 200,000 spent on Transport on 2026-12-24"
    assert data["busy"]  # parked until someone answers
    assert post(base + "/api/confirm", {"n": confirm["n"], "yes": yes})[0] == 200
    wait_for(base, lambda d: not d["busy"])
    assert any(e.amount == 200000 for e in store.entries("2026-12", "Transport")) is saved


def test_one_question_at_a_time(app):
    base = app([AssistantTurn("", [ToolCall("a", "add_expense", {
                    "amount": 1000, "category": "Food", "note": None, "day": None})]),
                AssistantTurn("Done.")])
    post(base + "/api/ask", {"text": "add 1k food"})
    data = wait_for(base, lambda d: any(e["type"] == "confirm" for e in d["events"]))
    assert post(base + "/api/ask", {"text": "another"})[0] == 409
    n = next(e for e in data["events"] if e["type"] == "confirm")["n"]
    post(base + "/api/confirm", {"n": n, "yes": False})


def test_rejects_non_json_posts(app):
    base = app([])
    assert post(base + "/api/ask", {"text": "hi"}, content_type="text/plain")[0] == 415


def test_unknown_confirmation_is_404(app):
    base = app([])
    assert post(base + "/api/confirm", {"n": 99, "yes": True})[0] == 404


def test_stop_ends_a_question_waiting_for_approval(app, store):
    base = app([AssistantTurn("", [ToolCall("a", "add_expense", {
                    "amount": 5000, "category": "Food", "note": None, "day": None})]),
                AssistantTurn("never reached")])
    post(base + "/api/ask", {"text": "add 5k food"})
    wait_for(base, lambda d: any(e["type"] == "confirm" for e in d["events"]))
    assert post(base + "/api/stop", {})[1]["ok"] is True
    data = wait_for(base, lambda d: not d["busy"])
    assert data["events"][-1] == {"type": "answer", "text": "Stopped. Ask again when you're ready.",
                                  "n": data["events"][-1]["n"]}
    assert not any(e.amount == 5000 and e.category == "Food" and e.note == ""
                   for e in store.entries("2026-12", "Food"))
