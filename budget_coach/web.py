"""A local web UI for the agent. Standard library only; binds to 127.0.0.1.

The agent loop is synchronous and asks for approval by calling `confirm`. Here that call
parks the worker thread until the browser answers, so the loop itself does not change.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse

from .agent import Agent, Event
from .models.base import Model, ModelError
from .tools import Toolbox

CONFIRM_TIMEOUT = 300  # seconds; no answer counts as no


class Session:
    """One person's conversation. A local app has one, and runs one question at a time."""

    def __init__(self, model: Model, toolbox: Toolbox):
        self.model = model
        self.toolbox = toolbox
        self.lock = threading.Lock()  # guards everything below and the database
        self.events: list[dict] = []
        self.busy = False
        self._waiting: dict[int, tuple[threading.Event, list[bool]]] = {}
        self.agent = self._new_agent()

    def _new_agent(self) -> Agent:
        return Agent(self.model, self.toolbox, self._confirm, self._on_event)

    def _push(self, event: dict) -> int:
        with self.lock:
            event["n"] = len(self.events) + 1
            self.events.append(event)
            return event["n"]

    def _on_event(self, e: Event) -> None:
        self._push({"type": e.kind, "text": e.text})

    def _confirm(self, question: str) -> bool:
        done, answer = threading.Event(), [False]
        n = self._push({"type": "confirm", "text": question})
        with self.lock:
            self._waiting[n] = (done, answer)
        waited = 0.0
        while not done.wait(0.25) and waited < CONFIRM_TIMEOUT and not self.agent._stop:
            waited += 0.25
        with self.lock:
            self._waiting.pop(n, None)
        self._push({"type": "confirmed" if answer[0] else "declined_by_user", "ref": n})
        return answer[0]

    def answer(self, n: int, yes: bool) -> bool:
        with self.lock:
            waiting = self._waiting.get(n)
        if not waiting:
            return False
        waiting[1][0] = yes
        waiting[0].set()
        return True

    def ask(self, text: str) -> bool:
        with self.lock:
            if self.busy:
                return False
            self.busy = True
        self._push({"type": "user", "text": text})
        threading.Thread(target=self._run, args=(text,), daemon=True).start()
        return True

    def _run(self, text: str) -> None:
        try:
            reply = self.agent.ask(text)
            self._push({"type": "answer", "text": reply})
        except ModelError as e:
            self.agent = self._new_agent()  # start afresh rather than resend a half-finished exchange
            self._push({"type": "error", "text": str(e)})
        except Exception as e:  # keep the server up; show what went wrong
            self.agent = self._new_agent()
            self._push({"type": "error", "text": f"Something went wrong: {e}"})
        finally:
            with self.lock:
                self.busy = False

    def stop(self) -> bool:
        with self.lock:
            if not self.busy:
                return False
        self._push({"type": "stopping", "text": ""})
        self.agent.stop("Stopped. Ask again when you're ready.")
        return True

    def reset(self) -> bool:
        with self.lock:
            if self.busy:
                return False
            self.events.clear()
        self.agent = self._new_agent()
        return True

    def overview(self) -> dict:
        month = self.toolbox.today.strftime("%Y-%m")
        with self.lock:
            summary = self.toolbox.tools["month_summary"].run({"month": month})
            shopping = self.toolbox.tools["shopping_list"].run({"month": month})
        return {"model": self.model.name, "summary": summary, "shopping": shopping}

    def events_after(self, after: int) -> dict:
        with self.lock:
            return {"events": self.events[after:], "busy": self.busy}


def make_handler(session: Session):
    page = resources.files("budget_coach").joinpath("static/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _json(self, data: dict, status: int = 200) -> None:
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 10_000:
                return {}
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return {}
            return data if isinstance(data, dict) else {}

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif url.path == "/api/overview":
                self._json(session.overview())
            elif url.path == "/api/events":
                after = parse_qs(url.query).get("after", ["0"])[0]
                self._json(session.events_after(int(after) if after.isdigit() else 0))
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            # A page on another site could post to localhost; only accept this page's own requests.
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self._json({"error": "JSON only"}, 415)
            data = self._body()
            if self.path == "/api/ask":
                text = str(data.get("text") or "").strip()[:1000]
                if not text:
                    return self._json({"error": "empty question"}, 400)
                if not session.ask(text):
                    return self._json({"error": "still working on the last question"}, 409)
                self._json({"ok": True})
            elif self.path == "/api/confirm":
                ok = session.answer(int(data.get("n") or 0), data.get("yes") is True)
                self._json({"ok": ok}, 200 if ok else 404)
            elif self.path == "/api/stop":
                self._json({"ok": session.stop()})
            elif self.path == "/api/reset":
                self._json({"ok": session.reset()})
            else:
                self._json({"error": "not found"}, 404)

    return Handler


def serve(session: Session, port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
    server.daemon_threads = True
    return server
