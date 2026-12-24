"""A free local model through Ollama (https://ollama.com). Nothing leaves the computer.

    ollama pull qwen3:4b
"""
from __future__ import annotations

import http.client
import json
import os
import threading
import urllib.error
from typing import Callable
from urllib.parse import urlparse

from .base import AssistantTurn, ModelError, ToolCall, ToolResults, ToolSpec, Turn, UserText

DEFAULT_MODEL = "qwen3:4b"


class Cancelled(Exception):
    pass


class OllamaModel:
    provider = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None,
                 post: Callable[[str, dict, float], dict] | None = None):
        self.name = model or os.environ.get("BUDGET_COACH_OLLAMA_MODEL") or DEFAULT_MODEL
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.post = post or self._http_post
        self._ids = 0
        self._conn: http.client.HTTPConnection | None = None
        self._cancelled = False
        self._lock = threading.Lock()
        # Left to the model unless set. qwen3:4b reasons even with thinking off, and then its
        # reasoning lands in the answer, so the default is not to send the setting at all.
        think = (os.environ.get("BUDGET_COACH_OLLAMA_THINK") or "").lower()
        self.think = True if think in ("1", "yes", "true") else False if think in ("0", "no", "false") else None

    def _http_post(self, url: str, body: dict, timeout: float) -> dict:
        u = urlparse(url)
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
        with self._lock:
            if self._cancelled:
                raise Cancelled()
            self._conn = conn
        try:
            conn.request("POST", u.path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            if resp.status >= 400:
                raise urllib.error.HTTPError(url, resp.status, resp.reason, resp.headers, None)
            return json.loads(data)
        except (OSError, http.client.HTTPException):
            if self._cancelled:
                raise Cancelled()
            raise
        finally:
            with self._lock:
                self._conn = None
            conn.close()

    def cancel(self) -> None:
        """Close the request in flight. Ollama stops generating when the client goes away."""
        with self._lock:
            self._cancelled = True
            if self._conn is not None and self._conn.sock is not None:
                try:
                    self._conn.sock.shutdown(2)
                except OSError:
                    pass

    def _messages(self, system: str, turns: list[Turn]) -> list[dict]:
        messages = [{"role": "system", "content": system}]
        for turn in turns:
            if isinstance(turn, UserText):
                messages.append({"role": "user", "content": turn.text})
            elif isinstance(turn, AssistantTurn):
                messages.append(turn.raw if turn.provider == self.provider else
                                {"role": "assistant", "content": turn.text})
            elif isinstance(turn, ToolResults):
                for r in turn.results:
                    messages.append({"role": "tool", "tool_name": r.name, "content": r.content})
        return messages

    def complete(self, system: str, turns: list[Turn], tools: list[ToolSpec]) -> AssistantTurn:
        body = {
            "model": self.name,
            "stream": False,
            "messages": self._messages(system, turns),
            "tools": [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.input_schema}}
                for t in tools],
        }
        if self.think is not None:
            body["think"] = self.think
        self._cancelled = False
        try:
            data = self.post(f"{self.host}/api/chat", body, 300)
        except Cancelled:
            raise ModelError("Stopped.")
        except urllib.error.HTTPError as e:
            detail = ""
            if e.code == 404:
                raise ModelError(f"Ollama has no model '{self.name}'. Run: ollama pull {self.name}")
            raise ModelError(f"Ollama returned an error ({e.code}): {detail}")
        except TimeoutError:
            raise ModelError("The local model took longer than 5 minutes on one step.")
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            raise ModelError(f"Could not reach Ollama at {self.host}. Is `ollama serve` running?")

        message = data.get("message") or {}
        calls = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):  # some models send the arguments as a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass  # left as a string; the toolbox reports it back as an error
            self._ids += 1
            calls.append(ToolCall(call.get("id") or f"call_{self._ids}", fn.get("name", ""), args))
        text = message.get("content") or ""
        if "</think>" in text:  # reasoning models put their thinking first; show only the answer
            text = text.split("</think>", 1)[1]
        return AssistantTurn(text=text.strip(), tool_calls=calls, raw=message, provider=self.provider)
