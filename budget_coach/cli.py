"""Chat with the budget coach in a terminal."""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date

from .agent import Agent, Event
from .models.base import ModelError
from .sample import seed
from .store import Store, month_of
from .tools import Toolbox

DIM, BOLD, ORANGE, RESET = "\033[2m", "\033[1m", "\033[38;5;208m", "\033[0m"


def _style(code: str, text: str) -> str:
    return f"{code}{text}{RESET}" if sys.stdout.isatty() else text


def _on_event(e: Event) -> None:
    if e.kind == "tool_call":
        print(_style(DIM, f"  → {e.text}"))
    elif e.kind == "declined":
        print(_style(DIM, "  ✗ declined, nothing saved"))
    elif e.kind == "tool_result" and e.text != "ok":
        print(_style(DIM, f"    {e.text}"))


def _confirm(question: str) -> bool:
    try:
        answer = input(_style(ORANGE, f"  ? {question}. OK? [y/N] ")).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False  # no answer is a no
    return answer in ("y", "yes")


def _make_model(provider: str, model: str | None):
    if provider == "auto":
        provider = "claude" if os.environ.get("ANTHROPIC_API_KEY") else "ollama"
    if provider == "claude":
        try:
            from .models.claude import ClaudeModel
            return ClaudeModel(model)
        except ImportError:
            sys.exit("The Claude provider needs the SDK: pip install anthropic")
    from .models.ollama import OllamaModel
    return OllamaModel(model)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="budget-coach", description=__doc__)
    p.add_argument("--provider", choices=["auto", "claude", "ollama"], default="auto",
                   help="auto: Claude if ANTHROPIC_API_KEY is set, otherwise a local Ollama model")
    p.add_argument("--model", help="model name for the provider")
    p.add_argument("--db", default="budget.db", help="SQLite file (made with sample data if new)")
    p.add_argument("--demo", action="store_true",
                   help="run three example questions with a scripted model; no key needed")
    p.add_argument("--web", action="store_true", help="open the web UI instead of the terminal chat")
    p.add_argument("--port", type=int, default=8765, help="port for --web (default 8765)")
    args = p.parse_args(argv)

    today = date.today()
    store = Store(":memory:" if args.demo else args.db)
    if store.is_empty():
        seed(store, today)
    toolbox = Toolbox(store, today)

    if args.demo:
        from .demo import script
        questions, model = script(month_of(today))
        agent = Agent(model, toolbox, _confirm, _on_event)
        print(_style(DIM, "Demo: the real tools and loop, with a scripted model in place of the LLM.\n"))
        for q in questions:
            print(_style(BOLD, f"you › {q}"))
            print(f"{_style(ORANGE, 'coach ›')} {agent.ask(q)}\n")
        return

    model = _make_model(args.provider, args.model)
    if args.web:
        from .web import Session, serve
        server = serve(Session(model, toolbox), args.port)
        print(f"Budget coach on {model.name}: http://127.0.0.1:{args.port}  (Ctrl-C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
        return
    agent = Agent(model, toolbox, _confirm, _on_event)
    print(_style(DIM, f"Budget coach on {model.name}. Ask about your money; Ctrl-D to quit.\n"))
    while True:
        try:
            question = input(_style(BOLD, "you › ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            continue
        try:
            answer = agent.ask(question)
        except ModelError as e:
            print(_style(ORANGE, f"  ! {e}"))
            agent.turns.clear()  # start afresh rather than resend a half-finished exchange
            continue
        print(f"{_style(ORANGE, 'coach ›')} {answer}\n")


if __name__ == "__main__":
    main()
