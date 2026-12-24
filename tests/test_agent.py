import json

from budget_coach.agent import Agent
from budget_coach.models.base import AssistantTurn, ToolCall, ToolResults, UserText
from budget_coach.models.scripted import ScriptedModel


def make(toolbox, steps, approve=True, **kw):
    asked = []

    def confirm(q):
        asked.append(q)
        return approve

    model = ScriptedModel(steps)
    return Agent(model, toolbox, confirm, **kw), model, asked


def last_results(model):
    return next(t for t in reversed(model.requests[-1]) if isinstance(t, ToolResults)).results


def test_runs_tools_and_returns_the_final_answer(toolbox):
    agent, model, _ = make(toolbox, [
        AssistantTurn("", [ToolCall("a", "month_summary", {"month": "2026-12"}),
                           ToolCall("b", "shopping_list", {"month": "2026-12"})]),
        AssistantTurn("All good."),
    ])
    assert agent.ask("How am I doing?") == "All good."
    results = last_results(model)
    # Both parallel calls answered together, in order, with matching ids.
    assert [r.call_id for r in results] == ["a", "b"]
    assert json.loads(results[0].content)["month"] == "2026-12"


def test_write_runs_only_after_approval(toolbox, store):
    before = len(store.entries("2026-12", "Fun"))
    agent, model, asked = make(toolbox, [
        AssistantTurn("", [ToolCall("a", "add_expense", {
            "amount": 30000, "category": "Fun", "note": "Movie", "day": None})]),
        AssistantTurn("Saved."),
    ])
    agent.ask("I spent 30k on a movie")
    assert asked == ["Record UGX 30,000 spent on Fun (Movie) on 2026-12-24"]
    assert len(store.entries("2026-12", "Fun")) == before + 1


def test_declined_write_saves_nothing_and_tells_the_model(toolbox, store):
    before = len(store.entries("2026-12", "Fun"))
    agent, model, _ = make(toolbox, [
        AssistantTurn("", [ToolCall("a", "add_expense", {
            "amount": 30000, "category": "Fun", "note": "Movie", "day": None})]),
        AssistantTurn("OK, not saved."),
    ], approve=False)
    agent.ask("I spent 30k on a movie")
    assert len(store.entries("2026-12", "Fun")) == before
    result = last_results(model)[0]
    assert "declined" in result.content and not result.is_error


def test_reads_never_ask_for_approval(toolbox):
    agent, _, asked = make(toolbox, [
        AssistantTurn("", [ToolCall("a", "month_summary", {"month": "2026-12"})]),
        AssistantTurn("Done."),
    ])
    agent.ask("Summary please")
    assert asked == []


def test_bad_call_goes_back_as_an_error_the_model_can_fix(toolbox):
    agent, model, _ = make(toolbox, [
        AssistantTurn("", [ToolCall("a", "month_summary", {"month": "December"})]),
        AssistantTurn("", [ToolCall("b", "month_summary", {"month": "2026-12"})]),
        AssistantTurn("Fixed."),
    ])
    assert agent.ask("Summary") == "Fixed."
    first = next(t for t in model.requests[1] if isinstance(t, ToolResults)).results[0]
    assert first.is_error and "expected format" in first.content


def test_invalid_write_never_reaches_the_person(toolbox):
    agent, _, asked = make(toolbox, [
        AssistantTurn("", [ToolCall("a", "set_budget", {
            "month": "2026-12", "category": "Food", "amount": -5})]),
        AssistantTurn("Sorry."),
    ])
    agent.ask("Set food budget")
    assert asked == []


def test_tool_limit_stops_a_looping_model_and_keeps_the_transcript_valid(toolbox):
    loop = [AssistantTurn("", [ToolCall(f"c{i}", "month_summary", {"month": "2026-12"})])
            for i in range(4)]
    agent, model, _ = make(toolbox, loop, max_tool_rounds=2)
    assert "tool limit" in agent.ask("Loop forever")
    # Every tool call has a result after it, so the next question can be sent.
    assert isinstance(agent.turns[-1], ToolResults)
    assert agent.turns[-1].results[0].is_error


def test_conversation_carries_over_between_questions(toolbox):
    agent, model, _ = make(toolbox, [AssistantTurn("Hi."), AssistantTurn("Still here.")])
    agent.ask("Hello")
    agent.ask("Again")
    assert [t.text for t in model.requests[1] if isinstance(t, UserText)] == ["Hello", "Again"]


def test_system_prompt_states_today(toolbox):
    agent, _, _ = make(toolbox, [])
    assert "Today is 2026-12-24" in agent.system and "2026-12" in agent.system


def test_expense_without_a_note_is_saved_without_asking_for_one(toolbox, store):
    agent, _, asked = make(toolbox, [
        AssistantTurn("", [ToolCall("a", "add_expense", {
            "amount": 200000, "category": "Transport", "note": None, "day": None})]),
        AssistantTurn("Saved."),
    ])
    agent.ask("add an expense of 200k transport")
    assert asked == ["Record UGX 200,000 spent on Transport on 2026-12-24"]
    assert any(e.amount == 200000 and e.note == "" for e in store.entries("2026-12", "Transport"))


def test_income_is_recorded_after_approval(toolbox, store):
    before = store.totals("2026-12").get(("income", "Gift"), 0)
    agent, _, asked = make(toolbox, [
        AssistantTurn("", [ToolCall("a", "add_income", {
            "amount": 200000, "category": "Gift", "note": "From a friend", "day": None})]),
        AssistantTurn("Saved."),
    ])
    agent.ask("add income of 200,000 it is a gift from a friend")
    assert asked == ["Record UGX 200,000 received as Gift (From a friend) on 2026-12-24"]
    assert store.totals("2026-12")[("income", "Gift")] == before + 200000


def test_income_cannot_use_an_expense_category(toolbox):
    import pytest
    from budget_coach.tools import ToolError
    with pytest.raises(ToolError, match="must be one of"):
        toolbox.prepare("add_income", {"amount": 1, "category": "Food", "note": None, "day": None})
