from budget_coach.agent import Agent
from budget_coach.demo import script


def test_demo_runs_on_the_real_tools(toolbox, store):
    questions, model = script("2026-12")
    agent = Agent(model, toolbox, lambda q: True)
    answers = [agent.ask(q) for q in questions]
    assert "UGX 250,000 left in Home setup" in answers[0]
    assert answers[1].startswith("Transport by month")
    assert answers[2] == "Recorded UGX 12,000 for Transport on 2026-12-24."
    assert any(e.note == "Boda to town" for e in store.entries("2026-12", "Transport"))
