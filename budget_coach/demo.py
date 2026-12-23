"""`--demo`: the real agent loop and tools, with a scripted model standing in for the language model.

It shows what the agent does without a key or a local model. The questions are fixed; the
answers are built from what the tools actually return.
"""
from __future__ import annotations

import json

from .models.base import AssistantTurn, ToolCall, ToolResults, Turn
from .models.scripted import ScriptedModel
from .store import ugx


def _results(turns: list[Turn]) -> dict[str, dict]:
    last = next(t for t in reversed(turns) if isinstance(t, ToolResults))
    return {r.name: (json.loads(r.content) if not r.is_error and r.content.startswith("{")
                     else {"text": r.content}) for r in last.results}


def script(month: str) -> tuple[list[str], ScriptedModel]:
    questions = [
        "Can I afford the rest of my move-in list this month?",
        "Is my transport spending going up?",
        "I just paid 12,000 for a boda to town. Record it.",
    ]

    def afford(turns):
        plan = _results(turns)["plan_purchases"]
        lines = [f"You have {ugx(plan['left'])} left in Home setup "
                 f"({ugx(plan['already_spent'])} of {ugx(plan['budget'])} spent)."]
        if plan["fits"]:
            lines.append("These fit, in list order: " + ", ".join(
                f"{i['name']} ({ugx(i['estimate'])})" for i in plan["fits"])
                + f", leaving {ugx(plan['left_after'])}.")
        if plan["does_not_fit"]:
            lines.append("These don't fit this month: " + ", ".join(
                f"{i['name']} ({ugx(i['estimate'])})" for i in plan["does_not_fit"]) + ".")
        if plan["unpriced"]:
            lines.append("No price yet for: " + ", ".join(plan["unpriced"]) + ".")
        return AssistantTurn("\n".join(lines))

    def trend(turns):
        rows = _results(turns)["compare_months"]["months"]
        listed = ", ".join(f"{r['month']}: {ugx(r['spent'])}" for r in rows)
        up = rows[-2]["spent"] > rows[0]["spent"]
        return AssistantTurn(
            f"Transport by month: {listed}.\n"
            + ("Yes, it went up each full month. This month isn't over yet, so compare it at month end."
               if up else "No, it isn't rising."))

    def recorded(turns):
        r = _results(turns)["add_expense"]
        if r.get("saved"):
            return AssistantTurn(f"Recorded UGX 12,000 for Transport on {r['day']}.")
        return AssistantTurn("OK, I didn't record it.")

    model = ScriptedModel([
        AssistantTurn("Let me check your budget and list.", [
            ToolCall("d1", "month_summary", {"month": month}),
            ToolCall("d2", "plan_purchases", {"month": month, "category": "Home setup"}),
        ]),
        afford,
        AssistantTurn("", [ToolCall("d3", "compare_months",
                                    {"month": month, "months": 3, "category": "Transport"})]),
        trend,
        AssistantTurn("", [ToolCall("d4", "add_expense", {
            "amount": 12000, "category": "Transport", "note": "Boda to town", "day": None})]),
        recorded,
    ])
    return questions, model
