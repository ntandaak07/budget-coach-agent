import json
from datetime import date

import pytest

from budget_coach.store import Store
from budget_coach.tools import ToolError, Toolbox


def call(toolbox, name, **args):
    tool, clean = toolbox.prepare(name, args)
    return json.loads(toolbox.run(tool, clean))


def test_month_summary_adds_up(toolbox):
    s = call(toolbox, "month_summary", month="2026-12")
    assert s["net"] == s["income"] - s["spent"]
    assert sum(c["spent"] for c in s["categories"]) == s["spent"]
    home = next(c for c in s["categories"] if c["category"] == "Home setup")
    assert home == {"category": "Home setup", "spent": 150_000, "budget": 400_000,
                    "left": 250_000, "over_budget": False}
    assert s["days_left_including_today"] == 8  # 24th to 31st
    assert s["per_day_left"] == s["net"] // 8


def test_past_month_has_no_daily_allowance(toolbox):
    assert "per_day_left" not in call(toolbox, "month_summary", month="2026-11")


def test_plan_purchases_fills_in_list_order_and_skips_what_does_not_fit():
    store = Store()
    store.set_budget("2026-12", "Home setup", 300_000)
    store.add_entry(date(2026, 12, 2), 100_000, "expense", "Home setup", "Bed")
    for name, est in [("Mattress", 150_000), ("Gas", 80_000), ("Mat", 40_000), ("Rug", None)]:
        store.add_shop_item("2026-12", name, est)
    plan = call(Toolbox(store, date(2026, 12, 10)), "plan_purchases",
                month="2026-12", category="Home setup")
    assert plan["left"] == 200_000
    assert [i["name"] for i in plan["fits"]] == ["Mattress", "Mat"]
    assert plan["fits_total"] == 190_000 and plan["left_after"] == 10_000
    assert plan["does_not_fit"] == [{"name": "Gas", "estimate": 80_000}]
    assert plan["unpriced"] == ["Rug"]


def test_plan_without_budget_is_a_tool_error(toolbox):
    tool, args = toolbox.prepare("plan_purchases", {"month": "2026-12", "category": "Health"})
    with pytest.raises(ToolError, match="no Health budget"):
        toolbox.run(tool, args)


def test_compare_months_is_oldest_first(toolbox):
    r = call(toolbox, "compare_months", month="2026-12", months=3, category="Transport")
    assert [m["month"] for m in r["months"]] == ["2026-10", "2026-11", "2026-12"]


def test_list_entries_filters(toolbox):
    r = call(toolbox, "list_entries", month="2026-12", category="Rent", note_contains=None, limit=None)
    assert r["count"] == 1 and r["entries"][0]["amount"] == 350_000


@pytest.mark.parametrize("args, message", [
    ({"month": "2026-12"}, "'category' is required"),
    ({"month": "2026-13", "category": "Food"}, "real month"),
    ({"month": "Dec", "category": "Food"}, "expected format"),
    ({"month": "2026-12", "category": "Beer"}, "must be one of"),
    ({"month": "2026-12", "category": "Food", "x": 1}, "Unknown argument"),
])
def test_bad_arguments_are_refused(toolbox, args, message):
    with pytest.raises(ToolError, match=message):
        toolbox.prepare("plan_purchases", args)


def test_amounts_must_be_whole_positive_shillings(toolbox):
    base = {"category": "Food", "note": "x", "day": None}
    with pytest.raises(ToolError, match="at least 1"):
        toolbox.prepare("add_expense", {**base, "amount": 0})
    with pytest.raises(ToolError, match="integer"):
        toolbox.prepare("add_expense", {**base, "amount": 10.5})
    with pytest.raises(ToolError, match="integer"):
        toolbox.prepare("add_expense", {**base, "amount": "10000"})
    _, clean = toolbox.prepare("add_expense", {**base, "amount": 10000.0})
    assert clean["amount"] == 10000 and isinstance(clean["amount"], int)


def test_future_expense_is_refused(toolbox):
    tool, args = toolbox.prepare("add_expense", {"amount": 5000, "category": "Food",
                                                 "note": "x", "day": "2026-12-30"})
    with pytest.raises(ToolError, match="future"):
        toolbox.run(tool, args)


def test_unknown_tool(toolbox):
    with pytest.raises(ToolError, match="no tool called"):
        toolbox.prepare("delete_everything", {})


def test_schemas_are_closed_and_fully_required(toolbox):
    for tool in toolbox.specs():
        schema = tool.input_schema
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
