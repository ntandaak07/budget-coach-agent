"""The tools the agent can call.

The model never does the arithmetic: every figure it quotes comes from one of these tools.
Tools that change data are marked `writes`, and the agent asks the person before running them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

from .store import (
    EXPENSE_CATEGORIES, INCOME_CATEGORIES, Store, month_bounds, month_of, previous_month, ugx,
)

MONTH = {"type": "string", "description": "Month as YYYY-MM.", "pattern": r"^\d{4}-\d{2}$"}
MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class ToolError(Exception):
    """A problem the model can fix, such as a bad argument. Sent back to it as an error result."""


@dataclass
class Tool:
    name: str
    description: str
    properties: dict[str, dict]
    run: Callable[[dict], Any]
    writes: bool = False
    describe: Callable[[dict], str] | None = None  # how a write is put to the person for approval

    @property
    def input_schema(self) -> dict:
        # Every property is required; optional ones accept null. This keeps the schema valid
        # for strict tool use, where the model must fill in every field.
        return {
            "type": "object",
            "properties": self.properties,
            "required": list(self.properties),
            "additionalProperties": False,
        }


def _nullable(schema: dict) -> dict:
    kind = schema["type"]
    return {**schema, "type": [kind, "null"]}


def validate(schema: dict, args: Any) -> dict:
    """A small JSON-schema check, enough for these tools: types, enums, patterns, minimums."""
    if not isinstance(args, dict):
        raise ToolError("Arguments must be a JSON object.")
    props = schema["properties"]
    unknown = set(args) - set(props)
    if unknown:
        raise ToolError(f"Unknown argument(s): {', '.join(sorted(unknown))}.")
    clean = {}
    for name, spec in props.items():
        value = args.get(name)
        types = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
        if value is None:
            if "null" not in types:
                raise ToolError(f"'{name}' is required.")
            clean[name] = None
            continue
        if "integer" in types and isinstance(value, float) and value.is_integer():
            value = int(value)  # some local models send 25000.0
        ok = (
            ("string" in types and isinstance(value, str))
            or ("integer" in types and isinstance(value, int) and not isinstance(value, bool))
        )
        if not ok:
            raise ToolError(f"'{name}' must be {' or '.join(t for t in types if t != 'null')}.")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolError(f"'{name}' must be one of: {', '.join(spec['enum'])}.")
        if "minimum" in spec and value < spec["minimum"]:
            raise ToolError(f"'{name}' must be at least {spec['minimum']}.")
        if "maximum" in spec and value > spec["maximum"]:
            raise ToolError(f"'{name}' must be at most {spec['maximum']}.")
        if "pattern" in spec and not re.match(spec["pattern"], value):
            raise ToolError(f"'{name}' is not in the expected format ({spec['description']}).")
        clean[name] = value
    return clean


class Toolbox:
    def __init__(self, store: Store, today: date):
        self.store = store
        self.today = today
        amount = {"type": "integer", "minimum": 1, "maximum": 1_000_000_000,
                  "description": "Whole Uganda shillings, no decimals."}
        expense_cat = {"type": "string", "enum": EXPENSE_CATEGORIES}
        income_cat = {"type": "string", "enum": INCOME_CATEGORIES}
        any_cat = {"type": "string", "enum": EXPENSE_CATEGORIES + INCOME_CATEGORIES}
        self.tools = {t.name: t for t in [
            Tool("month_summary",
                 "Income, spending, net and every expense category against its budget for one "
                 "month, with how much is left per day until month end. Start here for most questions.",
                 {"month": MONTH}, self._month_summary),
            Tool("list_entries",
                 "Individual income and expense entries for a month, newest first. Filter by "
                 "category and/or a word in the note.",
                 {"month": MONTH, "category": _nullable(any_cat),
                  "note_contains": _nullable({"type": "string"}),
                  "limit": _nullable({"type": "integer", "minimum": 1, "maximum": 200})},
                 self._list_entries),
            Tool("compare_months",
                 "Spending per month for the last few months, ending at the given month, either in "
                 "total or for one category. Use it for trends ('am I spending more on transport?').",
                 {"month": MONTH, "months": {"type": "integer", "minimum": 2, "maximum": 12},
                  "category": _nullable(expense_cat)},
                 self._compare_months),
            Tool("shopping_list", "The planned purchases for a month, with estimates.",
                 {"month": MONTH}, self._shopping_list),
            Tool("plan_purchases",
                 "Works out which open shopping-list items fit in what is left of a category's "
                 "budget, in list order, and which do not. Use it before advising what to buy.",
                 {"month": MONTH, "category": expense_cat}, self._plan_purchases),
            Tool("add_expense", "Records money spent. The person is asked to confirm first.",
                 {"amount": amount, "category": expense_cat,
                  "note": _nullable({"type": "string", "description": "What it was for, if the person said; otherwise null. Do not ask for one."}),
                  "day": _nullable({"type": "string", "description": "YYYY-MM-DD; null for today."})},
                 self._add_expense, writes=True,
                 describe=lambda a: f"Record {ugx(a['amount'])} spent on {a['category']}"
                                    + (f" ({a['note']})" if a["note"] else "")
                                    + f" on {a['day'] or self.today.isoformat()}"),
            Tool("add_income", "Records money received: salary, side income, a gift. Confirmed first.",
                 {"amount": amount, "category": income_cat,
                  "note": _nullable({"type": "string", "description": "Where it came from, if the person said; otherwise null."}),
                  "day": _nullable({"type": "string", "description": "YYYY-MM-DD; null for today."})},
                 self._add_income, writes=True,
                 describe=lambda a: f"Record {ugx(a['amount'])} received as {a['category']}"
                                    + (f" ({a['note']})" if a["note"] else "")
                                    + f" on {a['day'] or self.today.isoformat()}"),
            Tool("set_budget", "Sets the budget for one expense category in a month. Confirmed first.",
                 {"month": MONTH, "category": expense_cat,
                  "amount": {**amount, "minimum": 0}},
                 self._set_budget, writes=True,
                 describe=lambda a: f"Set the {a['category']} budget for {a['month']} to {ugx(a['amount'])}"),
            Tool("add_shopping_item", "Adds an item to a month's shopping list. Confirmed first.",
                 {"month": MONTH, "name": {"type": "string"}, "estimate": _nullable(amount)},
                 self._add_shopping_item, writes=True,
                 describe=lambda a: f"Add '{a['name']}'"
                                    + (f" (about {ugx(a['estimate'])})" if a["estimate"] else "")
                                    + f" to the {a['month']} shopping list"),
        ]}

    def specs(self) -> list[Tool]:
        return list(self.tools.values())

    def prepare(self, name: str, args: Any) -> tuple[Tool, dict]:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError(f"There is no tool called '{name}'.")
        clean = validate(tool.input_schema, args)
        if "month" in clean and clean["month"] and not MONTH_RE.match(clean["month"]):
            raise ToolError("'month' must be a real month, YYYY-MM.")
        return tool, clean

    def run(self, tool: Tool, args: dict) -> str:
        return json.dumps(tool.run(args), ensure_ascii=False)

    # read tools
    def _month_summary(self, a: dict) -> dict:
        month = a["month"]
        totals = self.store.totals(month)
        budgets = self.store.budgets(month)
        income = sum(v for (kind, _), v in totals.items() if kind == "income")
        spent = sum(v for (kind, _), v in totals.items() if kind == "expense")
        categories = []
        for cat in EXPENSE_CATEGORIES:
            s, b = totals.get(("expense", cat), 0), budgets.get(cat)
            if s or b is not None:
                row = {"category": cat, "spent": s, "budget": b}
                if b is not None:
                    row["left"] = b - s
                    row["over_budget"] = s > b
                categories.append(row)
        first, last = month_bounds(month)
        summary = {"month": month, "income": income, "spent": spent, "net": income - spent,
                   "categories": categories}
        if first <= self.today <= last:
            days_left = (last - self.today).days + 1
            summary["days_left_including_today"] = days_left
            summary["per_day_left"] = max(income - spent, 0) // days_left
        return summary

    def _list_entries(self, a: dict) -> dict:
        rows = self.store.entries(a["month"], a["category"], a["note_contains"], a["limit"] or 30)
        return {"month": a["month"], "count": len(rows),
                "entries": [{"day": e.day, "amount": e.amount, "kind": e.kind,
                             "category": e.category, "note": e.note} for e in rows]}

    def _compare_months(self, a: dict) -> dict:
        months, m = [], a["month"]
        for _ in range(a["months"]):
            months.append(m)
            m = previous_month(m)
        rows = []
        for m in reversed(months):
            totals = self.store.totals(m)
            if a["category"]:
                value = totals.get(("expense", a["category"]), 0)
            else:
                value = sum(v for (kind, _), v in totals.items() if kind == "expense")
            rows.append({"month": m, "spent": value})
        return {"category": a["category"] or "all spending", "months": rows,
                "note": "The current month may be incomplete." if a["month"] == month_of(self.today) else None}

    def _shopping_list(self, a: dict) -> dict:
        items = self.store.shop_items(a["month"])
        open_items = [i for i in items if not i["bought"]]
        return {"month": a["month"], "items": items,
                "open_estimate_total": sum(i["estimate"] or 0 for i in open_items),
                "open_unpriced": [i["name"] for i in open_items if i["estimate"] is None]}

    def _plan_purchases(self, a: dict) -> dict:
        month, cat = a["month"], a["category"]
        budget = self.store.budgets(month).get(cat)
        if budget is None:
            raise ToolError(f"There is no {cat} budget for {month}. Ask whether to set one.")
        spent = self.store.totals(month).get(("expense", cat), 0)
        left = budget - spent
        fits, does_not_fit, unpriced, running = [], [], [], 0
        for item in self.store.shop_items(month):
            if item["bought"]:
                continue
            if item["estimate"] is None:
                unpriced.append(item["name"])
            elif running + item["estimate"] <= left:
                running += item["estimate"]
                fits.append({"name": item["name"], "estimate": item["estimate"], "running_total": running})
            else:
                does_not_fit.append({"name": item["name"], "estimate": item["estimate"]})
        return {"month": month, "category": cat, "budget": budget, "already_spent": spent,
                "left": left, "fits": fits, "fits_total": running, "left_after": left - running,
                "does_not_fit": does_not_fit, "unpriced": unpriced}

    # write tools
    def _add_entry(self, kind: str, a: dict) -> dict:
        try:
            day = date.fromisoformat(a["day"]) if a["day"] else self.today
        except ValueError:
            raise ToolError("'day' must be a date, YYYY-MM-DD.")
        if day > self.today:
            raise ToolError("That date is in the future.")
        entry_id = self.store.add_entry(day, a["amount"], kind, a["category"], (a["note"] or "").strip())
        return {"saved": True, "entry_id": entry_id, "day": day.isoformat()}

    def _add_expense(self, a: dict) -> dict:
        return self._add_entry("expense", a)

    def _add_income(self, a: dict) -> dict:
        return self._add_entry("income", a)

    def _set_budget(self, a: dict) -> dict:
        self.store.set_budget(a["month"], a["category"], a["amount"])
        return {"saved": True}

    def _add_shopping_item(self, a: dict) -> dict:
        name = a["name"].strip()
        if not name:
            raise ToolError("'name' is empty.")
        return {"saved": True, "item_id": self.store.add_shop_item(a["month"], name, a["estimate"])}
