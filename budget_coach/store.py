"""The spending data the agent works on: entries, budgets and a shopping list, kept in SQLite.

Amounts are whole Uganda shillings in integer columns, so nothing is rounded by floating point.
"""
from __future__ import annotations

import calendar
import sqlite3
from dataclasses import dataclass
from datetime import date

EXPENSE_CATEGORIES = [
    "Food", "Transport", "Rent", "Utilities", "Airtime & data", "Home setup",
    "Health", "Family", "Fun", "Savings", "Other",
]
INCOME_CATEGORIES = ["Salary", "Side income", "Gift", "Other income"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS entry (
    id       INTEGER PRIMARY KEY,
    day      TEXT    NOT NULL,
    amount   INTEGER NOT NULL CHECK (amount > 0),
    kind     TEXT    NOT NULL CHECK (kind IN ('expense', 'income')),
    category TEXT    NOT NULL,
    note     TEXT    NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS entry_day ON entry(day);
CREATE TABLE IF NOT EXISTS budget (
    month    TEXT    NOT NULL,
    category TEXT    NOT NULL,
    amount   INTEGER NOT NULL CHECK (amount >= 0),
    PRIMARY KEY (month, category)
);
CREATE TABLE IF NOT EXISTS shop_item (
    id       INTEGER PRIMARY KEY,
    month    TEXT    NOT NULL,
    name     TEXT    NOT NULL,
    estimate INTEGER CHECK (estimate IS NULL OR estimate > 0),
    bought   INTEGER NOT NULL DEFAULT 0
);
"""


def month_of(d: date) -> str:
    return d.strftime("%Y-%m")


def month_bounds(month: str) -> tuple[date, date]:
    year, mon = (int(p) for p in month.split("-"))
    return date(year, mon, 1), date(year, mon, calendar.monthrange(year, mon)[1])


def previous_month(month: str) -> str:
    first, _ = month_bounds(month)
    prev = date.fromordinal(first.toordinal() - 1)
    return month_of(prev)


def ugx(amount: int) -> str:
    return f"UGX {amount:,}"


@dataclass
class Entry:
    id: int
    day: str
    amount: int
    kind: str
    category: str
    note: str


class Store:
    def __init__(self, path: str = ":memory:"):
        # The web UI reads from one thread while the agent writes from another.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def is_empty(self) -> bool:
        return self.db.execute("SELECT COUNT(*) FROM entry").fetchone()[0] == 0

    # entries
    def add_entry(self, day: date, amount: int, kind: str, category: str, note: str = "") -> int:
        with self.db:
            cur = self.db.execute(
                "INSERT INTO entry(day, amount, kind, category, note) VALUES (?, ?, ?, ?, ?)",
                (day.isoformat(), amount, kind, category, note),
            )
        return cur.lastrowid

    def entries(self, month: str, category: str | None = None, text: str | None = None,
                limit: int = 50) -> list[Entry]:
        first, last = month_bounds(month)
        sql = "SELECT * FROM entry WHERE day BETWEEN ? AND ?"
        args: list = [first.isoformat(), last.isoformat()]
        if category:
            sql += " AND category = ?"
            args.append(category)
        if text:
            sql += " AND note LIKE ?"
            args.append(f"%{text}%")
        sql += " ORDER BY day DESC, id DESC LIMIT ?"
        args.append(limit)
        return [Entry(**dict(r)) for r in self.db.execute(sql, args)]

    def totals(self, month: str) -> dict[tuple[str, str], int]:
        """Sum per (kind, category) for a month."""
        first, last = month_bounds(month)
        rows = self.db.execute(
            "SELECT kind, category, SUM(amount) AS total FROM entry"
            " WHERE day BETWEEN ? AND ? GROUP BY kind, category",
            (first.isoformat(), last.isoformat()),
        )
        return {(r["kind"], r["category"]): r["total"] for r in rows}

    # budgets
    def set_budget(self, month: str, category: str, amount: int) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO budget(month, category, amount) VALUES (?, ?, ?)"
                " ON CONFLICT(month, category) DO UPDATE SET amount = excluded.amount",
                (month, category, amount),
            )

    def budgets(self, month: str) -> dict[str, int]:
        rows = self.db.execute("SELECT category, amount FROM budget WHERE month = ?", (month,))
        return {r["category"]: r["amount"] for r in rows}

    # shopping list
    def add_shop_item(self, month: str, name: str, estimate: int | None) -> int:
        with self.db:
            cur = self.db.execute(
                "INSERT INTO shop_item(month, name, estimate) VALUES (?, ?, ?)",
                (month, name, estimate),
            )
        return cur.lastrowid

    def shop_items(self, month: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT id, name, estimate, bought FROM shop_item WHERE month = ? ORDER BY id", (month,)
        )
        return [{**dict(r), "bought": bool(r["bought"])} for r in rows]
