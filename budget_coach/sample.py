"""Made-up sample data: three months of a young professional's money in Kampala."""
from __future__ import annotations

import random
from datetime import date, timedelta

from .store import Store, month_bounds, month_of, previous_month

BUDGETS = {
    "Food": 300_000, "Transport": 150_000, "Rent": 350_000, "Utilities": 80_000,
    "Airtime & data": 60_000, "Home setup": 400_000, "Fun": 100_000, "Savings": 200_000,
}

SHOPPING = [
    ("Mattress", 180_000), ("Gas cylinder", 100_000), ("Curtains", 45_000),
    ("Saucepans", 40_000), ("Bedsheets", 50_000), ("Extension cable", 25_000),
    ("Plates and cups", 20_000), ("Doormat", None),
]


def seed(store: Store, today: date, seed: int = 7) -> None:
    rng = random.Random(seed)
    month = month_of(today)
    months = [previous_month(previous_month(month)), previous_month(month), month]
    for i, m in enumerate(months):
        first, last = month_bounds(m)
        last = min(last, today)
        store.add_entry(first, 1_800_000, "income", "Salary", "Monthly salary")
        if i == 1:
            store.add_entry(first + timedelta(days=17), 250_000, "income", "Side income", "Website job")
        store.add_entry(first + timedelta(days=1), 350_000, "expense", "Rent", "Rent")
        store.add_entry(first + timedelta(days=4), 200_000, "expense", "Savings", "Savings transfer")
        store.add_entry(first + timedelta(days=2), 60_000, "expense", "Utilities", "Electricity tokens")
        store.add_entry(first + timedelta(days=9), 22_000, "expense", "Utilities", "Water bill")
        day = first
        while day <= last:
            if rng.random() < 0.8:
                store.add_entry(day, rng.choice([5_000, 7_000, 8_000, 10_000, 12_000]),
                                "expense", "Food", rng.choice(["Lunch", "Rolex and tea", "Groceries"]))
            if day.weekday() < 5:
                # Transport creeps up month by month, so there is a trend to find.
                fare = rng.choice([3_000, 4_000, 5_000]) + 1_000 * i
                store.add_entry(day, fare, "expense", "Transport", "Boda to work")
            if day.day in (3, 18):
                store.add_entry(day, 25_000, "expense", "Airtime & data", "Data bundle")
            if day.weekday() == 5 and rng.random() < 0.5:
                store.add_entry(day, rng.choice([20_000, 30_000, 45_000]), "expense", "Fun", "Weekend out")
            day += timedelta(days=1)
        for cat, amount in BUDGETS.items():
            store.set_budget(m, cat, amount)

    store.add_entry(today - timedelta(days=min(today.day - 1, 2)), 150_000, "expense",
                    "Home setup", "Bed frame")
    for name, estimate in SHOPPING:
        store.add_shop_item(month, name, estimate)
