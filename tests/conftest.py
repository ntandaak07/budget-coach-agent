from datetime import date

import pytest

from budget_coach.sample import seed
from budget_coach.store import Store
from budget_coach.tools import Toolbox

TODAY = date(2026, 12, 24)


@pytest.fixture
def store():
    s = Store()
    seed(s, TODAY)
    return s


@pytest.fixture
def toolbox(store):
    return Toolbox(store, TODAY)
