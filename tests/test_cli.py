import builtins

from budget_coach import cli


def test_confirm_treats_end_of_input_as_no(monkeypatch):
    def eof(prompt=""):
        raise EOFError
    monkeypatch.setattr(builtins, "input", eof)
    assert cli._confirm("Record UGX 1,000") is False


def test_confirm_needs_an_explicit_yes(monkeypatch):
    for typed, expected in [("y", True), ("YES", True), ("", False), ("n", False), ("ok", False)]:
        monkeypatch.setattr(builtins, "input", lambda prompt="": typed)
        assert cli._confirm("Record UGX 1,000") is expected
