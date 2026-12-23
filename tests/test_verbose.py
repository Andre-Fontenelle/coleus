"""What `verbose=True` prints."""
from __future__ import annotations

import io
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.rust_only

coleus = pytest.importorskip("coleus")

from coleus._progress import duration  # noqa: E402
from coleus._terminal import Terminal  # noqa: E402
from tests._helpers import make_beam  # noqa: E402

SHELLS = Path(__file__).parent / "decks" / "viewer_shells.bdf"  # three subcases
LINES = SHELLS.with_name("viewer_lines.bdf")


class Tty(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


def test_durations() -> None:
    assert [duration(s) for s in (0, 9.94, 9.96, 59.6, 185, 3599.7, 3840)] == [
        "0.0 s", "9.9 s", "10 s", "1 min 00 s", "3 min 05 s", "1 h 00 min", "1 h 04 min"
    ]


def test_each_entry_point_prints_the_stages(capsys) -> None:
    coleus.run_bdf_file(str(LINES))
    assert capsys.readouterr().out == ""
    model = coleus.read_bdf_file(str(LINES))
    for solve in (
        lambda: coleus.run_bdf_file(str(LINES), verbose=True),
        lambda: coleus.run_bdf_str(LINES.read_text(), verbose=True),
        lambda: model.solve(verbose=True),
    ):
        n = solve()[0].result.n_modes
        lines = [re.sub(r"\s+", " ", line) for line in capsys.readouterr().out.splitlines()]
        assert len(lines) == 5 and "\r" not in "".join(lines)
        assert lines[2].startswith("✓ Find the modes ") and lines[2].endswith(f" s {n} modes found")
        assert lines[4].startswith("Solved in ")


def test_model_in_python_prints_the_stages(capsys) -> None:
    coleus.run_sol103(make_beam(), verbose=True)
    assert "✓ Find the modes" in capsys.readouterr().out


def test_subcases_are_named_and_the_callback_is_still_called(capsys) -> None:
    events = []
    coleus.run_bdf_file(str(SHELLS), verbose=True, progress=lambda *e: events.append(e))
    out = capsys.readouterr().out
    assert [m[1] for m in re.finditer(r"^SUBCASE .*, (\d of \d)$", out, re.M)] == ["1 of 3", "2 of 3", "3 of 3"]
    assert out.count("✓ Find the modes") == 3
    assert events[-1][1] == "DONE"


def test_error_and_cancel_say_where_it_stopped(capsys) -> None:
    def stop(step: int, *_: object) -> None:
        if step == 3:
            raise RuntimeError("enough")

    with pytest.raises(RuntimeError, match="enough"):
        coleus.run_bdf_file(str(LINES), verbose=True, progress=stop)
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2].startswith("✗ ") and lines[-1].startswith("Stopped after ")


def test_line_is_updated_in_place_in_a_terminal(monkeypatch) -> None:
    monkeypatch.setenv("COLUMNS", "60")
    now = 0.0
    out = Tty()
    t = Terminal(out, clock=lambda: now)
    t(8, "READ", "0 of 50 modes found, factorization 1", 0.05)
    out.truncate(0)
    out.seek(0)
    for now in (5.0, 35.0):  # nothing was reported, but the time goes on
        t.tick()
    drawn = out.getvalue().split("\r")[1:]
    assert ["5.0 s" in drawn[0], "35 s" in drawn[1]] == [True, True]
    assert drawn[1] == "● Find the modes  35 s  5 %  0 of 50 modes found, factoriza"
    assert all(len(line) < 60 for line in drawn) and "\n" not in out.getvalue()
    t(9, "MODERS", "50 modes", 0.96)
    assert out.getvalue().split("\r")[-1].rstrip() == "✓ Find the modes".ljust(38) + "35 s".rjust(12) + "  50 modes found"
    # Nothing is left of the longer line below it.
    assert len(out.getvalue().split("\r")[-1].rstrip("\n")) >= len(drawn[-1])


def test_file_gets_a_line_now_and_then() -> None:
    now = 0.0
    out = io.StringIO()  # has no encoding, so it gets plain characters
    t = Terminal(out, clock=lambda: now)
    t(8, "READ", "0 modes found, factorization 1", 0.05)
    for now in range(1, 40):
        if now == 25:
            t(8, "READ", "7 modes found, shift 1, iteration 4", 0.05)
        t.tick()
    assert [line.split("  ")[-1] for line in out.getvalue().splitlines()] == [
        "0 modes found, factorization 1", "7 modes found, shift 1, iteration 4"
    ]
    assert out.getvalue().startswith("> Find the modes")


def test_closed_output_does_not_stop_the_solve() -> None:
    out = io.StringIO()
    t = Terminal(out)
    out.close()
    t(8, "READ", "", 0.05)
    t(9, "MODERS", "3 modes", 0.96)
    t.tick()
    t.close(True)
