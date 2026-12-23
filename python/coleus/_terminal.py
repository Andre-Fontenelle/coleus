"""What `verbose=True` prints: the stages of a solve, with their times and the modes found so far."""
from __future__ import annotations

import re
import shutil
import sys
import time
from collections.abc import Callable
from typing import TextIO

from ._progress import STAGES, activity, duration, stage_of

REDRAW = 0.1  # seconds between two updates of the line in a terminal
LOG_EVERY = 10.0  # and between two lines on the same stage in a file or notebook
WIDTH = 36  # of the names


class Terminal:
    """The extension calls it with each report of the solver, and `tick` all the time in between.

    In a terminal the last line is updated in place. Files and notebooks only get new lines.
    """

    def __init__(self, out: TextIO | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self._out = sys.stdout if out is None else out  # None without a console on Windows
        self._clock = clock
        self._start = self._since = self._drawn = clock()
        self._stage = -1  # reading the file, until the first report
        self._doing = self._logged = ""
        self._fraction = 0.0
        self._modes = ""
        self._length = 0  # of the line that is updated in place
        self._live = self._out is not None and self._out.isatty()
        try:
            "✓●✗".encode(getattr(self._out, "encoding", None) or "ascii")
            self._marks = "✓●✗"
        except (UnicodeError, LookupError):
            self._marks = "+>x"

    def __call__(self, step: int, phase: str, detail: str, fraction: float) -> None:
        if phase == "MODERS":
            self._modes = f"{detail} found"
        stage = stage_of(step, phase)
        if stage != self._stage:
            self._finish()
            self._stage, self._since = stage, self._clock()
        if phase == "SUBCASE" and re.search(r"\), \d+ of \d+$", detail):  # there are several
            self._line(detail)
        self._doing, self._fraction = activity(step, detail), fraction

    def tick(self) -> None:
        now = self._clock()
        if self._live:
            if now - self._drawn >= REDRAW:
                self._drawn = now
                # Not in columns, so that all of it fits into 80 characters.
                line = f"{self._marks[1]} {self._name()}  {duration(now - self._since)}  {100 * self._fraction:.0f} %  {self._doing}".rstrip()
                # One that is wider than the terminal could not be replaced.
                line = line[: max(shutil.get_terminal_size().columns - 1, 1)]
                self._write("\r" + line.ljust(self._length))
                self._length = len(line)
        elif now - self._drawn >= LOG_EVERY and self._doing != self._logged:
            self._drawn, self._logged = now, self._doing
            self._line(self._row(1, self._doing))

    def close(self, solved: bool) -> None:
        if solved:
            self._finish()
        else:
            self._line(self._row(2, self._doing))
        self._line(f"{'Solved in' if solved else 'Stopped after'} {duration(self._clock() - self._start)}")

    def _finish(self) -> None:
        """The present stage is over. A model that was read before needs no line for that."""
        if self._stage >= 0 or self._clock() - self._since >= 0.05:
            self._line(self._row(0, self._modes if self._stage == 2 else ""))

    def _name(self) -> str:
        return STAGES[self._stage] if self._stage >= 0 else "Read the model"

    def _row(self, mark: int, text: str) -> str:
        return f"{self._marks[mark]} {self._name():<{WIDTH}}{duration(self._clock() - self._since):>12}  {text}".rstrip()

    def _line(self, text: str) -> None:
        """A line that stays, in place of the one that is updated."""
        self._write(("\r" if self._length else "") + text.ljust(self._length) + "\n")
        self._length = 0

    def _write(self, text: str) -> None:
        if self._out is None:
            return
        try:
            self._out.write(text)
            self._out.flush()
        except (OSError, ValueError):  # closed, for instance; no reason to lose the solve
            self._out = None
