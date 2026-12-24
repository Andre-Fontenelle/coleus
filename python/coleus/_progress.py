"""Where a solve is, for the viewer and the terminal: the stage, what it is doing, and the time of each stage."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

STAGES = ("Build the matrices", "Constraints and reduction", "Find the modes", "Recover shapes, forces and stresses")
# The last of the solver's 12 steps in each stage.
LAST_STEPS = (4, 7, 8, 12)
STEPS = (
    "Starting", "Numbering the degrees of freedom", "Element matrices and assembly", "Mass properties",
    "Rigid elements and MPCs", "Singularities and SPCs", "Static reduction", "Rigid-body check", "Preparing the search",
    "Normalizing the modes", "Shapes of the whole model", "Forces, stresses and effective mass", "Collecting the results",
)


def stage_of(step: int, phase: str) -> int:
    # At "SUBCASE" the matrices are ready: its own, or those of an earlier subcase.
    return 1 if phase == "SUBCASE" else next(i for i, last in enumerate(LAST_STEPS) if step <= last)


def activity(step: int, detail: str) -> str:
    """What the solver is doing. Only the search for the modes describes itself in words."""
    return detail if step == 8 and "modes found" in detail else STEPS[step]


def duration(seconds: float) -> str:
    """As in `3.2 s`, `48 s`, `3 min 05 s` or `1 h 04 min`."""
    if seconds < 9.95:
        return f"{seconds:.1f} s"
    s = round(seconds)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02} s"
    return f"{s // 3600} h {s % 3600 // 60:02} min"


class Progress:
    """The `progress` callback of a solve. The page can ask for `state` from another thread."""

    def __init__(self, subcases: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._subcases = subcases
        self._clock = clock
        self._lock = threading.Lock()
        self._start = self._since = clock()
        self._stage = 0
        self._seconds: list[float | None] = [None] * len(LAST_STEPS)
        self._subcase = 1
        self._begun = 0  # subcases whose matrices are ready
        self._last: tuple[int, str, str, float] = (0, "", "", 0.0)

    def __call__(self, step: int, phase: str, detail: str, fraction: float) -> None:
        with self._lock:
            stage = stage_of(step, phase)
            self._begun += phase == "SUBCASE"
            self._subcase = self._begun + 1 if stage == 0 else self._begun or 1
            if stage != self._stage:
                now = self._clock()
                self._seconds[self._stage] = now - self._since
                # The next subcase goes through these stages again.
                self._seconds[stage:] = [None] * (len(LAST_STEPS) - stage)
                self._stage, self._since = stage, now
            self._last = step, phase, detail, fraction

    def state(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            seconds = list(self._seconds)
            seconds[self._stage] = now - self._since
            step, phase, detail, fraction = self._last
            return {
                "fraction": fraction,
                "elapsed": now - self._start,
                "time": duration(now - self._start),
                "stage": self._stage,
                "seconds": seconds,  # per stage; None if it has not started
                # The same as text, with the names; empty if it has not started.
                "stages": [(name, "" if s is None else duration(s)) for name, s in zip(STAGES, seconds)],
                "doing": activity(step, detail),
                "step": step,
                "phase": phase,
                "detail": detail,
                "subcase": self._subcase,
                "subcases": self._subcases,
            }
