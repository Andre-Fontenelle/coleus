"""Where a solve is, for the page: the stage, what it is doing, and how long each stage took."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

# The last of the solver's 12 steps in each stage that the page shows: matrices, constraints, modes, results.
LAST_STEPS = (4, 7, 8, 12)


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
            if phase == "SUBCASE":  # its matrices are ready: its own, or those of an earlier subcase
                self._begun += 1
                stage = 1
            else:
                stage = next(i for i, last in enumerate(LAST_STEPS) if step <= last)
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
                "stage": self._stage,
                "seconds": seconds,  # per stage; None if it has not started
                "step": step,
                "phase": phase,
                "detail": detail,
                "subcase": self._subcase,
                "subcases": self._subcases,
            }
