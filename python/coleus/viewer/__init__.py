"""Browser viewer for .bdf models and SOL 103 results of the Rust solver.

    import coleus
    coleus.viewer.show("wing.bdf")                             # the model only, not solved
    coleus.viewer.show(coleus.run_bdf_file("wing.bdf"))   # with its modes

A sweep over material properties can also be kept in a folder, to show it again later:

    model = coleus.read_bdf_file("wing.bdf")
    sweep = model.sweep({"MAT1 1": {"E": (7e9, 7e11)}})
    coleus.viewer.show(sweep)
    coleus.viewer.save_sweep(sweep, "wing_sweep")
    coleus.viewer.show("wing_sweep")
"""
from __future__ import annotations

import copy
import os
import threading
import webbrowser
from pathlib import Path
from typing import Any

from ._history import as_python
from ._server import Subcase, ViewerServer, file_name, solved_subcases
from ._sweep import Sweep

__all__ = ["Viewer", "save_sweep", "show"]


class Viewer:
    """A running viewer. Use as a context manager, or call `close()` when done."""

    def __init__(self, server: ViewerServer) -> None:
        self._server = server
        self._closed = threading.Event()
        self._thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.1}, name="coleus-viewer", daemon=True
        )
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/"

    @property
    def settings(self) -> dict[str, Any]:
        """The changes made in the page so far, for `Model.solve` or `Model.sweep`. A copy."""
        return copy.deepcopy(self._server.solver.settings)

    def close(self) -> None:
        """Stop serving. Pages that are still open stop loading new data."""
        if self._closed.is_set():
            return
        self._closed.set()
        self._server.solver.close()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def wait(self) -> None:
        """Block until `close()` is called from another thread, or Ctrl-C."""
        # A wait without a timeout cannot be interrupted on Windows.
        while not self._closed.wait(0.5):
            pass

    def __enter__(self) -> Viewer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<coleus.viewer.Viewer {'closed' if self._closed.is_set() else self.url}>"


def _sweep(results: object) -> Sweep | None:
    from .. import _core

    if isinstance(results, _core.SweepResult):
        return Sweep.of(results)
    if isinstance(results, (str, os.PathLike)) and Path(results).is_dir():
        return Sweep.load(Path(results))
    return None


def _subcases(results: object) -> list[Subcase]:
    from .. import _core

    if isinstance(results, (str, os.PathLike)):
        path = Path(results)
        return [Subcase(1, "", _core.read_bdf_file(path), path.name)]
    if isinstance(results, (_core.Sol103Result, _core.Model)):
        return [Subcase(1, "", results, file_name(results))]
    if isinstance(results, _core.SubcaseResult):
        results = [results]
    if not isinstance(results, (list, tuple)) or not all(
        isinstance(r, _core.SubcaseResult) for r in results
    ):
        raise TypeError(
            "show() takes the path of a .bdf file or saved sweep, a Sol103Result, a SweepResult, "
            "or the list returned by run_bdf_file / run_bdf_str; "
            f"got {type(results).__name__}"
        )
    if not results:
        raise ValueError("no subcases to show")
    return solved_subcases(results)


def show(results: object, *, block: bool = True, open_browser: bool = True) -> Viewer | None:
    """Show a model or SOL 103 results in the browser, served from a free port on 127.0.0.1.

    `results` is one `Sol103Result`, or the list from `run_bdf_file` / `run_bdf_str`. Given the
    path of a .bdf file, or a `Model` from `read_bdf_file` / `read_bdf_str`, it shows the model
    without solving it, which can then be done from the page. A `SweepResult`, or a folder from
    `save_sweep`, opens with charts of its frequencies.
    By default this blocks until Ctrl-C, and then prints the changes made in the page as Python code.
    With `block=False` it returns a `Viewer` with `.url`, `.settings` for these changes and `.close()`;
    the viewer also stops when the Python process ends.
    """
    sweep = _sweep(results)
    server = ViewerServer(sweep.subcases(), sweep.info()) if sweep else ViewerServer(_subcases(results))
    return _run(server, block, open_browser)


def save_sweep(sweep: object, folder: str | os.PathLike[str]) -> None:
    """Save what the viewer shows of a `SweepResult`, for `show(folder)`: frequencies and mode
    shapes, but not strain energies or other results."""
    found = _sweep(sweep)
    if found is None or found.live is None:
        raise TypeError(f"save_sweep() takes a SweepResult; got {type(sweep).__name__}")
    found.save(Path(folder))


def _run(server: ViewerServer, block: bool, open_browser: bool) -> Viewer | None:
    viewer = Viewer(server)
    if open_browser:
        webbrowser.open(viewer.url)
    if not block:
        return viewer
    print(f"Viewer running at {viewer.url} (Ctrl-C to stop)", flush=True)
    solver = server.solver
    before = solver.settings
    try:
        viewer.wait()
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()
        # Nobody can ask for them any more.
        if solver.settings != before:
            print(f"\nThe changes made in the viewer:\n\n{as_python(solver.settings, solver.path)}", flush=True)
    return None
