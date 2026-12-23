"""Browser viewer for .bdf models and SOL 103 results of the Rust solver.

    import _nastran_rs, nastran_viewer
    nastran_viewer.show("wing.bdf")                             # the model only, not solved
    nastran_viewer.show(_nastran_rs.run_bdf_file("wing.bdf"))   # with its modes

`show_sweep` does the same for a folder saved by `material-sweep --out`.
"""
from __future__ import annotations

import os
import threading
import webbrowser
from pathlib import Path

from ._server import Subcase, ViewerServer, solved_subcases

__all__ = ["Viewer", "show", "show_sweep"]


class Viewer:
    """A running viewer. Use as a context manager, or call `close()` when done."""

    def __init__(self, server: ViewerServer) -> None:
        self._server = server
        self._closed = threading.Event()
        self._thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.1}, name="nastran-viewer", daemon=True
        )
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/"

    def close(self) -> None:
        """Stop serving. Pages that are still open stop loading new data."""
        if self._closed.is_set():
            return
        self._closed.set()
        self._server.solver.cancel()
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
        return f"<nastran_viewer.Viewer {'closed' if self._closed.is_set() else self.url}>"


def _subcases(results: object) -> list[Subcase]:
    import _nastran_rs

    if isinstance(results, (str, os.PathLike)):
        path = Path(results)
        return [Subcase(1, "", _nastran_rs.read_bdf_file(path), path.name)]
    if isinstance(results, (_nastran_rs.RustSol103Result, _nastran_rs.RustModel)):
        return [Subcase(1, "", results)]
    if isinstance(results, _nastran_rs.RustSubcaseResult):
        results = [results]
    if not isinstance(results, (list, tuple)) or not all(
        isinstance(r, _nastran_rs.RustSubcaseResult) for r in results
    ):
        raise TypeError(
            "show() takes the path of a .bdf file, a RustSol103Result, or the list returned by "
            "run_bdf_file / run_bdf_str; "
            f"got {type(results).__name__}"
        )
    if not results:
        raise ValueError("no subcases to show")
    return solved_subcases(results)


def show(results: object, *, block: bool = True, open_browser: bool = True) -> Viewer | None:
    """Show a model or SOL 103 results in the browser, served from a free port on 127.0.0.1.

    `results` is one `RustSol103Result`, or the list from `run_bdf_file` / `run_bdf_str`. Given the
    path of a .bdf file, or a `RustModel` from `read_bdf_file` / `read_bdf_str`, it shows the model
    without solving it, which can then be done from the page.
    By default this blocks until Ctrl-C. With `block=False` it returns a `Viewer` with `.url`
    and `.close()`; the viewer also stops when the Python process ends.
    """
    return _run(ViewerServer(_subcases(results)), block, open_browser)


def show_sweep(folder: str | Path, *, block: bool = True, open_browser: bool = True) -> Viewer | None:
    """Show a sweep over E and G saved by `material-sweep --out <folder>`. Options as in `show`."""
    from ._sweep import Sweep

    sweep = Sweep(folder)
    return _run(ViewerServer(sweep.subcases(), sweep.info()), block, open_browser)


def _run(server: ViewerServer, block: bool, open_browser: bool) -> Viewer | None:
    viewer = Viewer(server)
    if open_browser:
        webbrowser.open(viewer.url)
    if not block:
        return viewer
    print(f"Viewer running at {viewer.url} (Ctrl-C to stop)", flush=True)
    try:
        viewer.wait()
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()
    return None
