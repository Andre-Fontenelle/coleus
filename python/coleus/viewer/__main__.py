"""`python -m coleus.viewer <deck or saved sweep>`"""
import argparse
import sys
from pathlib import Path

from . import show
from ._server import _plain


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m coleus.viewer",
        description="Solve a deck for its modes and show them in the browser, or show a saved sweep.",
        epilog="A deck that cannot be solved is shown as a model, with its problems.",
    )
    parser.add_argument("path", type=Path, help="a .bdf file, or a folder from save_sweep()")
    parser.add_argument("--no-solve", action="store_true", help="show the model only; it can be solved from the page")
    args = parser.parse_args()
    path: Path = args.path
    if not path.exists():
        parser.error(f"there is no file or folder {path}")
    results: object = path
    try:
        if path.is_file() and not args.no_solve:
            from .. import _core

            try:
                results = _core.run_bdf_file(str(path), verbose=True)
            except (ValueError, RuntimeError) as e:
                print(f"Not solved: {_plain(str(e))}\nShowing the model only.", file=sys.stderr)
        show(results)
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f"{path} cannot be shown: {_plain(str(e))}")


if __name__ == "__main__":
    main()
