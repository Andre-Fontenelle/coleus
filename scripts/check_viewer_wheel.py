#!/usr/bin/env python3
"""Check that an installed wheel can show results, using nothing from a source checkout.

Run it from outside the repository, in an environment that has only the wheel:
    python -I scripts/check_viewer_wheel.py
"""
from __future__ import annotations

import re
import sys
import urllib.request

import _nastran_rs
import nastran_viewer

DECK = """SOL 103
CEND
METHOD = 1
SPC = 1
BEGIN BULK
EIGRL,1,,,2
MAT1,1,2.+11,,.3,7850.
PBAR,1,1,1.-4,1.-8,2.-9,1.-9
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
CBAR,1,1,1,2,0.,0.,1.
SPC1,1,123456,1
ENDDATA
"""


def main() -> int:
    if "site-packages" not in nastran_viewer.__file__:
        print(f"[FAIL] nastran_viewer is not the installed one: {nastran_viewer.__file__}", file=sys.stderr)
        return 1
    seen: set[str] = set()
    with nastran_viewer.show(_nastran_rs.run_bdf_str(DECK), block=False, open_browser=False) as viewer:
        todo = [""]
        while todo:
            name = todo.pop()
            seen.add(name)
            body = urllib.request.urlopen(viewer.url + name, timeout=30).read()
            if name.startswith("vendor/"):
                continue
            # Every file the page and its modules refer to must be served as well.
            for ref in re.findall(r'"/([\w./-]+\.(?:js|css))"|"\./(\w+\.js)"|"three/addons/(\w+\.js)"', body.decode()):
                target = ref[0] or ref[1] or f"vendor/{ref[2]}"
                if target not in seen:
                    todo.append(target)
        for api in ("info", "0/tables", "0/mesh", "0/mode/0", "0/energy/0?compute", "0/element/1"):
            urllib.request.urlopen(f"{viewer.url}api/{api}", timeout=30).read()
    print(f"[PASS] viewer served {len(seen)} files from {nastran_viewer.__file__}")
    return 0 if {"vendor/three.module.min.js", "vendor/OrbitControls.js", "app.js"} <= seen else 1


if __name__ == "__main__":
    raise SystemExit(main())
