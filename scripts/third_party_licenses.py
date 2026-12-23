#!/usr/bin/env python3
"""Write THIRD_PARTY_LICENSES.txt: the licenses of everything compiled or copied into the wheel.

Run it after changing a Rust dependency. `--check` only tells whether the file is up to date.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "THIRD_PARTY_LICENSES.txt"
MANIFEST = str(ROOT / "rust" / "Cargo.toml")
# The platforms of the wheels in .github/workflows/release-wheels.yml.
TARGETS = ("x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "aarch64-apple-darwin", "x86_64-apple-darwin")
RULE = "=" * 80

HEADER = """Third-party software in the coleus wheels

coleus itself is licensed under Apache-2.0, see LICENSE. Its wheels contain the software
below. Where a choice of licenses is offered that includes MIT, it is used under MIT.
Source code of the Rust crates: https://crates.io/crates/<name>/<version>

The Rust standard library is also included, under MIT or Apache-2.0:
https://github.com/rust-lang/rust
"""

MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def cargo(*args: str) -> str:
    return subprocess.run(
        ["cargo", *args, "--locked", "--manifest-path", MANIFEST], check=True, capture_output=True, encoding="utf-8"
    ).stdout


def compiled_in() -> set[tuple[str, str]]:
    """Name and version of the crates in the wheel: no build tools and no procedural macros."""
    found = set()
    for target in TARGETS:
        tree = cargo("tree", "-p", "nastran-py", "-e", "normal,no-proc-macro", "--target", target, "--prefix", "none")
        for line in filter(None, tree.splitlines()):
            name, version = line.split()[:2]
            found.add((name, version.removeprefix("v")))
    return found


def license_files(package: dict) -> list[Path]:
    folder = Path(package["manifest_path"]).parent
    names = ("LICEN", "COPYING", "COPYRIGHT", "NOTICE")
    files = sorted(f for f in folder.iterdir() if f.is_file() and f.name.upper().startswith(names))
    mit = [f for f in files if f.name.upper().startswith("LICENSE-MIT")]
    others = [f for f in files if f.name.upper().startswith(("COPYRIGHT", "NOTICE", "LICENSE-THIRD"))]
    return mit + others if mit else files


def clean(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip("\n\ufeff").splitlines())


def read(path: Path) -> str:
    return clean(path.read_text(encoding="utf-8", errors="replace"))


def build() -> str:
    wanted = compiled_in()
    texts: dict[str, list[str]] = {}
    for p in json.loads(cargo("metadata", "--format-version", "1"))["packages"]:
        if p["source"] is None or (p["name"], p["version"]) not in wanted:
            continue
        title = f"{p['name']} {p['version']} ({p['license']})"
        files = license_files(p)
        # Some crates have no license file, or only those of the code that they derive from.
        if "MIT" in p["license"] and not any("Permission is hereby granted" in read(f) for f in files):
            by = ", ".join(a.split(" <")[0] for a in p["authors"]) or f"the {p['name']} authors"
            texts.setdefault(f"The MIT License\n\nCopyright (c) {by}\n\n{MIT}", []).append(title)
        elif not files:
            sys.exit(f"{title}: no license file, and it is not MIT")
        for f in files:
            texts.setdefault(read(f), []).append(title)
        if p["name"] == "metis-sys":
            vendor = Path(p["manifest_path"]).parent / "vendor"
            texts.setdefault(read(vendor / "metis" / "LICENSE"), []).append("METIS, in metis-sys (Apache-2.0)")
            texts.setdefault(read(vendor / "GKlib" / "LICENSE.txt"), []).append("GKlib, in metis-sys (Apache-2.0)")
    three = ROOT / "web" / "vendor" / "LICENSE-three.txt"
    texts.setdefault(read(three), []).append("three.js, in coleus/viewer/static/vendor (MIT)")
    parts = [HEADER]
    for text, users in sorted(texts.items(), key=lambda t: sorted(t[1])):
        parts.append("\n".join([RULE, *sorted(set(users)), RULE, "", text, ""]))
    return "\n".join(parts)


def main() -> int:
    text = build()
    if "--check" in sys.argv[1:]:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != text:
            print(f"[FAIL] {OUT.name} is out of date: run python scripts/third_party_licenses.py", file=sys.stderr)
            return 1
        print(f"[PASS] {OUT.name} is up to date")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
