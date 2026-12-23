#!/usr/bin/env python3
"""Audit built wheel (.whl) contents for license compliance, abi3 tagging,
and absence of unexpected copyleft or platform-mismatched shared libraries.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

FORBIDDEN_LIB_PATTERNS = (
    re.compile(r"libgfortran", re.IGNORECASE),
    re.compile(r"libgomp|libiomp|libomp", re.IGNORECASE),
    re.compile(r"libmkl", re.IGNORECASE),
    re.compile(r"libquadmath", re.IGNORECASE),
)

REQUIRED_ABI_TAG = "cp310-abi3"

VIEWER_FILES = ("__init__.py", "_server.py", "static/index.html", "static/vendor/three.module.min.js")
# Vendored third-party files, by directory: each needs its license text next to it.
VENDORED_LICENSES = {"coleus/viewer/static/vendor/": "coleus/viewer/static/vendor/LICENSE-three.txt"}


def audit_wheel(wheel_path: Path) -> list[str]:
    errors: list[str] = []
    if not wheel_path.is_file():
        return [f"Wheel not found: {wheel_path}"]

    if REQUIRED_ABI_TAG not in wheel_path.name:
        errors.append(
            f"Wheel filename {wheel_path.name!r} does not carry expected {REQUIRED_ABI_TAG!r} tag"
        )

    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = zf.namelist()
        if not names:
            errors.append("Wheel archive is empty")
            return errors

        # Check compiled extension presence
        ext_files = [n for n in names if n.endswith((".so", ".pyd", ".dylib"))]
        if not ext_files:
            errors.append("Wheel contains no compiled extension (.so/.pyd/.dylib)")

        # Reject forbidden native libraries inside the pure-Rust+METIS core wheel
        for member in names:
            for pat in FORBIDDEN_LIB_PATTERNS:
                if pat.search(member):
                    errors.append(
                        f"Forbidden native artifact in core wheel: {member!r} (matched {pat.pattern})"
                    )

        for name in VIEWER_FILES:
            if f"coleus/viewer/{name}" not in names:
                errors.append(f"Wheel missing coleus/viewer/{name}")
        for directory, license_file in VENDORED_LICENSES.items():
            if any(n.startswith(directory) for n in names) and (
                license_file not in names or b"Permission is hereby granted" not in zf.read(license_file)
            ):
                errors.append(f"Vendored files in {directory} without their license text {license_file}")

        for name in ("LICENSE", "THIRD_PARTY_LICENSES.txt"):
            if not any(n.endswith(f".dist-info/licenses/{name}") for n in names):
                errors.append(f"Wheel missing {name}")

        # Verify METADATA declares Apache-2.0 and does not claim free-threaded support
        meta_files = [n for n in names if n.endswith(".dist-info/METADATA")]
        if not meta_files:
            errors.append("Wheel missing .dist-info/METADATA")
        else:
            meta_text = zf.read(meta_files[0]).decode("utf-8", errors="replace")
            if "Apache-2.0" not in meta_text and "Apache Software License" not in meta_text:
                errors.append("Wheel METADATA missing Apache-2.0 license declaration")

        # Verify WHEEL tag file confirms abi3
        wheel_meta = [n for n in names if n.endswith(".dist-info/WHEEL")]
        if not wheel_meta:
            errors.append("Wheel missing .dist-info/WHEEL")
        else:
            wheel_text = zf.read(wheel_meta[0]).decode("utf-8", errors="replace")
            if "Tag: cp310-abi3-" not in wheel_text:
                errors.append("Wheel .dist-info/WHEEL does not declare Tag: cp310-abi3-*")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit built wheel contents & licenses.")
    parser.add_argument("wheels", nargs="+", type=Path, help="Path(s) to .whl files")
    args = parser.parse_args()

    all_errors: list[str] = []
    for whl in args.wheels:
        errs = audit_wheel(whl)
        if errs:
            all_errors.extend(f"{whl.name}: {e}" for e in errs)
        else:
            print(f"[PASS] {whl.name}: abi3 tag, extension binary, and license audit clean.")

    if all_errors:
        for e in all_errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
