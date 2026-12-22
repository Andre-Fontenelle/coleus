#!/usr/bin/env python3
"""Smoke-test an installed `nastran-rs-mumps` plugin wheel through the core wheel's
C-ABI v1 loader (`indefinite_plugin_path`).

Finds the plugin's shared library inside the installed `nastran_rs_mumps` package, solves
a clamped beam on the sparse path with and without the plugin, and checks that the plugin
result is Sturm-VERIFIED and matches the built-in `MultifrontalLdlt` result.
Run from the repository root (needs `sol103_beam.py` and `tests/_helpers.py`).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _nastran_rs  # noqa: E402

import sol103_beam as s  # noqa: E402
from tests._helpers import make_beam  # noqa: E402


def plugin_library() -> Path:
    spec = importlib.util.find_spec("nastran_rs_mumps")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("nastran_rs_mumps is not installed")
    pkg = Path(next(iter(spec.submodule_search_locations)))
    libs = [p for p in pkg.rglob("*") if p.suffix in (".so", ".dylib", ".dll", ".pyd")]
    if not libs:
        raise SystemExit(f"no shared library found in {pkg}")
    return libs[0]


def main() -> int:
    lib = plugin_library()
    print(f"plugin library: {lib}")
    model = make_beam(
        n_elem=10,
        L=2.0,
        b=0.04,
        h=0.02,
        coupmass=1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=8),
    )
    builtin = _nastran_rs.run_sol103(model, dense_threshold=0)
    plugin = _nastran_rs.run_sol103(model, dense_threshold=0, indefinite_plugin_path=str(lib))
    print(f"solver: {plugin.solver_used}")
    print(f"sturm:  {plugin.sturm_status} {plugin.sturm_detail}")
    assert "Plugin(" in plugin.solver_used, plugin.solver_used
    assert plugin.sturm_status == "VERIFIED", plugin.sturm_detail
    np.testing.assert_allclose(plugin.frequencies_hz, builtin.frequencies_hz, rtol=1e-10)
    print("[PASS] plugin loaded through the C-ABI v1 loader and matches the built-in factor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
