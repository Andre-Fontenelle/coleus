"""Nastran-compatible normal modes (SOL 103) solver, with a browser viewer.

    import coleus
    results = coleus.run_bdf_file("wing.bdf")        # one per SUBCASE
    print(results[0].result.frequencies_hz)
    coleus.viewer.show(results)

`coleus.io` reads and writes result files, and `coleus.viewer` shows models and results.
"""
from . import io, viewer
from ._core import (
    CancellationToken,
    Model,
    Sol103Result,
    SolveCancelled,
    SubcaseResult,
    SweepResult,
    backend_info,
    model_and_settings_of_results,
    model_of_results,
    read_bdf_file,
    read_bdf_str,
    run_bdf_file,
    run_bdf_str,
    run_sol103,
    write_op2_subcases,
)

__version__: str = backend_info()["version"]

__all__ = [
    "CancellationToken",
    "Model",
    "Sol103Result",
    "SolveCancelled",
    "SubcaseResult",
    "SweepResult",
    "backend_info",
    "io",
    "model_and_settings_of_results",
    "model_of_results",
    "read_bdf_file",
    "read_bdf_str",
    "run_bdf_file",
    "run_bdf_str",
    "run_sol103",
    "viewer",
    "write_op2_subcases",
]
