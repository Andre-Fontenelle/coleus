"""Pytest fixtures, markers, and CLI options for the dual-backend SOL 103 parity harness."""
from __future__ import annotations

import pytest

from tests.parity import PythonSol103Backend, RustSol103Backend, Sol103Backend

# Tests in the Round 1-5 suites that exercise Python/SciPy/FastAPI/frontend/doc internals
# rather than backend-agnostic SOL 103 invariants.
PYTHON_ONLY_TESTS: frozenset[str] = frozenset(
    {
        "test_r1_c1_server_rejects_invalid_constraints_instead_of_silent_rewriting",
        "test_r1_h5_analytical_reference_handles_v1_window_and_orientation",
        "test_r1_h6_pydantic_physical_validation",
        "test_r1_l1_rectangular_torsion_j_consistency",
        "test_r2_c2_sturm_detects_missing_mode_and_handles_degenerate_and_soft_nd1",
        "test_r2_m2_m4_l8_l9_labels_and_doc_accuracy",
        "test_r2_l4_analytical_case_b_omit_and_split_spc",
        "test_r3_h2_arpack_shift_placement_and_automatic_fallback",
        "test_r3_m5_m6_m7_frontend_and_stale_html_cleanup",
        "test_r4_h1_sturm_rejects_missing_mode_below_split_degenerate_cluster",
        "test_r4_m1_m2_frontend_race_guard_and_meffmass_preconditions",
        "test_l7_doc_and_formula_drift",
    }
)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--backend",
        action="store",
        default="python",
        choices=("python", "rust", "both"),
        help="SOL 103 solver backend(s) to run for parametrized parity tests.",
    )


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "solver_backend" in metafunc.fixturenames:
        choice = metafunc.config.getoption("--backend")
        if choice == "python":
            backends: list[Sol103Backend] = [PythonSol103Backend()]
        elif choice == "rust":
            backends = [RustSol103Backend()]
        else:
            backends = [PythonSol103Backend(), RustSol103Backend()]
        metafunc.parametrize("solver_backend", backends, ids=[b.name for b in backends])


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        base_name = item.name.split("[", 1)[0]
        if base_name in PYTHON_ONLY_TESTS:
            item.add_marker(pytest.mark.python_only)
