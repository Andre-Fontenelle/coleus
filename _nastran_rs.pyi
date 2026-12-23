"""Type stub for the compiled extension built from `rust/crates/nastran-py/src/lib.rs`.

Written by hand: update it together with the Rust bindings. `tests/test_type_stub.py` compares
names and signatures with the installed extension, but cannot check the types.
"""

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeAlias, final

import numpy as np
from numpy.typing import NDArray

_StrPath: TypeAlias = str | os.PathLike[str]
# progress(step, phase, detail, fraction)
_Progress: TypeAlias = Callable[[int, str, str, float], object]

class SolveCancelled(Exception):
    """Raised when a solve stops at a phase boundary because its CancellationToken was cancelled."""

@final
class CancellationToken:
    """Cooperative cancellation: the solve stops at the next phase boundary."""

    def __new__(cls) -> CancellationToken: ...
    def cancel(self) -> None: ...
    @property
    def cancelled(self) -> bool: ...

@final
class RustSol103Result:
    """SOL 103 result satisfying the `Sol103ResultView` protocol."""

    @property
    def backend_name(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def n_g_dofs(self) -> int: ...
    @property
    def eigenvalues(self) -> NDArray[np.float64]: ...
    @property
    def radians(self) -> NDArray[np.float64]: ...
    @property
    def frequencies_hz(self) -> NDArray[np.float64]: ...
    @property
    def extraction_order(self) -> NDArray[np.uintp]: ...
    @property
    def phi_g(self) -> NDArray[np.float64]:
        """`(n_g_dofs, n_modes)` eigenvectors."""
    @property
    def q_g(self) -> NDArray[np.float64]:
        """`(n_g_dofs, n_modes)` constraint forces."""
    @property
    def g_dof_map(self) -> NDArray[np.int64]:
        """`(n_g_dofs, 3)` rows `(external_id, comp, is_spoint)` of `phi_g` / `q_g`."""
    @property
    def element_forces(self) -> dict[int, NDArray[np.float64]]:
        """Element modal forces: `eid -> (n_per_mode, n_modes)` array."""
    @property
    def element_stresses(self) -> dict[int, NDArray[np.float64]]:
        """Element modal stresses (`OES1`): `eid -> (n_per_mode, n_modes)` array."""
    @property
    def is_rigid_body(self) -> NDArray[np.bool_]: ...
    @property
    def is_negative_eig(self) -> NDArray[np.bool_]: ...
    @property
    def residuals(self) -> NDArray[np.float64]: ...
    @property
    def gen_mass(self) -> NDArray[np.float64]: ...
    @property
    def gen_stiff(self) -> NDArray[np.float64]: ...
    @property
    def max_m_ortho_err(self) -> float: ...
    @property
    def sturm_status(self) -> str: ...
    @property
    def sturm_detail(self) -> str: ...
    @property
    def sturm_low_count(self) -> int: ...
    @property
    def sturm_high_count(self) -> int | None: ...
    @property
    def shift_used(self) -> float: ...
    @property
    def solver_used(self) -> str: ...
    @property
    def wtmass(self) -> float:
        """`PARAM,WTMASS`, the factor from input units to mass units."""
    @property
    def total_mass_input_units(self) -> float: ...
    @property
    def gpwg_cg(self) -> NDArray[np.float64]: ...
    @property
    def gpwg_m0(self) -> NDArray[np.float64]:
        """`(6, 6)` rigid body mass matrix."""
    @property
    def gpwg_principal_inertias(self) -> NDArray[np.float64]: ...
    @property
    def effective_mass(self) -> NDArray[np.float64]:
        """`(n_modes, 6)` modal effective masses."""
    @property
    def participation(self) -> NDArray[np.float64]:
        """`(n_modes, 6)` participation factors."""
    @property
    def autospc_dofs(self) -> list[tuple[int, int, float]]: ...
    @property
    def rbmg_active(self) -> bool: ...
    @property
    def rbmg_passed(self) -> bool: ...
    @property
    def rbmg_max_epsilon(self) -> float: ...
    @property
    def rbmg_status_msg(self) -> str: ...
    @property
    def warnings(self) -> list[str]: ...
    @property
    def f06_text(self) -> str: ...
    @property
    def grid_ids(self) -> NDArray[np.uint32]: ...
    @property
    def grid_xyz_basic(self) -> NDArray[np.float64]:
        """`(n_grids, 3)` Basic coordinates."""
    @property
    def element_ids(self) -> NDArray[np.uint32]:
        """IDs of all elements (ascending, rigid elements included): the rows of
        `element_strain_energy`."""
    @property
    def strain_energy_ready(self) -> bool:
        """Whether `element_strain_energy` has already been computed."""
    def element_strain_energy(self) -> NDArray[np.float64]:
        """`(n_elements, n_modes)` strain energies, with `NaN` rows for elements without
        stiffness. Computed for all modes on the first call, then cached."""
    def strain_energy_bytes(self, mode: int) -> bytes:
        """Strain energies of 0-based `mode` as `float64` total, then `float32[n_elements]`
        percentages of it (`NaN` without stiffness)."""
    def mesh_bytes(self) -> bytes:
        """Packed little-endian display mesh for Three.js."""
    def mode_bytes(self, mode: int) -> bytes:
        """Little-endian `float32[3 * n_grids]` Basic translations of 0-based mode `mode`."""
    def viewer_info(self) -> dict[str, Any]:
        """Element type names, properties, mesh section names and `model_key`."""
    def viewer_mesh_bytes(self) -> bytes:
        """Packed element table, grids and display topology."""
    def element_info(self, eid: int) -> dict[str, Any]:
        """Element, property and material values of element `eid`; `KeyError` if there is none."""
    def write_f06(self, path: _StrPath) -> None:
        """Write the full `.f06` report (summary + all eigenvectors) to `path`."""
    def write_npy(self, path: _StrPath) -> list[Path]:
        """Write one `.npy` per result array into directory `path`; returns the file paths."""
    def write_binary(self, path: _StrPath) -> None:
        """Write the flat self-describing binary container (`NRS103FB`) to `path`."""
    def write_op2(self, path: _StrPath, subcase_id: int = 1) -> None:
        """Write a single-subcase `.op2` (`LAMA`, `OUGV1`, `OQG1`; 32-bit) to `path`."""

@final
class RustSubcaseResult:
    """Solved subcase returned by `run_bdf_file` / `run_bdf_str`."""

    @property
    def subcase_id(self) -> int: ...
    @property
    def label(self) -> str: ...
    @property
    def ema_reused(self) -> bool: ...
    @property
    def psi_transformed_grdpnt(self) -> bool: ...
    @property
    def result(self) -> RustSol103Result: ...

def run_sol103(
    py_model: Any,
    *,
    dense_threshold: int = 500,
    num_threads: int | None = None,
    seed: int = 103,
    strict_coord_singularity: bool = False,
    diagnostic: bool = False,
    max_sturm_probes: int = 24,
    progress: _Progress | None = None,
    cancel_token: CancellationToken | None = None,
) -> RustSol103Result:
    """Run the full 12-step Rust SOL 103 pipeline on a Python `NastranModel`."""

def run_bdf_file(
    path: str,
    *,
    dense_threshold: int = 500,
    num_threads: int | None = None,
    seed: int = 103,
    strict_coord_singularity: bool = False,
    max_sturm_probes: int = 24,
    progress: _Progress | None = None,
    cancel_token: CancellationToken | None = None,
) -> list[RustSubcaseResult]:
    """Parse and solve a NASTRAN `.bdf` file (multi-SUBCASE, INCLUDE, small/large/free-field)."""

def run_bdf_str(
    content: str,
    *,
    base_dir: str | None = None,
    dense_threshold: int = 500,
    num_threads: int | None = None,
    seed: int = 103,
    strict_coord_singularity: bool = False,
    max_sturm_probes: int = 24,
    progress: _Progress | None = None,
    cancel_token: CancellationToken | None = None,
) -> list[RustSubcaseResult]:
    """Parse and solve an in-memory `.bdf` string (`base_dir` resolves relative `INCLUDE`)."""

@final
class RustModel:
    """Model of a `.bdf` file that was read but not solved, for `nastran_viewer.show`."""

    @property
    def title(self) -> str:
        """`TITLE` of the deck, or empty."""
    @property
    def grid_ids(self) -> NDArray[np.uint32]: ...
    @property
    def wtmass(self) -> float:
        """`PARAM,WTMASS`, the factor from input units to mass units."""
    @property
    def skipped_cards(self) -> list[tuple[str, int]]:
        """Bulk Data cards that are not supported, as `(name, number of cards)`."""
    def viewer_info(self) -> dict[str, Any]:
        """Element type names, properties, mesh section names and `model_key`."""
    def viewer_mesh_bytes(self) -> bytes:
        """Packed element table, grids and display topology."""
    def element_info(self, eid: int, settings: dict[str, Any] | None = None) -> dict[str, Any]:
        """Element, property and material values of element `eid`; `KeyError` if there is none."""
    def materials(self, settings: dict[str, Any] | None = None) -> list[str]:
        """Titles of all materials, such as `"MAT1 3"`."""
    def properties(self, settings: dict[str, Any] | None = None) -> list[str]:
        """Titles of all properties, such as `"PSHELL 11"`, also of those without elements."""
    def incomplete(self, settings: dict[str, Any]) -> dict[str, list[str]]:
        """The cards added by `settings` that are not complete, and the values that each lacks."""
    def cards_of(self, title: str, settings: dict[str, Any] | None = None) -> list[str]:
        """Titles of a card, such as `"PSHELL 11"`, and of the materials it refers to."""
    def users_of(self, mid: int, settings: dict[str, Any] | None = None) -> list[str]:
        """Titles of the properties and `CONROD`s that refer to material `mid`."""
    def card_values(
        self, title: str, settings: dict[str, Any] | None = None
    ) -> list[tuple[str, float | None, float | None, bool, str]]:
        """The values on an element, property or material card as `(name, value, implied, can be blank,
        kind)`. The value is `None` if it is blank or not set yet, and `implied` is what the solver then uses. The kind
        is `"number"`, `"digits"` for components, or the cards an ID can refer to, such as `"MAT1 or MAT8"`."""
    def values_of(self, titles: list[str], settings: dict[str, Any] | None = None) -> dict[str, dict[str, float | None]]:
        """The values on many cards as `{title: {name: value}}`."""
    def checks(self, settings: dict[str, Any] | None = None) -> dict[str, Any]:
        """Warnings, mass properties in input units (`None` if unknown) and unconnected grids."""
    @property
    def path(self) -> Path | None:
        """File the model was read from, if any."""
    @property
    def setup_error(self) -> str | None:
        """Why the deck cannot be solved, as far as known from reading it."""
    @property
    def settings(self) -> dict[str, list[Any]]:
        """Values in the deck, one per subcase, of all that `solve` can change: `title`, `modes`
        (ND), `v1`, `v2`, `wtmass`, `coupmass` (coupled or not), `autospc`, `k6rot`, `grdpnt`."""
    def validate(self, settings: dict[str, Any]) -> None:
        """Raise `ValueError` if `solve` would not accept `settings`."""
    def solve(
        self,
        settings: dict[str, Any] | None = None,
        *,
        progress: _Progress | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> list[RustSubcaseResult]:
        """Solve the deck as it was read for its modes; the 10 lowest if it has no `EIGRL`.
        `settings` replaces values of the deck in all subcases. Its `cards` replaces values on
        element, property and material cards, as in `{"MAT1 1": {"E": 7e10}}`; `None` makes one blank.
        Its `added` holds the titles of new property and material cards, each with the number of plies
        for a `PCOMP` and 0 for others, as in `{"MAT1 5": 0}`. Their values go in `cards`."""

def read_bdf_file(path: _StrPath) -> RustModel:
    """Read the model of a `.bdf` file for any solution. It does not have to be ready to solve."""

def read_bdf_str(content: str, *, base_dir: _StrPath | None = None) -> RustModel:
    """Read the model of an in-memory `.bdf` string (`base_dir` resolves relative `INCLUDE`)."""

def model_of_results(results: Sequence[RustSol103Result]) -> RustModel:
    """Model that `results` were solved from, with only their subcases, to solve it again with other
    settings and the same solver options. `ValueError` if they are from different runs."""

def write_op2_subcases(path: _StrPath, subcases: Sequence[RustSubcaseResult]) -> None:
    """Write several solved subcases into one `.op2` file."""

def backend_info() -> dict[str, Any]:
    """Return build and capability metadata."""

def verify_numpy_abi3(arr: NDArray[np.float64], scale: float) -> NDArray[np.float64]:
    """ABI verification helper: returns `arr * scale` as a new 2D array."""

def solve_spd_smoke(
    nrows: int,
    col_ptr: NDArray[np.uint32],
    row_idx: NDArray[np.uint32],
    values: NDArray[np.float64],
    rhs: NDArray[np.float64],
    ordering: str = "amd",
) -> NDArray[np.float64]:
    """Sparse SPD solve smoke test on a lower-triangular CSC matrix."""
