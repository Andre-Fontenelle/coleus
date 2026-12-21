r"""Phase 4 `server.py` integration with the Rust core (`_nastran_rs`).

1. Backend selector: Python stays the default; Rust <= 500 DOFs runs Diagnostic mode
   (educational inspector + Rust eigen-solution, cross-checked); larger models run
   Production mode and return only an O(n_modes) JSON summary.
2. Production mesh / mode shapes stream as packed little-endian Float32Array/Uint32Array
   buffers that decode to exactly the solver's Basic-frame geometry and translations.
3. Every Rust solve is serialized through the single worker lock (`RUST_SOLVE_LOCK`).
4. Asynchronous BDF jobs report phase progress and cancel cooperatively (queued or running).
5. Downloads in every output format.
6. Dual-mode 300–700 DOF gate: Python oracle vs Rust dense vs Rust sparse share every
   backend-neutral invariant.
"""
from __future__ import annotations

import io
import struct
import threading
import time
import zipfile

import numpy as np
import pytest

import sol103_beam as sol

pytestmark = pytest.mark.rust_only

_nastran_rs = pytest.importorskip("_nastran_rs")
fastapi_testclient = pytest.importorskip("fastapi.testclient")

import server  # noqa: E402

client = fastapi_testclient.TestClient(server.app)


def _beam_cfg(n_elem: int, **kw) -> dict:
    cfg = dict(server.PRESETS["case4_large_mesh"]["config"])
    cfg.update(num_elements=n_elem, backend="rust", **kw)
    return cfg


def _post_solve(cfg: dict) -> dict:
    r = client.post("/api/solve", json=cfg)
    assert r.status_code == 200, r.text
    return r.json()


def _wait_job(job_id: str, timeout: float = 120.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        snap = client.get(f"/api/rust/jobs/{job_id}").json()
        if snap["status"] in ("done", "error", "cancelled"):
            return snap
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish")


JOB_DECK = """SOL 103
CEND
TITLE = Phase 4 job
SUBCASE 1
  LABEL = Clamped
  METHOD = 1
  SPC = 1
BEGIN BULK
EIGRL,1,,,6
MAT1,1,2.+11,,0.3,7800.
PSHELL,1,1,0.01
""" + "".join(
    f"GRID,{1 + i + j * 5},,{0.25 * i},{0.25 * j},0.\n" for j in range(5) for i in range(5)
) + "".join(
    f"CQUAD4,{1 + i + j * 4},1,{1 + i + j * 5},{2 + i + j * 5},{7 + i + j * 5},{6 + i + j * 5}\n"
    for j in range(4)
    for i in range(4)
) + "".join(f"SPC1,1,123456,{1 + j * 5}\n" for j in range(5)) + "ENDDATA\n"


# ---------------------------------------------------------------------------
# 1. Backend selector + Diagnostic / Production routing
# ---------------------------------------------------------------------------

def test_p4_backend_selector_defaults_and_validation() -> None:
    info = client.get("/api/backends").json()
    assert info["python"] and info["rust"] and info["diagnostic_max_dofs"] == 500

    py = _post_solve(dict(server.PRESETS["case1_free_free"]["config"]))
    assert py["backend"] == "python" and py["solve_mode"] == "diagnostic" and "steps" in py

    too_big_py = dict(server.PRESETS["case1_free_free"]["config"], num_elements=41)
    assert client.post("/api/solve", json=too_big_py).status_code == 422
    too_big_diag = _beam_cfg(100, solve_mode="diagnostic")  # 606 DOFs
    r = client.post("/api/solve", json=too_big_diag)
    assert r.status_code == 422 and "Diagnostic mode" in r.text


@pytest.mark.parametrize("preset", sorted(server.PRESETS))
def test_p4_rust_diagnostic_mode_keeps_educational_payload_and_cross_checks(preset: str) -> None:
    cfg = dict(server.PRESETS[preset]["config"], backend="rust")
    data = _post_solve(cfg)
    assert data["backend"] == "rust" and data["solve_mode"] == "diagnostic"
    assert data["diagnostic_source"] == "sol103_beam.py"
    assert data["steps"] and data["modes"]  # matrix inspector + mode payload intact
    assert data["dual_check"]["passed"], data["dual_check"]
    assert data["rust"]["n_modes"] == len(data["modes"])
    # The Rust run of a Diagnostic solve is cached too (streams available for small models).
    assert client.get(data["rust"]["stream"]["mesh"]).status_code == 200


def test_p4_production_mode_returns_small_json_and_binary_streams() -> None:
    # 2406-DOF cantilever -> Production mode, forced sparse path.
    cfg = _beam_cfg(400, dense_threshold=0, suports=[], spcs=[{"gid": 1, "comps": [1, 2, 3, 4, 5, 6]}])
    data = _post_solve(cfg)
    assert data["solve_mode"] == "production" and data["n_g_dofs"] == 2406
    assert "steps" not in data and all("nodal_displacements" not in m for m in data["modes"])
    assert data["sturm_status"] in ("VERIFIED", "LOWER_CERTIFIED")
    assert len(str(data)) < 20_000  # O(n_modes) summary, independent of the mesh size

    res = server._get_rust_run(data["run_id"])["result"]
    mesh = client.get(data["stream"]["mesh"])
    assert mesh.headers["content-type"] == "application/octet-stream"
    buf = mesh.content
    magic, version, n_nodes, n_line, n_tri = struct.unpack_from("<5I", buf, 0)
    assert magic == int.from_bytes(b"NRVM", "little") and version == 1
    assert (n_nodes, n_line, n_tri) == (401, 2 * 400, 0)
    assert len(buf) == 4 * (5 + 3 * n_nodes + n_line + n_tri)
    pos = np.frombuffer(buf, "<f4", 3 * n_nodes, 20).reshape(n_nodes, 3)
    np.testing.assert_array_equal(pos, res.grid_xyz_basic.astype(np.float32))
    lines = np.frombuffer(buf, "<u4", n_line, 20 + 12 * n_nodes).reshape(-1, 2)
    np.testing.assert_array_equal(lines, np.column_stack([np.arange(400), np.arange(1, 401)]))

    phi = res.phi_g
    for k in (1, 7, data["n_modes"]):
        mode = np.frombuffer(client.get(data["stream"]["mode"].format(mode_no=k)).content, "<f4")
        # All grids use the Basic frame here, so the stream is T1..T3 of each grid.
        want = phi[:, k - 1].reshape(-1, 6)[:, :3].astype(np.float32).ravel()
        np.testing.assert_array_equal(mode, want)
    assert client.get(data["stream"]["mode"].format(mode_no=data["n_modes"] + 1)).status_code == 404


# ---------------------------------------------------------------------------
# 3. Single worker lock
# ---------------------------------------------------------------------------

def test_p4_rust_solves_are_serialized_through_one_worker_lock(monkeypatch) -> None:
    assert isinstance(server.RUST_SOLVE_LOCK, type(threading.Lock()))
    active = 0
    peak = 0
    guard = threading.Lock()
    real = _nastran_rs.run_sol103

    def instrumented(*args, **kwargs):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.05)
            return real(*args, **kwargs)
        finally:
            with guard:
                active -= 1

    class Proxy:
        def __getattr__(self, name):
            return instrumented if name == "run_sol103" else getattr(_nastran_rs, name)

    monkeypatch.setattr(server, "_nastran_rs", Proxy())
    codes = []

    def fire():
        codes.append(client.post("/api/solve", json=_beam_cfg(90)).status_code)

    threads = [threading.Thread(target=fire) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [200] * 4
    assert peak == 1


# ---------------------------------------------------------------------------
# 4. Async jobs: progress + cancellation
# ---------------------------------------------------------------------------

def test_p4_job_reports_progress_and_produces_streamable_runs() -> None:
    snap = client.post("/api/rust/jobs", json={"bdf": JOB_DECK}).json()
    done = _wait_job(snap["job_id"])
    assert done["status"] == "done", done
    assert done["fraction"] == 1.0
    steps = {e["step"] for e in done["events"]}
    assert steps >= set(range(1, 13))
    (run,) = done["runs"]
    summary = client.get(f"/api/rust/runs/{run['run_id']}").json()
    assert summary["n_grids"] == 25 and summary["n_modes"] == 6
    buf = client.get(summary["stream"]["mesh"]).content
    _, _, n_nodes, n_line, n_tri = struct.unpack_from("<5I", buf, 0)
    assert (n_nodes, n_line, n_tri) == (25, 0, 3 * 2 * 16)


def test_p4_job_cancelled_while_queued_behind_the_worker_lock() -> None:
    server.RUST_SOLVE_LOCK.acquire()
    try:
        snap = client.post("/api/rust/jobs", json={"bdf": JOB_DECK}).json()
        time.sleep(0.05)
        assert client.get(f"/api/rust/jobs/{snap['job_id']}").json()["status"] == "queued"
        assert client.post(f"/api/rust/jobs/{snap['job_id']}/cancel").json()["cancel_requested"]
    finally:
        server.RUST_SOLVE_LOCK.release()
    assert _wait_job(snap["job_id"])["status"] == "cancelled"


def test_p4_job_cancelled_while_running_stops_at_a_phase_boundary(monkeypatch) -> None:
    real_progress = server.RustJob._progress

    def cancel_at_step_5(self, step, phase, detail, fraction):
        real_progress(self, step, phase, detail, fraction)
        if step == 5:
            self.token.cancel()

    monkeypatch.setattr(server.RustJob, "_progress", cancel_at_step_5)
    snap = client.post("/api/rust/jobs", json={"bdf": JOB_DECK}).json()
    done = _wait_job(snap["job_id"])
    assert done["status"] == "cancelled", done
    assert done["runs"] == []
    assert all(e["phase"] != "DONE" for e in done["events"])


def test_p4_job_reports_parse_and_fatal_errors() -> None:
    snap = client.post("/api/rust/jobs", json={"bdf": "SOL 103\nCEND\nBEGIN BULK\nENDDATA\n"}).json()
    done = _wait_job(snap["job_id"])
    assert done["status"] == "error" and done["error"]


# ---------------------------------------------------------------------------
# 5. Downloads
# ---------------------------------------------------------------------------

def test_p4_downloads_in_every_format(tmp_path) -> None:
    data = _post_solve(_beam_cfg(120))
    res = server._get_rust_run(data["run_id"])["result"]
    for fmt, url in data["downloads"].items():
        r = client.get(url)
        assert r.status_code == 200, (fmt, r.text)
        (tmp_path / f"x.{fmt}").write_bytes(r.content)
    assert b"R E A L   E I G E N V A L U E S" in (tmp_path / "x.f06").read_bytes()
    with zipfile.ZipFile(io.BytesIO((tmp_path / "x.npz").read_bytes())) as zf:
        assert "phi_g.npy" in zf.namelist()
    npz = np.load(tmp_path / "x.npz")
    np.testing.assert_array_equal(npz["phi_g"], res.phi_g)
    import nastran_io

    np.testing.assert_array_equal(nastran_io.read_flat_binary(tmp_path / "x.bin")["eigenvalues"], res.eigenvalues)
    pytest.importorskip("h5py")
    np.testing.assert_array_equal(nastran_io.read_hdf5(tmp_path / "x.h5")[1]["phi_g"], res.phi_g)
    assert (tmp_path / "x.op2").read_bytes()[:12] == struct.pack("<3i", 4, 3, 4)
    assert client.get(f"/api/rust/runs/{data['run_id']}/download/xls").status_code == 404


# ---------------------------------------------------------------------------
# 6. Dual-mode 300-700 DOF gate (dense vs sparse vs Python oracle)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_elem", [60, 100])  # 366 and 606 g-set DOFs
def test_p4_dual_mode_300_to_700_dof_shared_invariants(n_elem: int) -> None:
    cfg = _beam_cfg(n_elem)
    model, _, _ = server.build_nastran_model(server.SolveRequest(**cfg))
    assert 300 <= 6 * (n_elem + 1) <= 700

    py = sol.run_sol103(model)
    dense = _nastran_rs.run_sol103(model, dense_threshold=1_000_000, diagnostic=True)
    sparse = _nastran_rs.run_sol103(model, dense_threshold=0)
    assert "Lanczos" in sparse.solver_used and "Lanczos" not in dense.solver_used

    lam_p = np.asarray(py.read.eigenvalues)
    for r in (dense, sparse):
        assert len(r.eigenvalues) == len(lam_p)
        assert int(np.sum(r.is_rigid_body)) == int(np.sum(py.read.is_rigid_body)) == 6
        np.testing.assert_array_equal(r.is_negative_eig, False)
        el = ~r.is_rigid_body
        np.testing.assert_allclose(r.eigenvalues[el], lam_p[el], rtol=1e-8)
        assert np.max(r.residuals) <= 1e-6
        assert r.max_m_ortho_err <= 1e-8
        np.testing.assert_allclose(r.gen_mass, 1.0, rtol=1e-8)
        np.testing.assert_allclose(r.gen_stiff[el], r.eigenvalues[el], rtol=1e-8)
        np.testing.assert_allclose(r.effective_mass.sum(axis=0)[:3], r.effective_mass.sum(axis=0)[0], rtol=1e-6)
    assert dense.sturm_status == "VERIFIED"
    assert sparse.sturm_status in ("VERIFIED", "LOWER_CERTIFIED")

    # Elastic mode shapes agree between dense and sparse paths (simple, well-separated modes).
    lam = dense.eigenvalues
    for k in np.flatnonzero(~dense.is_rigid_body):
        gap = min(abs(lam[k] - lam[j]) for j in range(len(lam)) if j != k)
        if gap < 1e-6 * abs(lam[k]):
            continue
        a, b = dense.phi_g[:, k], sparse.phi_g[:, k]
        cos = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        assert cos >= 1 - 1e-10, (k, cos)

    # Through the server: auto mode picks Diagnostic at 366 DOFs and Production at 606, and
    # both agree with the forced-sparse Production run on the frequencies.
    auto = _post_solve(cfg)
    forced = _post_solve(dict(cfg, solve_mode="production", dense_threshold=0))
    assert auto["solve_mode"] == ("diagnostic" if n_elem == 60 else "production")
    f_auto = [m["cycles_hz"] for m in (auto["rust"] if n_elem == 60 else auto)["modes"]]
    f_forced = [m["cycles_hz"] for m in forced["modes"]]
    np.testing.assert_allclose(f_auto[6:], f_forced[6:], rtol=1e-8)
    if n_elem == 60:
        assert auto["dual_check"]["passed"]
