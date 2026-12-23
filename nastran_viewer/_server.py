"""Local HTTP server behind `nastran_viewer.show`."""
from __future__ import annotations

import json
import re
import socketserver
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import parse_qs, urlsplit

import numpy as np

STATIC = Path(__file__).parent / "static"
# The wheel carries its own copy; a source checkout uses the one in the repository.
VENDOR = next(
    (d for d in (STATIC / "vendor", STATIC.parents[1] / "web" / "vendor") if d.is_dir()), STATIC / "vendor"
)
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


class Subcase(NamedTuple):
    id: int
    label: str
    result: Any  # a RustSol103Result, or a RustModel, which has no modes
    file: str = ""


class ViewerServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, subcases: list[Subcase]) -> None:
        self.subcases = subcases
        # Only these files can be served.
        self.files = {f"/{p.name}": p for p in STATIC.iterdir() if p.suffix in CONTENT_TYPES}
        self.files["/"] = self.files["/index.html"]
        self.files.update({f"/vendor/{p.name}": p for p in VENDOR.iterdir() if p.suffix == ".js"})
        super().__init__(("127.0.0.1", 0), _Handler)

    def server_bind(self) -> None:
        # HTTPServer looks up the host name here, which can take seconds and is not needed.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]


def _mass_percent(r: Any) -> list[list[float | None]]:
    """Effective mass of each mode in T1..R3, in percent of the model's; None where the model has none."""
    m0 = np.asarray(r.gpwg_m0)
    total = r.wtmass * np.diag(m0)
    # A line of masses has no inertia about itself, apart from round-off.
    scale = np.repeat([total[:3].max(), total[3:].max()], 3)
    has_mass = total > 1e-9 * scale
    percent = 100 * np.asarray(r.effective_mass) / np.where(has_mass, total, 1)
    return [[float(v) if ok else None for v, ok in zip(row, has_mass)] for row in percent]


def _inertia(r: Any) -> list[list[float]]:
    """Inertia tensor about the center of gravity, in the basic system and input units."""
    m0, mass = np.asarray(r.gpwg_m0), r.total_mass_input_units
    if mass <= 1e-15:
        return m0[3:, 3:].tolist()
    # From the reference point of `gpwg_m0` to the center of gravity.
    d = np.array([m0[1, 5], m0[2, 3], m0[0, 4]]) / mass
    tensor = m0[3:, 3:] - mass * (d @ d * np.eye(3) - np.outer(d, d))
    tensor[np.abs(tensor) < 1e-9 * np.abs(m0[3:, 3:]).max()] = 0.0  # round-off
    return tensor.tolist()


def _checks(r: Any) -> dict[str, Any]:
    """Warnings, mass properties and the directions AUTOSPC found without stiffness."""
    plain = re.compile(r"^USER WARNING \(GPSP/AUTOSPC\): Free .* was auto-constrained into s-set\.$")
    warnings = [w for w in r.warnings if not plain.match(w)]  # those are in `autospc`, with less repetition
    directions: dict[int, str] = {}
    for gid, comp, _ in r.autospc_dofs:
        directions[gid] = directions.get(gid, "") + str(comp)
    grids = set(r.grid_ids.tolist())
    groups: dict[str, list[int]] = {}
    for gid, comps in directions.items():
        # A scalar point has a single direction, without a number.
        groups.setdefault("".join(sorted(comps)) if gid in grids else "", []).append(gid)
    return {
        "warnings": [re.sub(r"^USER WARNING \(\w+(/\w+)?\): ", "", w) for w in warnings],
        # With PARAM,AUTOSPC,NO they are found but left free, and there is no warning about them.
        "autospc_fixed": any("(GPSP/AUTOSPC)" in w for w in r.warnings),
        "autospc": sorted(groups.items()),
        "mass": r.total_mass_input_units,
        "wtmass": r.wtmass,
        "cg": np.asarray(r.gpwg_cg).tolist(),
        "inertia": _inertia(r),
        "modes_verified": r.sturm_status == "VERIFIED",
    }


def _is_solved(r: Any) -> bool:
    return hasattr(r, "n_modes")


# Elements, among the cards that the solver does not support.
_ELEMENT = re.compile(
    r"C(QUAD|TRIA|BAR|BEAM|BEND|ROD|TUBE|SHEAR|ELAS|MASS|DAMP|VISC|GAP|BUSH|FAST|WELD|SEAM|HEX|TET|PEN|PYR|ONM|ONROD)"
    r"|R(BAR|BE|ROD|TRPLT|SPLINE|JOINT)|PLOTEL|GENEL"
)


def _model_checks(r: Any) -> dict[str, Any]:
    """What `_checks` reports, as far as it needs no solution, and the grids that are not connected."""
    checks = r.checks()
    missing = [f"{name}: {n} not shown, as this type is not supported." for name, n in r.skipped_cards if _ELEMENT.match(name)]
    return {
        **checks,
        "warnings": missing + [re.sub(r"^USER FATAL MESSAGE \d+ \(\w+\): ", "", w) for w in checks["warnings"]],
        "skipped": [(name, n) for name, n in r.skipped_cards if not _ELEMENT.match(name)],
        "autospc": [],
        "wtmass": r.wtmass,
    }


def _info(subcases: list[Subcase]) -> dict[str, Any]:
    """Subcases, their modes, and which of them share a mesh (`mesh` is a subcase index)."""
    first: dict[int, int] = {}
    out = []
    for i, sc in enumerate(subcases):
        r = sc.result
        out.append(
            {
                "id": sc.id,
                "label": sc.label,
                "title": r.title or sc.file,
                "mesh": first.setdefault(r.viewer_info()["model_key"], i),
                "solved": _is_solved(r),
                "frequencies": r.frequencies_hz.tolist() if _is_solved(r) else [],
                "rigid": r.is_rigid_body.tolist() if _is_solved(r) else [],
                "mass_percent": _mass_percent(r) if _is_solved(r) else [],
            }
        )
    return {"subcases": out}


class _Handler(BaseHTTPRequestHandler):
    server: ViewerServer
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, status: int, body: bytes = b"", content_type: str = "application/octet-stream") -> None:
        self.send_response(status)
        if status != 204:
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: object, status: int = 200) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:
        # Another site can point its own host name at 127.0.0.1; refuse to answer to it.
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self._send_json({"error": "unexpected Host header"}, 403)
        try:
            self._route()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except (IndexError, KeyError) as e:
            self._send_json({"error": str(e)}, 404)
        except Exception as e:  # shown in the page
            self._send_json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _route(self) -> None:
        url = urlsplit(self.path)
        if path := self.server.files.get(url.path):
            return self._send(200, path.read_bytes(), CONTENT_TYPES[path.suffix])
        subcases = self.server.subcases
        if url.path == "/api/info":
            return self._send_json(_info(subcases))
        m = re.fullmatch(r"/api/(\d+)/(tables|checks|mesh|mode|energy|element)(?:/(\d+))?", url.path, re.ASCII)
        if not m or (m[3] is None) != (m[2] in ("tables", "checks", "mesh")):
            raise KeyError(f"no such page: {url.path}")
        res, what, arg = subcases[int(m[1])].result, m[2], int(m[3] or 0)
        if what == "tables":
            info = res.viewer_info()
            return self._send_json({k: info[k] for k in ("types", "sections", "properties")})
        if what == "checks":
            return self._send_json(_checks(res) if _is_solved(res) else _model_checks(res))
        if what == "element":
            if arg >= 2**32:
                raise KeyError(f"no element with ID {arg}")
            return self._send_json(res.element_info(arg))
        if what == "mesh":
            return self._send(200, res.viewer_mesh_bytes())
        if not _is_solved(res):
            raise KeyError("this model was not solved")
        if arg >= res.n_modes:
            raise IndexError(f"mode {arg} out of range (n_modes = {res.n_modes})")
        if what == "mode":
            return self._send(200, res.mode_bytes(arg))
        # Strain energy is only computed on explicit request.
        if not res.strain_energy_ready and "compute" not in parse_qs(url.query, keep_blank_values=True):
            return self._send(204)
        self._send(200, res.strain_energy_bytes(arg))
