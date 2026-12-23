"""Local HTTP server behind `nastran_viewer.show`."""
from __future__ import annotations

import json
import re
import socketserver
import threading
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
    id: int | str
    label: str
    result: Any  # a RustSol103Result, or a RustModel, which has no modes
    file: str = ""


def solved_subcases(results: Any) -> list[Subcase]:
    return [Subcase(r.subcase_id, r.label, r.result) for r in results]


# The property each type of element refers to; solids are not listed.
_PROPERTY_OF = {
    "CBAR": "PBAR",
    "CBEAM": "PBEAM",
    "CROD": "PROD",
    "CELAS1": "PELAS",
    "CBUSH": "PBUSH",
    "CQUAD4": "PSHELL",
    "CTRIA3": "PSHELL",
}
_FAMILY = {"PCOMP": "PSHELL"}


class Solver:
    """Solves the model being shown, in the background, at the request of the page.

    It holds the settings that the user changed from those of the deck, and those that the results
    being shown were solved with.
    """

    def __init__(self, server: ViewerServer) -> None:
        self._server = server
        self._lock = threading.Lock()
        self._token: Any = None
        self.status: dict[str, Any] = {"state": "idle"}
        self.settings: dict[str, Any] = {}
        self.edited: list[str] = []
        self.incomplete: dict[str, list[str]] = {}
        self.solved_with: dict[str, Any] | None = None
        # None if the results being shown are from different runs or a sweep.
        self.model: Any = None if server.sweep else server.subcases[0].result
        if self.model is not None and _is_solved(self.model):
            import _nastran_rs

            self.solved_with = {}
            try:
                self.model = _nastran_rs.model_of_results([s.result for s in server.subcases])
            except ValueError:
                self.model = None
        self._list_cards()

    def _list_cards(self) -> None:
        added = {"added": self.settings.get("added", {})}
        self.materials = self.model.materials(added) if self.model else []
        self.properties = self.model.properties(added) if self.model else []

    def info(self) -> dict[str, Any]:
        # The page does not offer to solve a sweep, so there is nothing to explain.
        why = None if self._server.sweep else "the results are from different runs."
        error = self.model.setup_error if self.model else why
        return {
            "settings": self.settings,
            "deck": None if error or not self.model else self.model.settings,
            "error": _plain(error) if error else None,
            "edited": self.edited,
            "incomplete": self.incomplete,
            "regrouped": self._regrouped(),
            "materials": self.materials,
            "properties": self.properties,
            "stale": self.solved_with not in (None, self.settings),
            "can_reload": self.model is not None and self.model.path is not None,
        }

    def _edited(self) -> list[str]:
        """Cards with changed values, their own or those of a material."""
        out: set[str] = set()
        for title in self.settings.get("cards", {}):
            card, _, number = title.partition(" ")
            out.add(title)
            if card.startswith("MAT"):
                out.update(self.model.users_of(int(number), self.settings))
        return sorted(out)

    def _regrouped(self) -> list[tuple[int, str]]:
        """Elements whose property is no longer the one in the results being shown, and what it is now."""
        shown, now = ({t: v["PID"] for t, v in s.get("cards", {}).items() if "PID" in v} for s in (self.solved_with or {}, self.settings))
        titles = sorted(t for t in shown.keys() | now.keys() if shown.get(t) != now.get(t))
        if not titles:
            return []
        deck = self.model.values_of(titles)
        properties = {(_FAMILY.get(card, card), int(pid)): f"{card} {pid}" for card, pid in map(str.split, self.properties)}
        return [
            (int(eid), properties[_PROPERTY_OF.get(card, "PSOLID"), int(now.get(title, deck[title]["PID"]))])
            for title in titles
            for card, eid in [title.split()]
        ]

    def card(self, title: str) -> list[dict[str, Any]]:
        """A card and the materials it refers to, with each value as it is now and in the deck."""
        if self.model is None:
            raise KeyError("the results are from different runs")
        out = []
        for card in self.model.cards_of(title, self.settings):
            users = self.model.users_of(int(card.split()[1]), self.settings) if card.startswith("MAT") else []
            others = [u for u in users if u != title]
            elements = sum(u.startswith("CONROD") for u in others)
            now = self.model.card_values(card, self.settings)
            plies = self.settings.get("added", {}).get(card)
            deck = self.model.card_values(card) if plies is None else now
            out.append(
                {
                    "title": card,
                    "added": plies is not None,
                    "plies": plies,
                    "properties": len(others) - elements,
                    "elements": elements,
                    "values": [
                        {
                            "name": name,
                            "value": value,
                            "implied": implied,
                            "deck": deck_value,
                            "deck_implied": deck_implied,
                            "can_be_blank": can_be_blank,
                            "kind": kind,
                        }
                        for (name, value, implied, can_be_blank, kind), (_, deck_value, deck_implied, _, _) in zip(
                            now, deck, strict=True
                        )
                    ],
                }
            )
        return out

    def start(self) -> None:
        """Does nothing if a solve is running, or if the results are up to date."""
        import _nastran_rs

        with self._lock:
            if self.model is None or self._token is not None or self.solved_with == self.settings:
                return
            self._token = _nastran_rs.CancellationToken()
            self.status = {"state": "running", "fraction": 0.0}
            args = (self.model, self.settings, self._token)
            threading.Thread(target=self._run, args=args, name="nastran-solve", daemon=True).start()

    def cancel(self) -> None:
        """The solve stops at the end of its current step."""
        with self._lock:
            if self._token is not None:
                self._token.cancel()

    def change(self, settings: dict[str, Any]) -> None:
        """Replace the settings that differ from the deck. They count from the next solve on."""
        with self._lock:
            if self.model is None:
                raise ValueError("the results are from different runs")
            self.model.validate(settings)
            deck = self.model.settings
            added = settings.get("added", {})
            cards = {}
            changed = settings.get("cards", {})
            original = self.model.values_of(list(changed), {"added": added})
            for title, values in changed.items():
                if kept := {name: v for name, v in values.items() if v != original[title][name]}:
                    cards[title] = kept
            self.settings = {k: v for k, v in settings.items() if k not in ("cards", "added") and any(v != d for d in deck[k])}
            if cards:
                self.settings["cards"] = cards
            if added:
                self.settings["added"] = added
            self.edited = self._edited()
            self.incomplete = self.model.incomplete(self.settings)
            self._list_cards()

    def reload(self) -> None:
        """Read the file again, and drop the results and changed settings."""
        import _nastran_rs

        with self._lock:
            if self._token is not None:
                raise ValueError("the model is being solved")
            if self.model is None or self.model.path is None:
                raise ValueError("there is no file to read again")
            path = self.model.path
            self.model = _nastran_rs.read_bdf_file(path)
            self._server.subcases = [Subcase(1, "", self.model, path.name)]
            self.settings, self.edited, self.incomplete, self.solved_with = {}, [], {}, None
            self.status = {"state": "idle"}
            self._list_cards()

    def _run(self, model: Any, settings: dict[str, Any], token: Any) -> None:
        import _nastran_rs

        def progress(step: int, phase: str, detail: str, fraction: float) -> None:
            self.status = {"state": "running", "fraction": fraction}

        subcases = None
        try:
            subcases = solved_subcases(model.solve(settings, progress=progress, cancel_token=token))
            status = {"state": "done"}
        except _nastran_rs.SolveCancelled:
            status = {"state": "cancelled"}
        except Exception as e:  # shown in the page
            status = {"state": "failed", "error": _plain(str(e))}
        with self._lock:
            if subcases is not None:
                self._server.subcases, self.solved_with = subcases, settings
            self._token = None
            self.status = status


class ViewerServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, subcases: list[Subcase], sweep: dict[str, Any] | None = None) -> None:
        self.subcases = subcases
        self.sweep = sweep
        self.solver = Solver(self)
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


def _plain(message: str) -> str:
    return re.sub(r"^USER FATAL MESSAGE \d+ \([\w/-]+\): ", "", message)


def _is_solved(r: Any) -> bool:
    return hasattr(r, "n_modes")


# Elements, among the cards that the solver does not support.
_ELEMENT = re.compile(
    r"C(QUAD|TRIA|BAR|BEAM|BEND|ROD|TUBE|SHEAR|ELAS|MASS|DAMP|VISC|GAP|BUSH|FAST|WELD|SEAM|HEX|TET|PEN|PYR|ONM|ONROD)"
    r"|R(BAR|BE|ROD|TRPLT|SPLINE|JOINT)|PLOTEL|GENEL"
)


def _model_checks(r: Any, settings: dict[str, Any]) -> dict[str, Any]:
    """What `_checks` reports, as far as it needs no solution, and the grids that are not connected."""
    checks = r.checks(settings)
    missing = [f"{name}: {n} not shown, as this type is not supported." for name, n in r.skipped_cards if _ELEMENT.match(name)]
    return {
        **checks,
        "warnings": missing + [_plain(w) for w in checks["warnings"]],
        "skipped": [(name, n) for name, n in r.skipped_cards if not _ELEMENT.match(name)],
        "autospc": [],
    }


def _info(subcases: list[Subcase], solver: Solver) -> dict[str, Any]:
    """Subcases, their modes, and which of them share a mesh (`mesh` is a subcase index)."""
    first: dict[int, int] = {}
    out = []
    for i, sc in enumerate(subcases):
        r = sc.result
        out.append(
            {
                "id": sc.id,
                "label": sc.label,
                "title": r.title if _is_solved(r) else solver.settings.get("title", r.title) or sc.file,
                "mesh": first.setdefault(r.viewer_info()["model_key"], i),
                "solved": _is_solved(r),
                "frequencies": r.frequencies_hz.tolist() if _is_solved(r) else [],
                "rigid": r.is_rigid_body.tolist() if _is_solved(r) else [],
                "mass_percent": _mass_percent(r) if hasattr(r, "effective_mass") else [],
            }
        )
    return {"subcases": out, "model": solver.info()}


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

    def _is_local(self) -> bool:
        # Another site can point its own host name at 127.0.0.1; refuse to answer to it.
        port = self.server.server_port
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._send_json({"error": "unexpected Host header"}, 403)
        return False

    def do_POST(self) -> None:
        self.close_connection = True  # a body may be left unread
        if not self._is_local():
            return
        # Browsers name the site a request comes from; only the viewer's own page may start anything.
        if self.headers.get("Origin") != f"http://{self.headers['Host']}":
            return self._send_json({"error": "unexpected Origin header"}, 403)
        solver = self.server.solver
        try:
            if self.path == "/api/solve":
                solver.start()
            elif self.path == "/api/solve/cancel":
                solver.cancel()
            elif self.path == "/api/settings":
                solver.change(self._read_settings())
            elif self.path == "/api/reload":
                solver.reload()
            else:
                return self._send_json({"error": f"no such page: {self.path}"}, 404)
        except Exception as e:  # shown in the page
            return self._send_json({"error": _plain(str(e))}, 400)
        self._send_json(solver.status if self.path.startswith("/api/solve") else _info(self.server.subcases, solver))

    def _read_settings(self) -> dict[str, Any]:
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= 10_000_000:
            raise ValueError("unexpected size of the settings")
        settings = json.loads(self.rfile.read(size))
        if not isinstance(settings, dict):
            raise ValueError("the settings must be an object")
        return settings

    def do_GET(self) -> None:
        if not self._is_local():
            return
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
            return self._send_json({**_info(subcases, self.server.solver), "sweep": self.server.sweep})
        if url.path == "/api/solve":
            return self._send_json(self.server.solver.status)
        if m := re.fullmatch(r"/api/card/([A-Z]+\d?)/(\d+)", url.path, re.ASCII):
            return self._send_json(self.server.solver.card(f"{m[1]} {int(m[2])}"))
        m = re.fullmatch(r"/api/(\d+)/(tables|checks|mesh|mode|energy|element)(?:/(\d+))?", url.path, re.ASCII)
        if not m or (m[3] is None) != (m[2] in ("tables", "checks", "mesh")):
            raise KeyError(f"no such page: {url.path}")
        res, what, arg = subcases[int(m[1])].result, m[2], int(m[3] or 0)
        if what == "tables":
            info = res.viewer_info()
            return self._send_json({k: info[k] for k in ("types", "sections", "properties")})
        if what == "checks":
            return self._send_json(_checks(res) if _is_solved(res) else _model_checks(res, self.server.solver.settings))
        if what == "element":
            if arg >= 2**32:
                raise KeyError(f"no element with ID {arg}")
            # The values as they are now and, if they may have changed since, those of the results.
            solver = self.server.solver
            info = solver.model.element_info(arg, solver.settings) if solver.model else res.element_info(arg)
            if solver.model and _is_solved(res) and solver.solved_with != solver.settings:
                info["solved"] = res.element_info(arg)
            return self._send_json(info)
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
