"""Local HTTP server behind `coleus.viewer.show`."""
from __future__ import annotations

import contextlib
import json
import re
import socket
import socketserver
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .._progress import Progress
from ._history import CARDS, ELEMENTS_OF, FAMILY, FAMILY_OF, Modes, Run, as_python, difference, equal_to, list_changes, new_cards, pair, turned

STATIC = Path(__file__).parent / "static"
# The wheel carries its own copy; a source checkout uses the one in the repository.
VENDOR = next(
    (d for d in (STATIC / "vendor", STATIC.parents[3] / "web" / "vendor") if d.is_dir()), STATIC / "vendor"
)
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


class Subcase(NamedTuple):
    id: int | str
    label: str
    result: Any  # a Sol103Result, or a Model, which has no modes
    file: str = ""


def file_name(result: Any) -> str:
    """Of a result or model, or empty."""
    return result.path.name if result.path else ""


def solved_subcases(results: Any) -> list[Subcase]:
    return [Subcase(r.subcase_id, r.label, r.result, file_name(r.result)) for r in results]


# Whole results of earlier solves are kept up to this size, in bytes; the oldest are dropped first.
KEEP_RESULTS = 2_000_000_000
UNDO_STEPS = 200


class Outdated(Exception):
    """The page does not know the present settings or results."""


class Solver:
    """Solves the model being shown, in the background, at the request of the page.

    It holds the settings that the user changed from those of the deck, those that the results being
    shown were solved with, and all solves so far.
    """

    def __init__(self, server: ViewerServer) -> None:
        self._server = server
        self._lock = threading.Lock()
        self._token: Any = None
        self.status: dict[str, Any] = {"state": "idle"}
        self._progress = Progress(1)
        self.settings: dict[str, Any] = {}
        self.edited: list[str] = []
        self.incomplete: dict[str, list[str]] = {}
        self.solved_with: dict[str, Any] | None = None
        self.changes: list[dict[str, Any]] = []
        # What to go back and forward to, each with a few words on the change.
        self._past: list[tuple[str, dict[str, Any]]] = []
        self._future: list[tuple[str, dict[str, Any]]] = []
        self.runs: list[Run] = []
        self._run_number = 0
        self._closed = False
        # How often the settings and the results have changed, for pages to tell whether they are up to date.
        self.revision = (0, 0)
        # None if the results being shown are from different runs or a sweep.
        self.model: Any = None if server.sweep else server.subcases[0].result
        if self.model is not None and _is_solved(self.model):
            from .. import _core

            self.solved_with = {}
            try:
                # Those that were solved with changes in Python have the model from before these.
                self.model, given = _core.model_and_settings_of_results([s.result for s in server.subcases])
            except ValueError:
                self.model = None
            else:
                self._use(self._differing(given))
                self.solved_with = self.settings
                self._add_run(self.settings, self.changes, server.subcases)
        # In full, as the working directory can change.
        path = (self.model.path or server.subcases[0].result.path) if self.model is not None else None
        self.path = path and path.absolute()
        self._list_cards()

    def _list_cards(self) -> None:
        added = new_cards(self.settings)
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
            "changes": self.changes,
            "undo": self._past[-1][0] if self._past else None,
            "redo": self._future[-1][0] if self._future else None,
            "runs": [self._run_info(run) for run in self.runs],
            "elements_of": ELEMENTS_OF,
            "file": self.file,
            "incomplete": self.incomplete,
            "regrouped": self._regrouped(),
            "materials": self.materials,
            "properties": self.properties,
            "stale": self.solved_with not in (None, self.settings),
            "can_reload": self.model is not None and self.model.path is not None,
        }

    @property
    def file(self) -> str:
        """Name of the file of the model, or empty."""
        return self.path.name if self.path else ""

    def _run_info(self, run: Run) -> dict[str, Any]:
        return {
            "number": run.number,
            "nominal": run.nominal,
            "shown": run.settings == self.solved_with,
            "kept": run.subcases is not None,
            "changes": run.changes[:3],
            "n_changes": len(run.changes),
            "frequencies": [m.frequencies for m in run.modes],
            "rigid": [m.rigid for m in run.modes],
            "unstable": [m.unstable for m in run.modes],
        }

    def _add_run(self, settings: dict[str, Any], changes: list[dict[str, Any]], subcases: list[Subcase]) -> None:
        """Keep a solve. One with the same settings, whose results were dropped, is replaced."""
        modes = [
            Modes(r.frequencies_hz.tolist(), r.is_rigid_body.tolist(), _unstable(r).tolist())
            for r in (sc.result for sc in subcases)
        ]
        known = next((i for i, run in enumerate(self.runs) if run.settings == settings), None)
        if known is None:
            self._run_number += 1
            self.runs.append(Run(self._run_number, settings, changes, subcases, modes))
        else:
            self.runs[known] = Run(self.runs[known].number, settings, changes, subcases, modes)
        size = sum(run.size() for run in self.runs)
        for run in self.runs:
            if size <= KEEP_RESULTS:
                break
            if run is self._reference() or run.settings == settings or run.subcases is None:
                continue
            for i in range(len(run.modes)):
                run.compare(self._reference(), i)
            size -= run.size()
            run.subcases = None

    def _reference(self) -> Run:
        """What the others are compared with: the solve with the values of the file or, without one, the first."""
        return next((run for run in self.runs if run.nominal), self.runs[0])

    def comparison(self, number: int, subcase: int) -> dict[str, Any]:
        """The modes of a solve, each with the one of the reference solve that is most like it."""
        with self._lock:
            run = self._run_with(number)
            reference = self._reference()
        mac = None if run is reference else run.compare(reference, subcase)
        pairs = [None] * len(run.modes[subcase].frequencies) if mac is None else pair(mac)
        return {
            "number": number,
            "reference": reference.number,
            "nominal": reference.nominal,
            "known": mac is not None or run is reference,
            "modes": [{"match": p[0], "mac": p[1]} if p else None for p in pairs],
            **run.modes[subcase]._asdict(),
            **{f"reference_{k}": v for k, v in reference.modes[subcase]._asdict().items()},
        }

    def similar(self, number: int, subcase: int, mode: int) -> list[dict[str, Any]]:
        """For each other solve, its mode that is most like this one. None if results were dropped or it has too few modes.

        `mixed` says that this mode is an arbitrary mix of more modes of equal frequency than the other solve
        has, so that no shape of the other solve can be compared with it by itself.
        """
        with self._lock:
            run, runs = self._run_with(number), list(self.runs)
        if mode >= len(run.modes[subcase].frequencies):
            raise IndexError(f"mode {mode} out of range")
        out = []
        for other in runs:
            if other is not run:
                mac = None if other.subcases is None else run.compare(other, subcase)
                best = None if mac is None else pair(mac)[mode]
                out.append({"number": other.number, "mode": best and best[0], "mac": best and best[1]})
                if best and run.subcases and other.subcases:
                    mine, theirs = run.subcases[subcase].result, other.subcases[subcase].result
                    out[-1]["mixed"] = len(equal_to(mine, mode)) > len(equal_to(theirs, best[0]))
        return out

    def run_mode(self, number: int, subcase: int, mode: int, like: tuple[int, int] | None = None) -> bytes:
        """Mode shape of any solve whose results were kept. If the mode is one of several with the same
        frequency, it is turned onto a mode of another solve, given as `like`."""
        result = self._kept(number, subcase, mode)
        return turned(result, mode, self._kept(like[0], subcase, like[1]), like[1]) if like else result.mode_bytes(mode)

    def _kept(self, number: int, subcase: int, mode: int) -> Any:
        """Results of a solve that has this mode."""
        with self._lock:
            subcases = self._run_with(number).subcases
        if subcases is None:
            raise KeyError(f"the results of solve {number} were dropped")
        result = subcases[subcase].result
        if mode >= result.n_modes:
            raise IndexError(f"mode {mode} out of range (n_modes = {result.n_modes})")
        return result

    def _run_with(self, number: int) -> Run:
        run = next((run for run in self.runs if run.number == number), None)
        if run is None:
            raise KeyError(f"no solve {number}")
        return run

    def go_to_run(self, number: int, revision: tuple[int, ...] | None = None) -> None:
        """Bring back the settings of a solve and, if they were kept, its results."""
        with self._lock:
            self._check(revision)
            if self._token is not None:
                raise ValueError("the model is being solved")
            run = self._run_with(number)
            if run.settings != self.settings:
                self._apply(run.settings, "back to the nominal solve" if run.nominal else f"back to solve {number}")
            self._show_run(run)

    def _show_run(self, run: Run) -> None:
        if run.subcases is not None and self.solved_with != run.settings:
            self._server.subcases, self.solved_with = run.subcases, run.settings
            self.revision = (self.revision[0], self.revision[1] + 1)

    def step(self, back: bool, revision: tuple[int, ...] | None = None) -> None:
        """Undo the last change, or make it again."""
        with self._lock:
            self._check(revision)
            source, target = (self._past, self._future) if back else (self._future, self._past)
            if not source:
                raise ValueError(f"there is nothing to {'undo' if back else 'redo'}")
            what, settings = source.pop()
            target.append((what, self.settings))
            self._set(settings)

    def shown(self, revision: tuple[int, ...] | None, with_settings: bool) -> tuple[list[Subcase], Any, dict[str, Any], Any]:
        """Subcases, model, settings and those of the results, for a page that knows `revision`."""
        with self._lock:
            if revision and (revision[1] != self.revision[1] or with_settings and revision != self.revision):
                raise Outdated("The model was changed meanwhile.")
            return self._server.subcases, self.model, self.settings, self.solved_with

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
        properties = {(FAMILY.get(card, card), int(pid)): f"{card} {pid}" for card, pid in map(str.split, self.properties)}
        out = []
        for title in titles:
            card, eid = title.split()
            family, pid = FAMILY_OF.get(card, "PSOLID"), int(now.get(title, deck[title]["PID"]))
            # The one in the deck may not be defined.
            out.append((int(eid), properties.get((family, pid), f"{family} {pid}")))
        return out

    def has_regrouped_solids(self) -> bool:
        return any(title.startswith("PSOLID ") for _, title in self._regrouped())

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

    def users(self, material: str, settings: dict[str, Any]) -> dict[str, Any]:
        """The properties that refer to a material, and the number of elements that do so themselves."""
        users = self.model.users_of(int(material.split()[1]), settings)
        properties = [u for u in users if u.startswith("P")]
        return {"properties": properties, "elements": len(users) - len(properties)}

    def start(self) -> None:
        """Does nothing if a solve is running, or if the results are up to date."""
        from .. import _core

        with self._lock:
            if self._closed or self.model is None or self._token is not None or self.solved_with == self.settings:
                return
            known = next((run for run in self.runs if run.settings == self.settings and run.subcases is not None), None)
            if known:
                self._show_run(known)
                self.status = {"state": "done"}
                return
            self._token = _core.CancellationToken()
            # A deck that cannot be solved has no settings; the solve then says why.
            self._progress = Progress(1 if self.model.setup_error else len(self.model.settings["title"]))
            self.status = {"state": "running"}
            args = (self.model, self.settings, self.changes, self._token, self._progress)
            threading.Thread(target=self._run, args=args, name="nastran-solve", daemon=True).start()

    def progress(self) -> dict[str, Any]:
        """The status and, while solving, where the solve is."""
        status = self.status
        return {**status, **self._progress.state()} if status["state"] == "running" else status

    def cancel(self) -> None:
        """The solve stops at the end of its current step."""
        with self._lock:
            if self._token is not None:
                self._token.cancel()

    def close(self) -> None:
        """Cancel, and do not solve again."""
        self._closed = True
        self.cancel()

    def change(self, settings: dict[str, Any], revision: tuple[int, ...] | None = None) -> None:
        """Replace the settings that differ from the deck. They count from the next solve on."""
        with self._lock:
            self._check(revision)
            if self.model is None:
                raise ValueError("the results are from different runs")
            self.model.validate(settings)
            new = self._differing(settings)
            if new == self.settings:
                self._set(new)
            else:
                self._apply(new, difference(self.settings, new))

    def _differing(self, settings: dict[str, Any]) -> dict[str, Any]:
        """The part of valid settings that differs from the deck."""
        deck = self.model.settings
        added, copied = new_cards(settings), settings.get("copied", {})
        cards = {}
        changed = settings.get("cards", {})
        original = self.model.values_of(list(changed), added)
        for title, values in changed.items():
            # A copy lists all of its values, so that they can be read without its source.
            if kept := {name: v for name, v in values.items() if title in copied or v != original[title][name]}:
                cards[title] = kept
        new = {k: v for k, v in settings.items() if k not in CARDS and any(v != d for d in deck[k])}
        if cards:
            new["cards"] = cards
        return new | added

    def _check(self, revision: tuple[int, ...] | None) -> None:
        if revision and revision[0] != self.revision[0]:
            raise Outdated(
                "The model was changed meanwhile, for instance in another page, so this change was not made. "
                "The present values are shown now."
            )

    def _apply(self, settings: dict[str, Any], what: str) -> None:
        """Set `settings` as a change that can be undone."""
        self._past = [*self._past[1 - UNDO_STEPS :], (what, self.settings)]
        self._future = []
        self._set(settings)

    def _set(self, settings: dict[str, Any]) -> None:
        self._use(settings)
        self.revision = (self.revision[0] + 1, self.revision[1])

    def _use(self, settings: dict[str, Any]) -> None:
        """`settings` must be valid, and without values that are the same in the file."""
        self.settings = settings
        self.edited = self._edited()
        self.incomplete = self.model.incomplete(settings)
        added = settings.get("added", {})
        original = self.model.values_of([t for t in settings.get("cards", {}) if t not in added])
        self.changes = list_changes(settings, original, self.model.settings)
        self._list_cards()

    def reload(self) -> None:
        """Read the file again, and drop the results and changed settings."""
        from .. import _core

        with self._lock:
            if self._token is not None:
                raise ValueError("the model is being solved")
            if self.model is None or self.model.path is None:
                raise ValueError("there is no file to read again")
            path = self.model.path
            self.model = _core.read_bdf_file(path)
            self._server.subcases = [Subcase(1, "", self.model, path.name)]
            self.settings, self.edited, self.incomplete, self.solved_with = {}, [], {}, None
            self.changes, self._past, self._future, self.runs = [], [], [], []
            self.status = {"state": "idle"}
            self.revision = (self.revision[0] + 1, self.revision[1] + 1)
            self._list_cards()

    def _run(
        self, model: Any, settings: dict[str, Any], changes: list[dict[str, Any]], token: Any, progress: Progress
    ) -> None:
        from .. import _core

        subcases = None
        try:
            subcases = solved_subcases(model.solve(settings, progress=progress, cancel_token=token))
            status = {"state": "done"}
        except _core.SolveCancelled:
            status = {"state": "cancelled"}
        except Exception as e:  # shown in the page
            status = {"state": "failed", "error": _plain(str(e))}
        with self._lock:
            if subcases is not None:
                self._server.subcases, self.solved_with = subcases, settings
                self.revision = (self.revision[0], self.revision[1] + 1)
                self._add_run(settings, changes, subcases)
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
        self._connections: set[socket.socket] = set()
        super().__init__(("127.0.0.1", 0), _Handler)

    def server_bind(self) -> None:
        # HTTPServer looks up the host name here, which can take seconds and is not needed.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    def process_request(self, request: Any, client_address: Any) -> None:
        self._connections.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request: Any) -> None:
        self._connections.discard(request)
        super().shutdown_request(request)

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], ConnectionError):  # the page or the viewer was closed
            super().handle_error(request, client_address)

    def server_close(self) -> None:
        super().server_close()
        # Browsers keep their connections, which would still be answered.
        for connection in list(self._connections):
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)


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


def _unstable(r: Any) -> np.ndarray:
    """Modes with a negative eigenvalue, apart from round-off of rigid-body modes. Their frequency is 0."""
    negative = np.asarray(getattr(r, "is_negative_eig", []), bool)
    return negative & ~np.asarray(r.is_rigid_body, bool) if negative.size else negative


def _checks(r: Any) -> dict[str, Any]:
    """Warnings, mass properties and the directions AUTOSPC found without stiffness."""
    plain = re.compile(r"^USER WARNING \(GPSP/AUTOSPC\): Free .* was auto-constrained into s-set\.$")
    warnings = [w for w in r.warnings if not plain.match(w)]  # those are in `autospc`, with less repetition
    if modes := (np.flatnonzero(_unstable(r)) + 1).tolist():
        what = f"Mode {modes[0]} is" if len(modes) == 1 else f"{len(modes)} modes, from mode {modes[0]} on, are"
        warnings.insert(0, f"{what} unstable (negative eigenvalue). Look for a negative stiffness.")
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
        "cg": np.asarray(r.gpwg_cg).tolist() if r.total_mass_input_units > 1e-15 else None,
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
    if checks["mass"] is not None and checks["mass"] <= 1e-15:
        checks["cg"] = None
    return {
        **checks,
        "warnings": missing + [_plain(w) for w in checks["warnings"]],
        "skipped": [(name, n) for name, n in r.skipped_cards if not _ELEMENT.match(name)],
        "autospc": [],
    }


def _two_numbers(query: str, name: str) -> tuple[int, int] | None:
    """Those in the query of a request, as in `?revision=2,1`."""
    given = parse_qs(query).get(name)
    if given is None:
        return None
    first, second = map(int, given[0].split(","))
    return first, second


def _revision(query: str) -> tuple[int, ...] | None:
    """The one that a page sends with a request."""
    return _two_numbers(query, "revision")


# What the solver heads results with if the deck has no TITLE, which says nothing about the model.
_NO_TITLE = "NASTRAN SOL 103"


def _title(sc: Subcase, solver: Solver) -> str:
    """`TITLE` of the deck or, without one, the name of its file. Empty if there is no file either."""
    if solver.model is None:
        # Results are headed with the title and the label. A deck without SUBCASE gets the label DEFAULT.
        title = re.sub(r"( - |^)DEFAULT$", "", sc.result.title).removesuffix(f" - {sc.label}")
    else:
        settings = solver.solved_with if _is_solved(sc.result) else solver.settings
        title = (settings or {}).get("title", solver.model.title)
    return title if title and title != _NO_TITLE else sc.file


def _labels(subcases: list[Subcase]) -> list[str]:
    """What the menu lists for each subcase. Equal ones, as from different runs, get a number."""
    names = [f"{sc.id}: {sc.label}" if sc.label and sc.label != "DEFAULT" else str(sc.id) for sc in subcases]
    count: dict[str, int] = {}
    out = []
    for name in names:
        count[name] = count.get(name, 0) + 1
        out.append(f"{name} ({count[name]})" if names.count(name) > 1 else name)
    return out


def _info(subcases: list[Subcase], solver: Solver) -> dict[str, Any]:
    """Subcases, their modes, and which of them share a mesh (`mesh` is a subcase index)."""
    first: dict[int, int] = {}
    out = []
    names = _labels(subcases)
    for i, sc in enumerate(subcases):
        r = sc.result
        out.append(
            {
                "id": sc.id,
                "name": names[i],
                "title": _title(sc, solver),
                "mesh": first.setdefault(r.viewer_info()["model_key"], i),
                "solved": _is_solved(r),
                "frequencies": r.frequencies_hz.tolist() if _is_solved(r) else [],
                "rigid": r.is_rigid_body.tolist() if _is_solved(r) else [],
                "unstable": _unstable(r).tolist() if _is_solved(r) else [],
                "mass_percent": _mass_percent(r) if hasattr(r, "effective_mass") else [],
            }
        )
    return {"revision": solver.revision, "subcases": out, "model": solver.info()}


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
        url = urlsplit(self.path)
        try:
            if url.path == "/api/solve":
                solver.start()
            elif url.path == "/api/solve/cancel":
                solver.cancel()
            elif url.path == "/api/settings":
                solver.change(self._read_settings(), _revision(url.query))
            elif url.path == "/api/reload":
                solver.reload()
            elif url.path in ("/api/undo", "/api/redo"):
                solver.step(url.path == "/api/undo", _revision(url.query))
            elif m := re.fullmatch(r"/api/runs/(\d+)", url.path, re.ASCII):
                solver.go_to_run(int(m[1]), _revision(url.query))
            else:
                return self._send_json({"error": f"no such page: {self.path}"}, 404)
        except Outdated as e:
            return self._send_json({"error": str(e)}, 409)
        except Exception as e:  # shown in the page
            return self._send_json({"error": _plain(str(e))}, 400)
        try:
            answer = solver.progress() if url.path.startswith("/api/solve") else self._info()
        except Exception as e:  # not a mistake in the request
            return self._send_json({"error": f"{type(e).__name__}: {e}"}, 500)
        self._send_json(answer)

    def _info(self) -> dict[str, Any]:
        with self.server.solver._lock:  # not half of it from before the end of a solve
            return _info(self.server.subcases, self.server.solver)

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
        except Outdated as e:
            self._send_json({"error": str(e)}, 409)
        except (IndexError, KeyError) as e:
            self._send_json({"error": str(e)}, 404)
        except Exception as e:  # shown in the page
            self._send_json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _route(self) -> None:
        url = urlsplit(self.path)
        if path := self.server.files.get(url.path):
            return self._send(200, path.read_bytes(), CONTENT_TYPES[path.suffix])
        if url.path == "/api/info":
            return self._send_json({**self._info(), "sweep": self.server.sweep})
        if url.path == "/api/solve":
            return self._send_json(self.server.solver.progress())
        if url.path == "/api/changes":
            solver = self.server.solver
            return self._send(200, as_python(solver.settings, solver.path).encode(), "text/plain; charset=utf-8")
        if m := re.fullmatch(r"/api/runs/(\d+)/(\d+)", url.path, re.ASCII):
            return self._send_json(self.server.solver.comparison(int(m[1]), int(m[2])))
        if m := re.fullmatch(r"/api/runs/(\d+)/(\d+)/(mode|similar)/(\d+)", url.path, re.ASCII):
            place = int(m[1]), int(m[2]), int(m[4])
            if m[3] == "similar":
                return self._send_json(self.server.solver.similar(*place))
            return self._send(200, self.server.solver.run_mode(*place, _two_numbers(url.query, "like")))
        if m := re.fullmatch(r"/api/card/([A-Z]+\d?)/(\d+)", url.path, re.ASCII):
            return self._send_json(self.server.solver.card(f"{m[1]} {int(m[2])}"))
        m = re.fullmatch(r"/api/(\d+)/(tables|checks|mesh|mode|energy|element)(?:/(\d+))?", url.path, re.ASCII)
        if not m or (m[3] is None) != (m[2] in ("tables", "checks", "mesh")):
            raise KeyError(f"no such page: {url.path}")
        what, arg = m[2], int(m[3] or 0)
        # Mode shapes and energies are of the results only; the others can depend on the settings too.
        subcases, model, settings, solved_with = self.server.solver.shown(_revision(url.query), what not in ("mode", "energy"))
        res = subcases[int(m[1])].result
        if what in ("tables", "mesh"):
            # Faces between solids are only in it if their properties differ.
            args = (settings,) if self.server.solver.has_regrouped_solids() else ()
            source = model if args else res
        if what == "tables":
            info = source.viewer_info(*args)
            return self._send_json({k: info[k] for k in ("types", "sections", "properties")})
        if what == "checks":
            return self._send_json(_checks(res) if _is_solved(res) else _model_checks(res, settings))
        if what == "element":
            if arg >= 2**32:
                raise KeyError(f"no element with ID {arg}")
            # A mass or a rigid element can have the ID of another element.
            card = parse_qs(url.query).get("card", [None])[0]
            # The values as they are now and, if they may have changed since, those of the results.
            info = model.element_info(arg, settings, card=card) if model else res.element_info(arg, card=card)
            if model and _is_solved(res) and solved_with != settings:
                info["solved"] = res.element_info(arg, card=card)
            if model:
                info["users"] = {c["title"]: self.server.solver.users(c["title"], settings) for c in info["materials"]}
            return self._send_json(info)
        if what == "mesh":
            return self._send(200, source.viewer_mesh_bytes(*args))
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
