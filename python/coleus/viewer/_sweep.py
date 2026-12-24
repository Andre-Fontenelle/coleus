"""Sweeps over material properties, in the form the viewer's server reads.

Every point of the sweep plays the part of a subcase. The shapes are kept as a small basis and
coefficients, so a shape is only put together when it is asked for. A saved sweep has these and the
frequencies; one that is still in memory can also give the normal result of a point, for its strain
energies.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ._server import Subcase

VERSION = 2


def _describe(sweep: Any) -> dict[str, Any]:
    """All about a `SweepResult` that is not in the large arrays, as saved in sweep.json."""
    info = sweep.viewer_info()
    frequencies, errors, tracks, rigid = sweep.frequencies_hz, sweep.frequency_errors, sweep.tracks, sweep.is_rigid_body
    mac, full, verified = sweep.track_mac, sweep.is_full_solve, sweep.is_verified
    points = []
    for at in np.ndindex(*sweep.shape):
        n = int((tracks[at] >= 0).sum())
        points.append(
            {
                "full": bool(full[at]),
                "certified": bool(verified[at]),
                "frequencies": frequencies[at][:n].tolist(),
                "rigid": rigid[at][:n].tolist(),
                "error": errors[at][:n].tolist(),
                "track": tracks[at][:n].tolist(),
                "mac": [[None if np.isnan(v) else round(v, 4) for v in row[:n].tolist()] for row in mac[at]],
            }
        )
    return {
        "version": VERSION,
        "title": sweep.title,
        "file": sweep.file,
        "relative": sweep.relative,
        "axes": [
            {"card": card, "name": name, "values": values.tolist(), "deck": deck}
            for (card, name), values, deck in zip(sweep.properties, sweep.values, sweep.deck_values, strict=True)
        ],
        **{k: info[k] for k in ("types", "sections", "properties")},
        "points": points,
    }


class SweepPoint:
    """The parts of a `Sol103Result` that the viewer uses."""

    def __init__(self, sweep: Sweep, index: int) -> None:
        self._sweep, self._index = sweep, index
        point = sweep.data["points"][index]
        self.title = sweep.data["title"]
        self.frequencies_hz = np.array(point["frequencies"])
        self.is_rigid_body = np.array(point["rigid"], bool)
        self.is_negative_eig = (self.frequencies_hz == 0) & ~self.is_rigid_body
        self.n_modes = len(self.frequencies_hz)

    def viewer_info(self) -> dict[str, Any]:
        d = self._sweep.data
        return {"types": d["types"], "sections": d["sections"], "properties": d["properties"], "model_key": 0}

    def viewer_mesh_bytes(self) -> bytes:
        return self._sweep.mesh

    def mode_bytes(self, mode: int) -> bytes:
        s = self._sweep
        return (s.coefficients[self._index, mode] @ s.basis).astype("<f4").tobytes()

    def element_info(self, eid: int, *, card: str | None = None) -> dict[str, Any]:
        if self._sweep.live is None:
            return {"id": eid, "type": "", "values": [], "property": None, "materials": []}
        return self._sweep.live.element_info(eid, *self._sweep.position(self._index), card=card)

    @property
    def strain_energy_ready(self) -> bool:
        result = self._sweep.known_result(self._index)
        return result is not None and result.strain_energy_ready

    def strain_energy_bytes(self, mode: int) -> bytes:
        return self._sweep.result(self._index).strain_energy_bytes(mode)


class Sweep:
    def __init__(self, data: dict[str, Any], basis: np.ndarray, coefficients: np.ndarray, mesh: bytes, live: Any = None) -> None:
        self.data, self.basis, self.mesh, self.live = data, basis, mesh, live
        # One row per point.
        self.coefficients = coefficients.reshape(len(data["points"]), -1, len(basis))
        self._lock = threading.Lock()
        self._latest: tuple[int, Any] | None = None
        self._running: tuple[int, Any] | None = None
        self._wanted: int | None = None

    @classmethod
    def of(cls, sweep: Any) -> Sweep:
        """From a `SweepResult`."""
        return cls(_describe(sweep), sweep.viewer_basis(), sweep.viewer_coefficients(), sweep.viewer_mesh_bytes(), sweep)

    @classmethod
    def load(cls, folder: Path) -> Sweep:
        path = folder / "sweep.json"
        if not path.is_file():
            raise FileNotFoundError(f"{folder} is not a sweep saved with save_sweep(): it has no sweep.json")
        data = json.loads(path.read_text("utf-8"))
        if data["version"] != VERSION:
            raise ValueError(f"{folder} was saved by another version of the viewer; run and save the sweep again")
        basis, coefficients = np.load(folder / "basis.npy"), np.load(folder / "coefficients.npy")
        return cls(data, basis, coefficients, (folder / "mesh.bin").read_bytes())

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "basis.npy", self.basis)
        np.save(folder / "coefficients.npy", self.coefficients)
        (folder / "mesh.bin").write_bytes(self.mesh)
        (folder / "sweep.json").write_text(json.dumps(self.data), "utf-8")

    def position(self, index: int) -> tuple[int, ...]:
        shape = [len(a["values"]) for a in self.data["axes"]]
        return tuple(int(i) for i in np.unravel_index(index, shape))

    def known_result(self, index: int) -> Any:
        latest = self._latest
        return latest[1] if latest and latest[0] == index else None

    def result(self, index: int) -> Any:
        """The normal result of a point. Only the latest is kept, as they are large."""
        if self.live is None:
            raise ValueError("a saved sweep has no strain energies")
        from .. import _core

        self._wanted = index
        running = self._running
        if running and running[0] != index:
            running[1].cancel()  # the page has moved on
        with self._lock:
            if (known := self.known_result(index)) is not None:
                return known
            if self._wanted != index:  # it moved on while this was waiting
                raise _core.SolveCancelled("another point is wanted")
            token = _core.CancellationToken()
            self._running = (index, token)
            try:
                result = self.live.result(*self.position(index), cancel_token=token)
            finally:
                self._running = None
            self._latest = (index, result)
            return result

    def info(self) -> dict[str, Any]:
        """What the page needs besides the frequencies, which come with the subcases."""
        keys = ("full", "certified", "error", "track", "mac")
        return {
            **{k: self.data[k] for k in ("file", "relative", "axes")},
            "energies": self.live is not None,
            "points": [{k: p[k] for k in keys} for p in self.data["points"]],
        }

    def subcases(self) -> list[Subcase]:
        axes = self.data["axes"]
        return [
            Subcase("-".join(f"{a['name']}{a['values'][i]:.3g}" for a, i in zip(axes, self.position(p))), "", SweepPoint(self, p), self.data["file"])
            for p in range(len(self.data["points"]))
        ]
