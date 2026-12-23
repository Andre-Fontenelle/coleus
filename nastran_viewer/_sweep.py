"""Results saved by `material-sweep --out <folder>`, in the form the viewer's server reads.

Every point of the sweep plays the part of a subcase. The folder holds the shapes as a small
basis and coefficients (see `save` in rust/tools/material-sweep), so a shape is only put together
when it is asked for.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ._server import Subcase


class SweepPoint:
    """The parts of a `RustSol103Result` that the viewer uses."""

    strain_energy_ready = False

    def __init__(self, sweep: Sweep, index: int) -> None:
        self._sweep, self._index = sweep, index
        point = sweep.data["points"][index]
        self.title = sweep.data["title"]
        self.frequencies_hz = np.array(point["frequencies"])
        self.is_rigid_body = np.array(point["rigid"], bool)
        self.n_modes = len(self.frequencies_hz)

    def viewer_info(self) -> dict[str, Any]:
        d = self._sweep.data
        return {"types": d["types"], "sections": d["sections"], "properties": d["properties"], "model_key": 0}

    def viewer_mesh_bytes(self) -> bytes:
        return (self._sweep.folder / "mesh.bin").read_bytes()

    def mode_bytes(self, mode: int) -> bytes:
        s = self._sweep
        return (s.coefficients[self._index, mode] @ s.basis).astype("<f4").tobytes()

    def element_info(self, eid: int) -> dict[str, Any]:
        return {"id": eid, "type": "", "values": [], "property": None, "materials": []}

    def strain_energy_bytes(self, mode: int) -> bytes:
        raise ValueError("a sweep has no strain energies")


class Sweep:
    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        path = self.folder / "sweep.json"
        if not path.is_file():
            raise FileNotFoundError(f"{self.folder} is not a sweep saved with `material-sweep --out`: no sweep.json")
        self.data: dict[str, Any] = json.loads(path.read_text("utf-8"))
        if self.data["version"] != 1:
            raise ValueError(f"unsupported sweep version {self.data['version']}")
        n_basis, n_points = self.data["n_basis"], len(self.data["points"])
        self.basis = np.fromfile(self.folder / "basis.f32", "<f4").reshape(n_basis, -1)
        self.coefficients = np.fromfile(self.folder / "coefficients.f64", "<f8").reshape(
            n_points, self.data["n_modes"], n_basis
        )

    def info(self) -> dict[str, Any]:
        """What the page needs besides the frequencies, which come with the subcases."""
        keys = ("full", "certified", "error", "track", "mac_e", "mac_g")
        return {
            **{k: self.data[k] for k in ("deck", "mid", "scales")},
            "points": [{k: p[k] for k in keys} for p in self.data["points"]],
        }

    def subcases(self) -> list[Subcase]:
        scales = self.data["scales"]
        return [
            Subcase(f"E{scales[i // len(scales)]:.3g}-G{scales[i % len(scales)]:.3g}", "", SweepPoint(self, i))
            for i in range(len(self.data["points"]))
        ]
