"""The changes a user makes in the viewer, and the solves done with them."""
from __future__ import annotations

import pprint
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

# The property each type of element can refer to. The page gets this table too.
ELEMENTS_OF = {
    "PSHELL": ["CQUAD4", "CTRIA3"],
    "PCOMP": ["CQUAD4", "CTRIA3"],
    "PSOLID": ["CHEXA", "CPENTA", "CTETRA"],
    "PBAR": ["CBAR"],
    "PBEAM": ["CBEAM"],
    "PROD": ["CROD"],
    "PELAS": ["CELAS1"],
    "PBUSH": ["CBUSH"],
}
# Properties of one family have different IDs. An element with an undefined one is taken for the first.
FAMILY = {"PCOMP": "PSHELL"}
FAMILY_OF = {element: FAMILY.get(card, card) for card, elements in ELEMENTS_OF.items() for element in elements}

Settings = dict[str, Any]
# The settings about cards; the others are solve settings.
CARDS = ("cards", "added", "copied")
# Elements to name in a change of many.
LISTED = 5


def new_cards(settings: Settings) -> Settings:
    """Only the part of the settings that adds cards."""
    return {key: settings[key] for key in ("added", "copied") if settings.get(key)}


def list_changes(settings: Settings, original: dict[str, dict[str, Any]], deck: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """One entry per change, with the value in the file. Elements that got the same property are one entry,
    with the properties they have in the file and the first of the elements.

    `original` has the values in the file of all cards with changes, and `deck` the other settings,
    with one value per subcase.
    """
    out: list[dict[str, Any]] = []
    for key, value in settings.items():
        if key not in CARDS:
            same = all(v == deck[key][0] for v in deck[key])
            out.append({"setting": key, "value": value, "file": deck[key][0] if same else None, "varies": not same})
    added = settings.get("added", {})
    out += [{"card": title, "new": True} for title in added]
    assigned: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for title, values in settings.get("cards", {}).items():
        if title in added:
            continue
        for name, value in values.items():
            entry = {"card": title, "name": name, "value": value, "file": original[title][name]}
            family = FAMILY_OF.get(title.split()[0])
            if name == "PID" and family:
                assigned.setdefault((family, int(value)), []).append(entry)
            else:
                out.append(entry)
    for (family, pid), entries in assigned.items():
        if len(entries) == 1:
            out += entries
        else:
            first = sorted((e["card"] for e in entries), key=lambda title: int(title.split()[1]))[:LISTED]
            was = sorted({int(e["file"]) for e in entries})
            out.append({"elements": len(entries), "family": family, "name": "PID", "value": pid, "was": was, "first": first})
    return out


def difference(before: Settings, after: Settings) -> str:
    """What was changed, in a few words, for undoing it."""
    parts = []
    plain = [k for k in before.keys() | after.keys() if k not in CARDS and before.get(k, ...) != after.get(k, ...)]
    if plain:
        parts.append("solve settings")
    old, new = before.get("added", {}), after.get("added", {})
    named = [("new " if t in new else "removed ") + _name(t) for t in sorted(old.keys() ^ new.keys())]
    a, b = before.get("cards", {}), after.get("cards", {})
    cards = [t for t in a.keys() | b.keys() if a.get(t) != b.get(t) and t not in old.keys() ^ new.keys()]
    if len(cards) == 1:
        x, y = a.get(cards[0], {}), b.get(cards[0], {})
        names = sorted(n for n in x.keys() | y.keys() if x.get(n, ...) != y.get(n, ...))
        named.append(f"{_name(cards[0])} {', '.join(names[:3])}{'…' if len(names) > 3 else ''}")
    elif cards:
        elements = sum(not t.startswith(("P", "MAT")) for t in cards)
        what = "elements" if elements == len(cards) else "cards"
        named.append(f"{len(cards):,} {what}")
    return ", ".join(parts + named)


def _name(title: str) -> str:
    return title.replace(" ", " #")


def as_python(settings: Settings, path: Path | None) -> str:
    """Code that solves the model with these settings, from any folder."""
    text = f"settings = {pprint.pformat(settings, width=100, sort_dicts=False)}\n"
    if path is None:
        return (
            f"{text}# The model in the viewer was not read from a file, so it is missing here. With the same one as `model`:\n"
            "# results = model.solve(settings)\n"
        )
    return f"import coleus\n\n{text}model = coleus.read_bdf_file({str(path)!r})\nresults = model.solve(settings)\n"


class Modes(NamedTuple):
    """What is kept of a subcase, also if its results are not."""

    frequencies: list[float]
    rigid: list[bool]
    unstable: list[bool]


class Run:
    """A solve, with the settings it was done with."""

    def __init__(self, number: int, settings: Settings, changes: list[dict[str, Any]], subcases: list[Any], modes: list[Modes]) -> None:
        self.number, self.settings, self.changes, self.modes = number, settings, changes, modes
        # None once they were dropped to save memory.
        self.subcases: list[Any] | None = subcases
        self._compared: dict[tuple[int, int], np.ndarray] = {}

    @property
    def nominal(self) -> bool:
        """Solved with the values of the file."""
        return not self.settings

    def size(self) -> int:
        """Memory of its results, in bytes: shapes, constraint forces, element forces and stresses."""
        return sum(s.result.n_bytes for s in self.subcases or [])

    def compare(self, other: Run, subcase: int) -> np.ndarray | None:
        """MAC of the modes of a subcase, one row per mode, with those of another run. None if it is not known any more."""
        key = other.number, subcase
        if key not in self._compared:
            mine, others = self.subcases, other.subcases
            if mine is None or others is None:
                return None
            self._compared[key] = mac(mine[subcase].result, others[subcase].result)
        return self._compared[key]


def mac(a: Any, b: Any) -> np.ndarray:
    """Modal assurance criterion between the modes of two results of models with the same grids.

    Modes with the same frequency can come out as any mix of each other. Such groups are compared as
    a whole: the k-th mode of one with the k-th of the other, after turning them as close to each
    other as possible. A single mode is compared with the shape in the group that is closest to it.
    """
    if not np.array_equal(np.asarray(a.g_dof_map), np.asarray(b.g_dof_map)):
        raise ValueError("the results are of different models")
    shapes = []
    for r in (a, b):
        phi = _weighted(r)
        norm = np.linalg.norm(phi, axis=0)
        shapes.append(phi / np.where(norm > 0, norm, 1))
    out = (shapes[0].T @ shapes[1]) ** 2
    equal = [_equal(r) for r in (a, b)]
    groups = [[g for g in of if len(g) > 1] for of in equal]
    for i in groups[0]:
        for j in groups[1]:
            block = np.linalg.qr(shapes[0][:, i])[0].T @ np.linalg.qr(shapes[1][:, j])[0]
            cosines = np.linalg.svd(block, compute_uv=False)
            out[np.ix_(i, j)] = 0.0
            for k, c in enumerate(cosines):
                out[i[k], j[k]] = c**2
    for table, mine, others in ((out, 0, 1), (out.T, 1, 0)):
        single = np.array([g[0] for g in equal[mine] if len(g) == 1], int)
        for j in groups[others]:
            part = ((shapes[mine][:, single].T @ np.linalg.qr(shapes[others][:, j])[0]) ** 2).sum(axis=1)
            table[np.ix_(single, j)] = part[:, None]
            # The group has room for as many as it has modes: those that are closest to it, in their order.
            for k, i in zip(j, np.sort(np.argsort(-part, kind="stable")[: len(j)])):
                table[single[i], j] = 0.0
                table[single[i], k] = part[i]
    return np.minimum(out, 1.0)


def _weighted(r: Any) -> np.ndarray:
    """Mode shapes in units of length. Rotations count so little that they only tell modes apart that
    have nothing else, such as twisting of a line of bars."""
    xyz = np.asarray(r.grid_xyz_basic).reshape(-1, 3)
    size = np.linalg.norm(np.ptp(xyz, axis=0)) if len(xyz) else 1.0
    return np.asarray(r.phi_g) * np.where(np.asarray(r.g_dof_map)[:, 1] > 3, 0.01 * (size or 1.0), 1.0)[:, None]


def equal_to(r: Any, mode: int) -> list[int]:
    """The modes with the frequency of `mode`, itself included."""
    return next(group for group in _equal(r) if mode in group)


def turned(r: Any, mode: int, shown: Any, shown_mode: int) -> bytes:
    """`mode_bytes` of a mode of `r`. If others have its frequency, it is the mix of them that is closest to a mode of `shown`."""
    group = equal_to(r, mode)
    if len(group) == 1:
        return r.mode_bytes(mode)
    share = np.linalg.lstsq(_weighted(r)[:, group], _weighted(shown)[:, shown_mode], rcond=None)[0]
    return sum(c * np.frombuffer(r.mode_bytes(k), "<f4").astype(float) for c, k in zip(share, group)).astype("<f4").tobytes()


def _equal(r: Any) -> list[list[int]]:
    """Modes in groups of the same frequency. All rigid-body modes are one group."""
    values, rigid = np.asarray(r.eigenvalues), np.asarray(r.is_rigid_body, bool)
    out: list[list[int]] = []
    for i, v in enumerate(values):
        if i and (rigid[i] and rigid[i - 1] or rigid[i] == rigid[i - 1] and abs(v - values[i - 1]) <= 1e-6 * abs(v)):
            out[-1].append(i)
        else:
            out.append([i])
    return out


def pair(table: np.ndarray) -> list[tuple[int, float] | None]:
    """For each row the column it fits best and the MAC, the best pairs first. No column is used twice."""
    out: list[tuple[int, float] | None] = [None] * table.shape[0]
    used: set[int] = set()
    for flat in np.argsort(-table, axis=None, kind="stable"):
        i, j = (int(k) for k in np.unravel_index(flat, table.shape))
        if out[i] is None and j not in used:
            out[i] = j, float(table[i, j])
            used.add(j)
            if len(used) == min(table.shape):
                break
    return out
