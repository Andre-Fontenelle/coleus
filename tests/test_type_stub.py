"""Keep the hand-written `_core.pyi` in step with the compiled extension."""
from __future__ import annotations

import ast
import inspect
from collections.abc import Callable
from pathlib import Path

import pytest

STUB = Path(__file__).resolve().parent.parent / "python" / "coleus" / "_core.pyi"

# A signature is a list of (name, kind, default); a property is the string "property".
Signature = list[tuple[str, str, object]]


def _stub_signature(fn: ast.FunctionDef) -> Signature:
    a = fn.args
    pos = [*a.posonlyargs, *a.args]
    pos_defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    pairs = [(p, "positional", d) for p, d in zip(pos, pos_defaults)]
    pairs += [(a.vararg, "positional", None)] if a.vararg else []
    pairs += [(p, "keyword", d) for p, d in zip(a.kwonlyargs, a.kw_defaults)]
    return [
        (p.arg, kind, inspect.Parameter.empty if d is None else ast.literal_eval(d))
        for p, kind, d in pairs
        if p.arg != "self"
    ]


def _runtime_signature(fn: Callable[..., object]) -> Signature:
    return [
        (p.name, "keyword" if p.kind is p.KEYWORD_ONLY else "positional", p.default)
        for p in inspect.signature(fn).parameters.values()
        if p.name != "self"
    ]


def _stub_api() -> dict[str, object]:
    api: dict[str, object] = {}
    for node in ast.parse(STUB.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            api[node.name] = _stub_signature(node)
        elif isinstance(node, ast.ClassDef):
            api[node.name] = "class"
            for m in node.body:
                if isinstance(m, ast.FunctionDef) and not m.name.startswith("_"):
                    is_prop = any(isinstance(d, ast.Name) and d.id == "property" for d in m.decorator_list)
                    api[f"{node.name}.{m.name}"] = "property" if is_prop else _stub_signature(m)
    return api


def _runtime_api(module: object) -> dict[str, object]:
    api: dict[str, object] = {}
    for name, obj in vars(module).items():
        if name.startswith("_"):
            continue
        if not isinstance(obj, type):
            api[name] = _runtime_signature(obj)
            continue
        api[name] = "class"
        for member, value in vars(obj).items():
            if not member.startswith("_"):
                is_prop = inspect.isdatadescriptor(value)
                api[f"{name}.{member}"] = "property" if is_prop else _runtime_signature(value)
    return api


@pytest.mark.rust_only
def test_stub_matches_extension() -> None:
    """Names, property/method kinds, parameters and defaults agree (types are not checked)."""
    stub, runtime = _stub_api(), _runtime_api(pytest.importorskip("coleus._core"))
    assert sorted(runtime.keys() - stub.keys()) == [], "missing from _core.pyi"
    assert sorted(stub.keys() - runtime.keys()) == [], "in _core.pyi but not in the extension"
    assert {k: v for k, v in stub.items() if v != runtime[k]} == {}, "signature differs from the extension"


@pytest.mark.rust_only
def test_package_exports_the_public_api_of_the_extension() -> None:
    coleus = pytest.importorskip("coleus")
    internal = {"verify_numpy_abi3", "solve_spd_smoke"}
    assert set(_runtime_api(coleus._core)) & set(vars(coleus._core)) - internal == set(coleus.__all__) - {"io", "viewer"}
    for name in coleus.__all__:
        obj = getattr(coleus, name)
        if isinstance(obj, type):
            assert obj.__module__ == "coleus"
