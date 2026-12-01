"""The committed interpretation fixtures (the Swift port's reference) are complete and regenerate identically."""
import json
import math
from pathlib import Path

import pytest

from models.signals import make_interpretation_fixtures as mk
from models.signals.scenarios import SCENARIOS

FIX = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "interpretation"


def same(a, b, path="$"):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def committed(sub, name):
    return json.loads((FIX / sub / f"{name}.json").read_text())


def test_fixture_set_is_complete():
    assert {p.stem for p in (FIX / "signals").glob("*.json")} == set(SCENARIOS)
    assert {p.stem for p in (FIX / "crossing").glob("*.json")} == set(mk.CROSSING_CASES)
    assert {p.stem for p in (FIX / "context").glob("*.json")} == set(mk.CONTEXT_CASES)
    assert len(json.loads((FIX / "schedule.json").read_text())) == 300


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_signal_fixture_regenerates(name):
    same(json.loads(json.dumps(mk.signal_fixture(name))), committed("signals", name))


@pytest.mark.parametrize("name", sorted(mk.CROSSING_CASES))
def test_crossing_fixture_regenerates(name):
    same(json.loads(json.dumps(mk.crossing_fixture(*mk.CROSSING_CASES[name]))), committed("crossing", name))


@pytest.mark.parametrize("name", sorted(mk.CONTEXT_CASES))
def test_context_fixture_regenerates(name):
    same(json.loads(json.dumps(mk.context_fixture(*mk.CONTEXT_CASES[name]))), committed("context", name))
