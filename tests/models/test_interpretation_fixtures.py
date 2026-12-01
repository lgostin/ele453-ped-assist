"""The committed interpretation fixtures (the Swift port's reference) are complete and regenerate identically."""
import json
import math
from pathlib import Path

import pytest

from models.signals import make_interpretation_fixtures as mk
from models.signals.scenarios import SCENARIOS

FIX = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "interpretation"


def same(a, b, path="$"):
    """Equal; floats within 1e-6, except times ("t"), which must match exactly."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif path.endswith(".t"):
        assert a == b, f"{path}: time {a!r} != {b!r} (times are stored at full precision)"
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


# --------------------------------------------------------------------------- the committed files, read back as a port reads them
def walking_from(w):
    from models.context.crossing import Walking
    if w is None:
        return Walking()
    return Walking(math.radians(w["psi_deg"]), math.radians(w["sd_deg"]), w["state"], w["tracking"])


def replay_signal_fixture(fx):
    """Run a stored signal fixture through SignalInterpreter using only what the file holds."""
    from models.signals.signal_state import SignalInterpreter
    from ped_assist.contracts.types import Detection

    class Crossing:
        angle_deg = math.nan
    cross = Crossing()
    if fx["crossing_deg"] is not None:
        cross.angle_deg = fx["crossing_deg"]
    W, H = fx["frame"]
    si, got = SignalInterpreter(), []
    for r in fx["runs"]:
        dets = [Detection(d["cls"], d["conf"], tuple(d["xyxy"]), "signals") for d in r["detections"]]
        walking = walking_from(r["walking"] if "walking" in r else fx["walking"])
        yaw = r.get("camera_yaw_deg")
        o = si.update(dets, r["t"], W, H, crossing=cross, walking=walking,
                      camera_yaw=None if yaw is None else math.radians(yaw))
        got.append((r["t"], o, r["expected"]))
    return got, [(q["t"], si.state_at(q["t"]), q["expected"]) for q in fx["queries"]]


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_committed_signal_fixture_replays_from_disk(name):
    got, queries = replay_signal_fixture(committed("signals", name))
    for t, o, e in got + queries:
        assert (o.state, o.flashing, o.head_id, o.reason) == (e["state"], e["flashing"], e["head_id"], e["reason"]), \
            f"{name} at t={t!r}"


def test_window_edge_run_from_disk():
    # Swift parity finding: the run at 2.9333 s is 1.2 s (WINDOW_S) after the last stop at 1.7333 s; with times
    # rounded to 6 decimals the difference became 1.2000000000000002 and the stop left the window (WALK).
    from models.signals.signal_state import WINDOW_S
    fx = committed("signals", "dont_walk_to_walk")
    times = [r["t"] for r in fx["runs"]]
    edge = next(r for r in fx["runs"] if abs(r["t"] - 22 / 7.5) < 1e-9)
    assert edge["t"] == 22 / 7.5 and edge["t"] - 13 / 7.5 <= WINDOW_S          # stored exactly
    assert round(22 / 7.5, 6) - round(13 / 7.5, 6) > WINDOW_S                   # the old rounding crossed the edge
    got, _ = replay_signal_fixture(fx)
    at_edge = next(o for t, o, e in got if t == edge["t"])
    assert at_edge.state == edge["expected"]["state"] == "dont_walk"
    assert times == sorted(times)


@pytest.mark.parametrize("name", sorted(mk.CONTEXT_CASES))
def test_committed_context_fixture_replays_from_disk(name):
    from models.context.context_state import ContextState
    from models.context.crossing import CrossingObservation
    fx = committed("context", name)
    nan = lambda v: math.nan if v is None else v  # noqa: E731
    obs = [CrossingObservation(**{k: (nan(v) if k in ("near", "far", "lateral", "angle_deg", "elongation") else v)
                                  for k, v in o.items()}) for o in fx["observations"]]
    ctx, i = ContextState(), 0
    for q in fx["queries"]:
        while i < len(obs) and obs[i].t <= q["t"]:
            ctx.add_model1(obs[i])
            i += 1
        c, e = ctx.at(q["t"]), q["expected"]
        assert (c.crossing_mode, c.aligned) == (e["crossing_mode"], e["aligned"]), f"{name} at {q['t']}"
        assert (e["angle_deg"] is None) == math.isnan(c.angle_deg)
