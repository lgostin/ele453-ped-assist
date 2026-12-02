"""Keyboard decisions of model3_label_review.py: each key changes exactly one proposal, never the verified flag."""
from models.hazards.experiments import model3_label_review as rv
from models.hazards.experiments.model3_label_candidates import VERIFIED


def doc():
    return {"flags": {VERIFIED: False}, "shapes": [{"label": "?dog", "points": [[0, 0], [10, 10]]},
                                                   {"label": "?person", "points": [[5, 5], [9, 9]]}]}


def test_accept_relabel_and_delete():
    d = doc()
    assert rv.pending(d) == 0
    assert rv.decide(d, 0, "\r")["shapes"][0]["label"] == "dog"
    assert rv.decide(d, 0, "3")["shapes"][0]["label"] == "vehicle"
    assert [s["label"] for s in rv.decide(d, 0, "x")["shapes"]] == ["?person"]


def test_unknown_keys_change_nothing_and_no_key_sets_verified():
    d = doc()
    assert rv.decide(d, 0, "k") is None
    for key in "\r x123456789-=0":
        new = rv.decide(d, 0, key)
        assert new is None or new["flags"][VERIFIED] is False
    assert d == doc()                      # decisions return a new document


def test_nothing_pending_once_every_proposal_is_decided():
    d = rv.decide(rv.decide(doc(), 0, "x"), 0, "\r")
    assert rv.pending(d) is None
