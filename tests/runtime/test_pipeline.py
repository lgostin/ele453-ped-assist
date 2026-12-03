"""Model loading in the pipeline (no model files or GPU needed)."""
import pytest

from ped_assist.pipeline import load_detectors


@pytest.mark.parametrize("path", ["artifacts/missing/best.pt", "artifacts\\missing\\best.pt"])
def test_missing_weights_are_skipped_not_loaded(path, capsys):
    # A missing file path is skipped with a message; with no models left the run stops cleanly.
    with pytest.raises(SystemExit, match="no detectors loaded"):
        load_detectors({"models": [{"role": "infra", "weights": path}]})
    assert "skipping infra model" in capsys.readouterr().out


def test_partial_load_reports_the_missing_model(monkeypatch, capsys):
    # One model loads, one is missing: the run continues but the missing model is returned and warned about,
    # so the summary can mark the run as incomplete instead of looking like a full run.
    monkeypatch.setattr("ped_assist.pipeline.build_detector", lambda m: type("Stub", (), {"name": m["weights"]})())
    cfg = {"models": [{"role": "hazard", "weights": "yolov8n.pt"},
                      {"role": "infra", "weights": "artifacts/missing/best.pt"}]}
    dets, missing = load_detectors(cfg)
    assert [d.name for d in dets] == ["yolov8n.pt"]
    assert missing == [{"role": "infra", "weights": "artifacts/missing/best.pt"}]
    assert "WARNING: skipping infra model" in capsys.readouterr().out


@pytest.mark.parametrize("path", ["yolov8n.pt", "artifacts/missing/best.pt", "artifacts\\missing\\best.pt"])
def test_only_bare_model_names_reach_the_loader(path, monkeypatch, capsys):
    # Regression for the macOS / Linux case: a path with either separator is a file to check, on every OS;
    # only a bare name (which Ultralytics downloads) goes to the loader without an existence check.
    monkeypatch.setattr("ped_assist.pipeline.build_detector", lambda m: type("Stub", (), {"name": m["weights"]})())
    cfg = {"models": [{"role": "hazard", "weights": "yolov8n.pt"}, {"role": "infra", "weights": path}]}
    dets, missing = load_detectors(cfg)
    bare = path == "yolov8n.pt"
    assert [d.name for d in dets] == ["yolov8n.pt"] + ([path] if bare else [])
    assert missing == ([] if bare else [{"role": "infra", "weights": path}])
