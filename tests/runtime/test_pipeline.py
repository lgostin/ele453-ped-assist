"""Model loading in the pipeline (no model files or GPU needed)."""
import pytest

from ped_assist.pipeline import load_detectors


@pytest.mark.parametrize("path", ["artifacts/missing/best.pt", "artifacts\\missing\\best.pt"])
def test_missing_weights_are_skipped_not_loaded(path, capsys):
    # A missing file path is skipped with a message; with no models left the run stops cleanly.
    with pytest.raises(SystemExit, match="no detectors loaded"):
        load_detectors({"models": [{"role": "infra", "weights": path}]})
    assert "skipping infra model" in capsys.readouterr().out
