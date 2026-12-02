"""deployment/ios/pipeline_report.py: crossing-mode changes against the intervals of the next Model 1 / 2 runs."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("pipeline_report", Path(__file__).resolve().parents[2] / "deployment/ios/pipeline_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def run(model, t, every):
    return {"model": model, "capture_t": str(t), "every": str(every), "outcome": "completed"}


def test_crossing_switch_counts_matching_and_mismatching_intervals():
    interp = [{"capture_t": "0.0", "crossing": "0"}, {"capture_t": "1.0", "crossing": "1"}, {"capture_t": "5.0", "crossing": "0"}]
    runs = [run("model1_lraspp_512", 1.1, 6), run("model2_yolov8s_480x640", 1.2, 4),       # entered: both switched
            run("model1_lraspp_512", 5.2, 10), run("model2_yolov8s_480x640", 5.3, 4)]      # left: Model 2 did not
    assert report.crossing_switches(runs, interp) == {"changes": 2, "entered": 1, "next_runs_matching": 3,
                                                      "next_runs_not_matching": 1}
