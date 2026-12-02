"""Keyboard review of Model 2 signal proposals (folders written by lola_signals.py), using the project's existing
reviewer models/hazards/experiments/model3_label_review.py UNCHANGED: it is imported read-only and only its class list
is replaced in memory by the 9 Model 2 classes (keys 1-9), and the image flag is verified_all_signal_classes.

  <guard python> <guard> --light --job-mem-gb 3 --log <folder>/review_guard.csv -- <venv python> -I scripts/signal_review.py
      --folder <out>/review [--limit 10]

Keys: Enter/Space accept the yellow proposal, x delete, 1-9 relabel (1 ped_go, 2 ped_stop, 3 ped_countdown,
4 ped_unknown, 5 veh_red, 6 veh_yellow, 7 veh_green, 8 veh_unknown, 9 aps_button), z undo, d draw/fix in labelme
(missed signals, APS buttons), v = every signal and APS button in the image is boxed, n next, q quit.
Proposal descriptions show the track, detector score, the VLM's raw answer and whether the state was CONFIRMED.
review_times.csv in the folder records seconds per image (for the labour-savings estimate).
"""
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_paths  # noqa: E402
sys.path.insert(0, str(site_paths.path("review_repo")))
import models.hazards.experiments.model3_label_review as R  # noqa: E402

M2 = ["ped_go", "ped_stop", "ped_countdown", "ped_unknown", "veh_red", "veh_yellow", "veh_green", "veh_unknown", "aps_button"]
R.CLASSES_3A = M2
R.CLASS_KEYS = "123456789"
FLAG = "verified_all_signal_classes"

if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="review only this many unverified images (random, fixed seed)")
    ap.add_argument("--seed", type=int, default=453)
    a = ap.parse_args()
    R.review(a.folder, a.limit, a.seed, FLAG)
