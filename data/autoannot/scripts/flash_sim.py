"""Flashing DON'T WALK vs the multi-rate state logic (reports/CROP_VARIANTS_REGISTRATION.md, flashing part). Runs the
REAL signal_multirate.py sample / refine / intervals code on synthetic tracks with a simulated classifier. No images.

Track (10 fps): WALK 5 s -> flashing DON'T WALK 10 s (lit hand / dark at f flashes per minute, duty d, random phase)
-> steady DON'T WALK 5 s. Simulated classifier: lit -> dont_walk, dark -> dark, WALK -> walk; with probability e a
frame's answer is replaced by a random wrong state (vehicle_signal / unreadable / dark / dont_walk).

  python -I scripts/flash_sim.py [--trials 200]  -> runs/flash_sim/report.json
"""
import argparse, collections, itertools, json, random, shutil, sys
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import signal_multirate as M  # noqa: E402

OUT = ROOT / "runs" / "flash_sim"
WRONG = ["vehicle_signal", "unreadable", "dark", "dont_walk", "walk"]


def truth_seq(fpm, duty, phase, fps=10):
    seq = []
    for k in range(20 * fps):
        t = k / fps
        if t < 5:
            seq.append("walk")
        elif t < 15:
            per = 60 / fpm
            seq.append("dont_walk" if ((t - 5 + phase) % per) / per < duty else "dark")
        else:
            seq.append("dont_walk")
    return seq


def run(seq, period, err, rng, d):
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    with open(d / "boxes.jsonl", "w") as f:
        for k, _ in enumerate(seq):
            f.write(json.dumps({"image": f"f{k:04d}", "t": k / 10, "k": k, "track": 0, "xyxy": [0, 0, 10, 20], "src": "det"}) + "\n")
    answers = {}

    def classify(path):                                         # simulated frozen classifier on the requested boxes
        new = 0
        with open(d / "states.jsonl", "a") as f:
            for r in map(json.loads, open(path)):
                k = r["k"]
                if k not in answers:
                    s = seq[k]
                    if rng.random() < err:
                        s = rng.choice([w for w in WRONG if w != s])
                    answers[k] = s; new += 1
                f.write(json.dumps({**r, "state": answers[k]}) + "\n")
        return new
    M.cmd_sample(Namespace(out=d, period=period)); calls = classify(d / "cls_round0.jsonl")
    for _ in range(12):
        M.cmd_refine(Namespace(out=d))
        last = max(d.glob("cls_round*.jsonl"), key=lambda p: int(p.stem[9:]))
        if not last.stat().st_size:
            break
        calls += classify(last)
    M.cmd_intervals(Namespace(out=d))
    fr = sorted((json.loads(l) for l in open(d / "frames.jsonl")), key=lambda r: r["t"])
    ivs = list(__import__("csv").DictReader(open(d / "intervals.csv")))
    return fr, ivs, calls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=200)
    a = ap.parse_args()
    import io, contextlib
    rng = random.Random(453); rep = []
    for period, err in itertools.product((0.5, 0.2), (0.0, 0.05, 0.10)):
        c = collections.Counter(); n_iv = []; calls = []
        for _ in range(a.trials):
            fpm, duty, phase = rng.uniform(50, 60), rng.uniform(0.4, 0.6), rng.uniform(0, 2)
            seq = truth_seq(fpm, duty, phase)
            with contextlib.redirect_stdout(io.StringIO()):
                fr, ivs, k = run(seq, period, err, rng, OUT / "tmp")
            calls.append(k)
            fl = [(r, s) for r, s in zip(fr, seq) if 5 <= r["t"] < 15]
            dark = [r for r, s in fl if s == "dark"]
            c["dark_frames"] += len(dark)
            c["dark_filled_as_dont_walk"] += sum(r["state"] == "dont_walk" and r["evidence"] == "interval" for r in dark)
            c["dark_frames_classified_dark"] += sum(r["state"] == "dark" for r in dark)
            c["flash_frames_assigned_walk"] += sum(r["state"] == "walk" for r, s in fl if s != "walk")
            c["nonwalk_frames_assigned_walk"] += sum(r["state"] == "walk" for r, s in zip(fr, seq) if s != "walk")
            c["trials_flash_visible"] += any(r["state"] == "dark" for r in dark)       # reviewer sees the flashing
            n_iv.append(sum(1 for iv in ivs if 5 <= float(iv["t_start"]) < 15))
        rep.append({"period_s": period, "classifier_error": err, "trials": a.trials,
                    "flashing_visible_in_trials": f"{c['trials_flash_visible']}/{a.trials}",
                    "dark_frames_wrongly_filled_as_steady_dont_walk": f"{c['dark_filled_as_dont_walk']}/{c['dark_frames']} ({c['dark_filled_as_dont_walk'] / c['dark_frames']:.1%})",
                    "flash_frames_assigned_walk": c["flash_frames_assigned_walk"],
                    "nonwalk_frames_assigned_walk_whole_track": c["nonwalk_frames_assigned_walk"],
                    "intervals_in_10s_flashing_median": sorted(n_iv)[len(n_iv) // 2],
                    "classifier_calls_per_200_frames_median": sorted(calls)[len(calls) // 2]})
        print(json.dumps(rep[-1]))
    shutil.rmtree(OUT / "tmp", ignore_errors=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
