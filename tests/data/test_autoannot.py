"""Tests for the offline auto-annotation tooling in data/autoannot (stdlib unittest; also collected by pytest).

CPU only, synthetic images, no data root, no GPU, no network, no model weights. The machine-specific site.json is
replaced by a temporary one through $PEDASSIST_SITE before any tool module is imported.

    python -m pytest -q tests/data/test_autoannot.py
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "data" / "autoannot"
SCRIPTS = TOOL / "scripts"

_TMP = tempfile.TemporaryDirectory(prefix="autoannot_test_")
TMP = Path(_TMP.name)
(TMP / "site.json").write_text(json.dumps({
    "data_root": str(TMP / "recordings"), "prepared_root": str(TMP / "prepared"),
    "acquisition_handoff": str(TMP / "handoff"), "decoder_dir": str(TMP / "decoder"), "guard": str(TMP / "guard.py"),
    "labelme_python": sys.executable, "labelme_launcher": str(TMP / "labelme_isolated.py"), "review_repo": str(REPO),
    "python": sys.executable, "out_root": str(TMP / "work"), "max_vram_gb": 13, "gpu_job_mem_gb": 16, "hf_offline": True}))
os.environ["PEDASSIST_SITE"] = str(TMP / "site.json")
sys.path.insert(0, str(SCRIPTS))

import check_frozen  # noqa: E402
import export_proposals  # noqa: E402
import lola_signals  # noqa: E402
import signal_track_review as T  # noqa: E402
import site_paths  # noqa: E402

CHILD_ENV = dict(os.environ, PEDASSIST_SITE=str(TMP / "site.json"), PYTHONUTF8="1")


def run_script(name, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / name), *map(str, args)], capture_output=True, text=True,
                          env=CHILD_ENV, timeout=300)


def synthetic_window(d: Path, n=20):
    """n synthetic 10 fps frames of one moving signal housing, plus a detection on every frame."""
    import cv2
    fr = d / "frames"; fr.mkdir(parents=True)
    rng = np.random.default_rng(453)
    base = cv2.resize(cv2.GaussianBlur((rng.random((240, 180)) * 255).astype("uint8"), (5, 5), 0), (1440, 1920))
    rows, dets = [], []
    for k in range(n):
        img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR); x, y = 600 + 6 * k, 700 + 2 * k
        cv2.rectangle(img, (x, y), (x + 60, y + 110), (30, 30, 30), -1)
        cv2.circle(img, (x + 30, y + 30), 18, (40, 120, 255), -1); cv2.circle(img, (x + 30, y + 80), 18, (220, 230, 230), -1)
        for j in range(12):
            cv2.circle(img, (x + 5 + 5 * j, y + 55), 2, (255, 255, 255), -1)
        p = fr / f"pedassist__test__{1000 + k}.jpg"; cv2.imwrite(str(p), img)
        rows.append({"set": "test", "session": "test", "frame_id": 1000 + k, "t": round(k / 10, 3), "image": p.as_posix(),
                     "width": 1440, "height": 1920})
        dets.append({"image": p.as_posix(), "boxes": [{"cls": "ped_signal", "score": 0.6, "xyxy": [x, y, x + 60, y + 110], "prompt": "synthetic"}]})
    with open(d / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(d / "dets.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in dets)
    return rows


class TestConfiguration(unittest.TestCase):
    def test_frozen_classifier_unchanged(self):
        bad, cfg = check_frozen.check()
        self.assertEqual(bad, [], "classify_signals.py prompt / state mapping / crop differ from the frozen v1 hashes")
        self.assertTrue(cfg["model"].startswith("Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b0"), cfg["model"])

    def test_model_revisions_pinned(self):
        pins = json.loads((TOOL / "configs" / "models.json").read_text())
        files = json.loads((TOOL / "configs" / "model_files.json").read_text())
        for repo in ("iSEE-Laboratory/llmdet_large", "Qwen/Qwen3-VL-4B-Instruct"):
            self.assertRegex(pins[repo], r"^[0-9a-f]{40}$")
            self.assertEqual(files[repo]["revision"], pins[repo])

    def test_site_paths_resolve_relative_to_tool_folder(self):
        self.assertEqual(site_paths.path("python"), Path(sys.executable))
        self.assertEqual(site_paths.value("max_vram_gb"), 13)
        self.assertIsNone(site_paths.value("no_such_key"))

    def test_example_site_has_every_key(self):
        ex = json.loads((TOOL / "site.example.json").read_text())
        for k in ("data_root", "prepared_root", "acquisition_handoff", "decoder_dir", "guard", "labelme_python",
                  "labelme_launcher", "review_repo", "python", "out_root", "max_vram_gb", "gpu_job_mem_gb"):
            self.assertIn(k, ex)
        self.assertLessEqual(ex["max_vram_gb"], 13, "the shipped default must be the conservative 13 GB guard limit")


class TestSessionGate(unittest.TestCase):
    def test_held_out_and_unlisted_sessions_refused(self):
        for s in ("20261201-074027", "20261201-173740", "20261202-090000", "20991231-000000"):
            with self.assertRaises(SystemExit, msg=s):
                lola_signals.allowed(s)

    def test_development_session_allowed(self):
        self.assertIsNone(lola_signals.allowed("20261201-171451"))


class TestModel2Windows(unittest.TestCase):
    """--window: only the seven listed Model 2 development WALK windows; session ids come from Lola's intervals.json."""

    def intervals(self, spec):
        p = TMP / "intervals.json"; p.write_text(json.dumps(spec)); return p

    def test_listed_window_resolves(self):
        p = self.intervals({"walk7": {"session": "20261202-093816", "onsets": ["02:07", "03:31"]}})
        self.assertEqual(lola_signals.window("walk7_03m31", p), ("20261202-093816", 201.0, 231.0))

    def test_refusals(self):
        cases = [
            ("walk4_01m00", {"walk4": {"session": "20261202-092337", "onsets": ["01:00"]}}),       # not a listed window
            ("walk7_03m31", {"walk7": {"session": "20261202-092337", "onsets": ["03:31"]}}),       # held-out session
            ("walk7_03m31", {"walk7": {"session": "20261202-093816", "onsets": ["02:07"]}}),       # onset not annotated
            ("walk7_03m31", {"walk7": {"session": "20261201-074027", "onsets": ["03:31"]}}),       # held out (1 Dec)
            ("walk7_03m31", {"walk7": {"session": "20261130-151440", "onsets": ["03:31"]}}),       # not a 2 Dec walk
            ("walk7_03m31", {}),                                                                   # walk missing
        ]
        for name, spec in cases:
            with self.assertRaises(SystemExit, msg=f"{name} {spec}"):
                lola_signals.window(name, self.intervals(spec))

    def test_seven_windows_listed(self):
        cfg = json.loads((TOOL / "configs" / "m2_dev_windows.json").read_text())
        self.assertEqual(len(cfg["windows"]), 7)
        self.assertEqual((cfg["pre_s"], cfg["post_s"]), (10, 20))       # onset - 10 s to onset + 20 s (Daniel, 2 Dec)
        self.assertFalse({w["walk"] for w in cfg["windows"]} & set(cfg["held_out_walks"]))


class TestCandidateV2D(unittest.TestCase):
    """Experimental candidate D is opt-in, hash-checked, and identical to the benchmarked crop_variants variant D."""

    @classmethod
    def setUpClass(cls):
        # classify_signals (the frozen v1 crop and prompt) imports torch / transformers at module level for its GPU
        # main(); the functions under test need neither, so stand-ins are used when they are not installed.
        import types
        for mod, names in (("torch", ()), ("transformers", ("AutoModelForImageTextToText", "AutoProcessor"))):
            try:
                __import__(mod)
            except ImportError:
                stub = types.ModuleType(mod)
                for n in names:
                    setattr(stub, n, None)
                sys.modules[mod] = stub

    def test_hashes_and_v1_untouched(self):
        import signal_classifier_v2d as V
        self.assertEqual(V.check(), [])
        cfg = json.loads((TOOL / "configs" / "signal_classifier_candidate_v2D.json").read_text())
        self.assertIn("EXPERIMENTAL", cfg["status"])
        self.assertEqual(cfg["configuration"]["prompt"], V.d_prompt())

    def test_identical_to_benchmarked_variant(self):
        from PIL import Image
        import crop_variants
        import signal_classifier_v2d as V
        rng = np.random.default_rng(7)
        img = Image.fromarray((rng.random((480, 640, 3)) * 255).astype("uint8"))
        for xyxy in ([300.0, 200.0, 330.0, 260.0], [5.0, 5.0, 25.0, 60.0], [600.0, 400.0, 639.0, 479.0]):
            a, pa = V.d_input(img, xyxy); b, pb = crop_variants.make_input("D", img, xyxy)
            self.assertEqual(pa, pb)
            self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))

    def test_default_classifier_is_v1(self):
        self.assertEqual(lola_signals.CLASSIFIERS["v1"], ("scripts/classify_signals.py", "signal_classifier_frozen_v1"))


class TestModel3AProposalPolicy(unittest.TestCase):
    policy = json.loads((TOOL / "configs" / "export_policy.json").read_text())

    @staticmethod
    def box(cls, xyxy, score=0.9):
        return {"cls": cls, "xyxy": xyxy, "score": score, "prompt": cls}

    def test_agreement_classes_need_both_teachers(self):
        one = {"yoloe-26x": [self.box("pole", [0, 0, 10, 100])], "llmdet-large": []}
        both = {"yoloe-26x": [self.box("pole", [0, 0, 10, 100])], "llmdet-large": [self.box("pole", [1, 0, 10, 100])]}
        self.assertEqual(export_proposals.fuse(one, {}, self.policy), [])
        fused = export_proposals.fuse(both, {}, self.policy)
        self.assertEqual(len(fused), 1)
        self.assertEqual(set(fused[0]["scores"]), {"yoloe-26x", "llmdet-large"})

    def test_primary_teacher_and_llmdet_exceptions(self):
        per = {"yoloe-26x": [], "llmdet-large": [self.box("person", [0, 0, 50, 100]), self.box("vehicle", [100, 0, 300, 100])]}
        self.assertEqual([f["cls"] for f in export_proposals.fuse(per, {}, self.policy)], ["vehicle"],
                         "LLMDet-only boxes are kept only for its listed classes (vehicle, stairs)")
        per = {"yoloe-26x": [self.box("person", [0, 0, 50, 100])], "llmdet-large": []}
        self.assertEqual([f["cls"] for f in export_proposals.fuse(per, {}, self.policy)], ["person"])

    def test_threshold_applied(self):
        per = {"yoloe-26x": [self.box("person", [0, 0, 50, 100], 0.2)]}
        self.assertEqual(export_proposals.fuse(per, {"yoloe-26x": {"person": 0.3}}, self.policy), [])


class TestStateLogic(unittest.TestCase):
    def test_intervals_and_flashing_key(self):
        st = ["walk"] * 20 + sum([["dont_walk"] * 5 + ["unknown"] * 5 for _ in range(4)], []) + ["dont_walk"] * 20
        ivs = T.intervals(list(range(len(st))), st)
        self.assertEqual(ivs[0][0], "walk")
        self.assertEqual(T.flashing_run(ivs, 1), (20, 59, 8))
        self.assertIsNone(T.flashing_run(ivs, 0))
        rv = {"tracks": {"0": {"frames": list(range(len(st))), "states": list(st), "interval_ok": []}}}
        out = T.flash_key(rv, "0", T.flashing_run(ivs, 1))
        tr = out["tracks"]["0"]
        self.assertEqual(tr["states"][20:60], ["unknown"] * 40)
        self.assertEqual(tr["states"][:20], ["walk"] * 20)
        self.assertEqual(tr["states"][60:], ["dont_walk"] * 20)
        self.assertEqual(rv["tracks"]["0"]["states"], st, "flash_key must not modify its input")

    def test_sampling_never_spreads_a_state_without_two_agreeing_samples(self):
        import flash_sim
        rng = random.Random(453)
        seq = flash_sim.truth_seq(55, 0.5, 0.3)
        fr, ivs, calls = flash_sim.run(seq, 0.5, 0.0, rng, TMP / "flash")
        self.assertEqual(len(fr), len(seq))
        self.assertFalse(any(r["state"] == "walk" for r, s in zip(fr, seq) if s != "walk"),
                         "a perfect classifier must never yield WALK on a non-WALK frame")
        self.assertTrue(any(r["state"] == "dark" for r, s in zip(fr, seq) if s == "dark"), "flashing must stay visible")
        self.assertLess(calls, len(seq), "sampling must classify fewer frames than every-frame classification")


class TestPipelineEndToEnd(unittest.TestCase):
    """Flow tracking -> intervals -> track review decisions -> verified YOLO export, on synthetic frames."""

    def test_track_review_export(self):
        d = TMP / "window"; rows = synthetic_window(d)
        r = run_script("signal_multirate.py", "track", "--frames", d / "frames.csv", "--dets", d / "dets.jsonl",
                       "--out", d / "mr", "--det-every", "5")
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        s = json.loads((d / "mr" / "track_summary.json").read_text())
        self.assertEqual((s["tracks"], s["tracked_boxes"]), (1, len(rows)))

        boxes = [json.loads(line) for line in open(d / "mr" / "boxes.jsonl")]
        with open(d / "mr" / "states.jsonl", "w") as f:            # stand-in classifier: dont_walk, then walk
            f.writelines(json.dumps({**b, "state": "dont_walk" if b["k"] < 10 else "walk", "answer": "synthetic"}) + "\n" for b in boxes)
        r = run_script("signal_multirate.py", "intervals", "--out", d / "mr")
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertEqual([iv["state"] for iv in csv.DictReader(open(d / "mr" / "intervals.csv"))], ["dont_walk", "walk"])

        rv = T.initial_review(T.load(d / "mr"))
        rv, _, _ = T.track_key(rv, "0", 0, "p")
        for iv in T.intervals(rv["tracks"]["0"]["frames"], rv["tracks"]["0"]["states"]):
            rv = T.interval_key(rv, "0", iv, "enter")
        fs = sorted({b["image"] for b in boxes})
        rv["complete"] = {fs[0]: {"verified": True}, fs[10]: {"verified": True}, fs[5]: {"verified": False}}
        (d / "mr" / "track_review.json").write_text(json.dumps(rv))

        T.export(d / "mr", d / "verified_labelme")
        r = run_script("signal_export_verified.py", "--folders", d / "verified_labelme", "--out", d / "yolo",
                       "--drop", "veh_unknown", "--exhaustive", "ped_go", "ped_stop", "ped_countdown", "ped_unknown", "aps_button")
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        labs = {p.name: p.read_text().split()[0] for p in (d / "yolo" / "labels").glob("*.txt")}
        self.assertEqual(sorted(labs.values()), ["0", "1"], "only the two verified frames: ped_go (0) and ped_stop (1)")

        r = run_script("review_stats.py", "--dir", d / "mr", "--out", d / "stats.json")
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertTrue((d / "stats.json").exists())


def site_probe(site: dict, code: str) -> dict:
    """Run `code` (which prints JSON) in a fresh interpreter whose site_paths reads `site` (site_paths reads at import)."""
    p = TMP / f"site_{abs(hash(json.dumps(site, sort_keys=True)))}.json"; p.write_text(json.dumps(site))
    r = subprocess.run([sys.executable, "-I", "-c", f"import sys, json; sys.path.insert(0, {str(SCRIPTS)!r}); import site_paths\n{code}"],
                       capture_output=True, text=True, env=dict(os.environ, PEDASSIST_SITE=str(p)), timeout=60)
    assert r.returncode == 0, r.stderr[-500:]
    return json.loads(r.stdout.strip().splitlines()[-1])


class TestPortability(unittest.TestCase):
    """Integration validation 2026-12-02: worktree portability, model cache location, isolated-mode guard, output dirs."""

    def test_repository_dependencies_default_to_this_checkout(self):
        got = site_probe({"data_root": str(TMP)}, "print(json.dumps({k: str(site_paths.path(k)) for k in site_paths.REPO_KEYS}))")
        self.assertEqual(Path(got["guard"]), (REPO / "scripts" / "guarded_run.py").resolve())
        self.assertEqual(Path(got["labelme_launcher"]), (REPO / "scripts" / "labelme_isolated.py").resolve())
        self.assertEqual(Path(got["decoder_dir"]), (REPO / "deployment" / "ios").resolve())
        self.assertEqual(Path(got["review_repo"]), REPO.resolve())

    def test_example_site_resolves_inside_the_checkout(self):
        ex = json.loads((TOOL / "site.example.json").read_text())
        got = site_probe(ex, "print(json.dumps({k: site_paths.outside_checkout(k) for k in site_paths.REPO_KEYS}))")
        self.assertEqual(got, {k: False for k in got}, "site.example.json must not point outside the checkout")

    def test_foreign_checkout_is_detected(self):
        if not (REPO / ".git").exists():
            self.skipTest("not a git checkout")
        got = site_probe({"guard": str(TMP / "other_checkout" / "scripts" / "guarded_run.py")},
                         "print(json.dumps(site_paths.outside_checkout('guard')))")
        self.assertTrue(got)

    def test_model_cache_from_site_file(self):
        ext = TMP / "external_hf_cache"
        got = site_probe({"hf_home": str(ext), "hf_offline": True},
                         "e = site_paths.tool_env({}); print(json.dumps([e['HF_HOME'], e.get('HF_HUB_OFFLINE'), e['TMP']]))")
        self.assertEqual(Path(got[0]), ext)
        self.assertEqual(got[1], "1")
        self.assertTrue(Path(got[2]).is_dir(), "temporary folder is created for the child jobs")
        default = site_probe({}, "print(json.dumps(site_paths.tool_env({})['HF_HOME']))")
        self.assertEqual(Path(default), (TOOL / "cache" / "hf").resolve())

    def test_verify_only_never_downloads(self):
        try:
            import huggingface_hub  # noqa: F401
        except ImportError:
            self.skipTest("huggingface_hub not installed in this environment")
        p = TMP / "site_verify.json"; p.write_text(json.dumps({"hf_home": str(TMP / "empty_hf_cache")}))
        r = subprocess.run([sys.executable, "-I", str(SCRIPTS / "fetch_models.py"), "--verify-only"], capture_output=True, text=True,
                           env=dict(os.environ, PEDASSIST_SITE=str(p)), timeout=120)
        self.assertEqual(r.returncode, 1, "an empty cache must fail verification")
        self.assertIn("not in this cache", r.stdout)
        self.assertFalse(any((TMP / "empty_hf_cache").rglob("*.safetensors")), "nothing may be downloaded")

    def test_output_folder_created(self):
        out = TMP / "new_out_root" / "nested"
        got = site_probe({"out_root": str(out)}, "print(json.dumps(str(site_paths.ensure_dir('out_root'))))")
        self.assertTrue(Path(got).is_dir())

    def test_psutil_pinned(self):
        req = (TOOL / "requirements.txt").read_text()
        self.assertRegex(req, r"(?m)^psutil==\d+\.\d+\.\d+$")

    def test_guard_runs_in_isolated_mode(self):
        """Every guard launch passes -I, so a psutil found only in user site-packages cannot mask a missing install."""
        import run_review
        calls = []

        class Done:
            returncode = 0

        def fake_run(cmd, **kw):
            calls.append(cmd); return Done()
        saved = lola_signals.subprocess.run, run_review.subprocess.run
        lola_signals.subprocess.run = run_review.subprocess.run = fake_run
        try:
            lola_signals.guarded(TMP / "g1", ["scripts/x.py"], gpu=True)
            lola_signals.guarded(TMP / "g2", ["scripts/x.py"], gpu=False)
            run_review.light(TMP / "g3.csv", ["scripts/x.py"])
        finally:
            lola_signals.subprocess.run, run_review.subprocess.run = saved
        self.assertEqual(len(calls), 3)
        for cmd in calls:
            self.assertEqual(cmd[1], "-I", cmd)
        src = (SCRIPTS / "selftest.py").read_text(encoding="utf-8")
        self.assertIn('[sys.executable, "-I", str(ROOT / "scripts" / "guarded_infer.py")', src)
        self.assertNotIn('HF_HOME=str(ROOT / "cache" / "hf")', src, "selftest must use site.json hf_home")


class TestNoPrivateArtifacts(unittest.TestCase):
    """Regression guard: the tool folder holds code, configs and text summaries only."""
    BAD_EXT = {".jpg", ".jpeg", ".png", ".heic", ".mov", ".mp4", ".npz", ".npy", ".pt", ".pth", ".safetensors", ".bin", ".zip"}
    BAD_TXT = [re.compile(p) for p in (r"[A-Za-z]:[\\/]+Users[\\/]", r"[A-Za-z]:[\\/]+Projects[\\/]", r"\bhf_[A-Za-z0-9]{20,}",
                                       r"\bsk-[A-Za-z0-9]{20,}", r"[\w.+-]+@[\w-]+\.(?:edu|com|org)\b")]

    def test_tool_folder_clean(self):
        ignored = {".venv", "cache", "tools", "weights", "work", "runs", "proxy", "pilot", "logs", "vendor", "__pycache__"}
        for p in TOOL.rglob("*"):
            if not p.is_file() or ignored & set(p.relative_to(TOOL).parts) or p.name == "site.json":
                continue
            self.assertNotIn(p.suffix.lower(), self.BAD_EXT, str(p))
            txt = p.read_text(encoding="utf-8", errors="replace")
            for rx in self.BAD_TXT:
                self.assertIsNone(rx.search(txt), f"{p.relative_to(TOOL)}: {rx.pattern}")


if __name__ == "__main__":
    unittest.main()
