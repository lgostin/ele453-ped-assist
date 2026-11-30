"""Unit tests for the dataset tooling in data/ (stdlib unittest; also collected by pytest).

    python -m unittest discover -s tests/data -t . -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from data.audit.dedup import UnionFind, find_duplicates, hamming_pairs, hex_to_u64  # noqa: E402
from data.preparation.export import link_or_copy, safe_name, yolo_line  # noqa: E402
from data.audit.imagescan import phash_from_gray  # noqa: E402
from data.preparation.ontology import SignalMapper, load_ontology  # noqa: E402
from data.adapters.parsers import ceymo_group, fpv_video_id, parse_yolo_text, roboflow_source_stem, sequence_key  # noqa: E402
from data.preparation.splits import assign, clean_eval_flag, split_groups  # noqa: E402
from data.audit.validate import box_flags, iou_xywh  # noqa: E402


class TestYoloParsing(unittest.TestCase):
    def test_valid_and_invalid_lines(self):
        txt = "0 0.5 0.5 0.1 0.2\n\n3 0.1 0.1 0.05 0.05\n9 0.5 0.5 0.1 0.1\n1 0.1 0.2 0.3 0.4 0.5 0.6\n1 0.1 0.2 0.3 0.4 0.5 0.6 0.7\nfoo\n"
        objs, probs = parse_yolo_text(txt, n_classes=8)
        self.assertEqual([o["cls_id"] for o in objs], [0, 3])
        self.assertEqual(objs[1]["line"], 3)
        codes = [c for c, _ in probs]
        self.assertIn("bad_class_id", codes)
        self.assertIn("polygon_line", codes)
        self.assertIn("malformed_line", codes)

    def test_empty_file(self):
        self.assertEqual(parse_yolo_text("", 3), ([], []))

    def test_polygon_to_box(self):
        # Triangle (0.1, 0.2), (0.5, 0.2), (0.3, 0.6) -> enclosing box centre (0.3, 0.4), size 0.4 x 0.4
        objs, probs = parse_yolo_text("2 0.1 0.2 0.5 0.2 0.3 0.6\n1 0.5 0.5 0.1 0.1\n", 3, polygons_to_boxes=True)
        self.assertEqual([o["cls_id"] for o in objs], [2, 1])
        np.testing.assert_allclose([objs[0][k] for k in ("xc", "yc", "w", "h")], [0.3, 0.4, 0.4, 0.4])
        self.assertEqual([o["polygon"] for o in objs], [True, False])
        self.assertEqual([c for c, _ in probs], ["polygon_to_box"])


class TestBoxValidation(unittest.TestCase):
    def test_flags(self):
        self.assertEqual(box_flags(0.5, 0.5, 0.1, 0.1, 640, 640), [])
        self.assertEqual(box_flags(0.5, 0.5, 0.0, 0.1, 640, 640), ["degenerate_box"])
        self.assertIn("box_exceeds_image", box_flags(0.98, 0.5, 0.1, 0.1, 640, 640))
        self.assertIn("center_outside_image", box_flags(1.2, 0.5, 0.1, 0.1, 640, 640))
        self.assertIn("tiny_box", box_flags(0.5, 0.5, 0.001, 0.1, 640, 640))

    def test_iou(self):
        a = np.array([[0.5, 0.5, 0.2, 0.2]])
        b = np.array([[0.5, 0.5, 0.2, 0.2], [0.6, 0.5, 0.2, 0.2], [0.9, 0.9, 0.1, 0.1]])
        np.testing.assert_allclose(iou_xywh(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)


class TestHashing(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        base = cv2_blur(rng.integers(0, 255, (120, 160)).astype(np.uint8))
        self.img = base

    def test_phash_stretch_invariant(self):
        import cv2
        h1 = phash_from_gray(self.img)
        h2 = phash_from_gray(cv2.resize(self.img, (512, 512)))   # Roboflow-style stretch
        self.assertLessEqual(bin(h1 ^ h2).count("1"), 4)

    def test_phash_distinguishes(self):
        rng = np.random.default_rng(1)
        other = cv2_blur(rng.integers(0, 255, (120, 160)).astype(np.uint8))
        self.assertGreater(bin(phash_from_gray(self.img) ^ phash_from_gray(other)).count("1"), 12)

    def test_hamming_pairs_and_unionfind(self):
        hs = hex_to_u64(pd.Series(["0000000000000000", "0000000000000003", "ffffffffffffffff"]))
        self.assertEqual(hamming_pairs(hs, 2), [(0, 1, 2)])
        uf = UnionFind(4)
        uf.union(0, 1)
        uf.union(2, 3)
        uf.union(1, 3)
        self.assertEqual(len({uf.find(i) for i in range(4)}), 1)


def cv2_blur(a):
    import cv2
    return cv2.GaussianBlur(a, (9, 9), 3)


class TestGrouping(unittest.TestCase):
    def test_name_rules(self):
        self.assertEqual(roboflow_source_stem("-138-_png_jpg.rf.24e64d1953391f5033297a6e04abffb9"), "-138-_png")
        self.assertEqual(roboflow_source_stem("green_007_jpg.rf.abc123"), "green_007")
        self.assertEqual(ceymo_group("100b"), "ceymo:100")
        self.assertEqual(fpv_video_id("20241217_084046.mp4_000002958 (Custom)"), "20241217_084046")
        self.assertEqual(sequence_key("ptl", "PTL/test/heon_IMG_0593.JPG"), ("ptl:heon", 593))
        self.assertEqual(sequence_key("walkscapes", "w/dataset/imgs/val/poland_3_2_000053.jpg"),
                         ("walkscapes:poland_3_2", 53))
        self.assertIsNone(sequence_key("tlony", "x/a-b-unsplash.jpg"))

    def test_find_duplicates_groups(self):
        s = pd.DataFrame({
            "uid": list("abcde"), "dataset": ["ptl"] * 5, "split_official": ["train", "test", "train", "train", "val"],
            "condition": "", "readable": True, "sha256": ["1", "2", "3", "4", "5"],
            "image_rel": ["P/x/IMG_0001.jpg", "P/x/IMG_0002.jpg", "P/x/IMG_0050.jpg", "P/x/IMG_0090.jpg",
                          "P/x/IMG_0091.jpg"],
            "phash": ["0000000000000000", "000000000000000f", "ffffffffffffffff", "00000000ffff0000",
                      "0000ffffffff0000"],
            "group_hint": ["", "", "", "", ""]})
        pairs, out = find_duplicates(s, group_thresh=6, report_thresh=6, seq_key=sequence_key, seq_dist=16)
        g = out.set_index("uid")["leak_group"]
        self.assertEqual(g["a"], g["b"])                  # pHash distance 4
        self.assertNotEqual(g["a"], g["c"])
        self.assertEqual(g["d"], g["e"])                  # adjacent frames, distance 16 -> sequence link
        self.assertIn("sequence", set(pairs["kind"]))


class TestSplits(unittest.TestCase):
    def test_split_groups_deterministic_and_whole(self):
        sizes = {f"g{i}": (i % 5) + 1 for i in range(200)}
        a = split_groups(sizes, {"train": .7, "val": .15, "test": .15}, seed=1)
        self.assertEqual(a, split_groups(sizes, {"train": .7, "val": .15, "test": .15}, seed=1))
        tot = sum(sizes.values())
        frac = sum(n for g, n in sizes.items() if a[g] == "train") / tot
        self.assertAlmostEqual(frac, 0.7, delta=0.03)

    def test_assign_preserves_official_test_and_blocks_leak(self):
        df = pd.DataFrame({"uid": list("abcdef"), "dataset": ["rf"] * 6,
                           "split_official": ["test", "train", "valid", "train", "train", "valid"],
                           "leak_group": ["g1", "g1", "g1", "g2", "g3", "g3"], "condition": ""})
        out = assign(df, {"rf": {"mode": "regroup_trainval", "val_frac": 0.5}}, seed=0).set_index("uid")
        self.assertEqual(out.loc["a", "split"], "test")
        self.assertEqual(out.loc["a", "status"], "included")
        self.assertEqual(set(out.loc[["b", "c"], "status"]), {"excluded_leak"})
        inc = out[out["status"] == "included"]
        self.assertTrue((inc.groupby("leak_group")["split"].nunique() == 1).all())

    def test_clean_eval(self):
        df = pd.DataFrame({"split_official": ["train", "test", "test"], "leak_group": ["g1", "g1", "g2"]})
        self.assertEqual(clean_eval_flag(df).tolist(), [False, False, True])


class TestOntology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.onto = load_ontology()

    def box(self, cls_name, xc=0.5, yc=0.5, w=0.1, h=0.1, line=1):
        return {"cls_name": cls_name, "xc": xc, "yc": yc, "w": w, "h": h, "line": line}

    def test_tlony_mapping(self):
        m = SignalMapper(self.onto, "tlony")
        boxes, why = m.map_image([self.box("pedred"), self.box("unknown", 0.2)])
        self.assertEqual(why, "")
        self.assertEqual([b["target"] for b in boxes], ["ped_stop", "veh_unknown"])
        self.assertEqual(boxes[0]["style"], "us_hand_figure")
        self.assertTrue(m.map_image([self.box("redyellow")])[1])     # excluded, not remapped

    def test_roboflow_housing_rule(self):
        m = SignalMapper(self.onto, "roboflow_pedlight")
        house = self.box("pedestrian Traffic Light", 0.5, 0.5, 0.4, 0.6)
        boxes, why = m.map_image([house, self.box("green", 0.5, 0.6, 0.1, 0.1)])
        self.assertEqual((why, [b["target"] for b in boxes]), ("", ["ped_go"]))
        boxes, why = m.map_image([house])                            # housing alone -> excluded
        self.assertTrue(why)
        boxes, why = m.map_image([house, self.box("green", 0.95, 0.95, 0.05, 0.05)])
        self.assertTrue(why)                                         # state box outside housing
        self.assertTrue(m.map_image([self.box("green_pedestrian_light")])[1])

    def test_every_source_class_is_mapped(self):
        import yaml
        reg = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "datasets" / "sources.yaml").read_text())
        for ds in ("tlony", "roboflow_pedlight"):
            m = SignalMapper(self.onto, ds)
            for c in reg["datasets"][ds]["class_names"]:
                m.decide(c)   # raises KeyError if a class is unmapped


class TestExport(unittest.TestCase):
    def test_yolo_line_clips(self):
        self.assertEqual(yolo_line(2, 0.98, 0.5, 0.1, 0.2), "2 0.965000 0.500000 0.070000 0.200000")

    def test_safe_name(self):
        n = safe_name("fpv", "FPV x/Real-world dataset/sunny/images/2024.mp4_0001 (Custom).JPG")
        self.assertEqual(n, "fpv__Real-world_dataset__sunny__images__2024.mp4_0001_Custom.jpg")

    def test_hardlink_does_not_modify_source(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "a.jpg"
            src.write_bytes(b"abc")
            dst = Path(d) / "sub" / "b.jpg"
            mode = link_or_copy(src, dst, "hardlink")
            self.assertIn(mode, ("hardlink", "copy"))
            self.assertEqual(dst.read_bytes(), b"abc")
            self.assertEqual(link_or_copy(src, dst, "hardlink"), "exists")
            self.assertEqual(src.read_bytes(), b"abc")


class TestMasks(unittest.TestCase):
    def test_binary_and_components(self):
        from data.preparation.prepare_crossing_context import component_boxes, mask_to_binary
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            m = np.zeros((100, 200), np.uint8)
            m[60:90, 20:80] = 10          # zebra
            m[0:5, :] = 255               # void
            m[60:90, 120:180] = 1         # sidewalk
            p = os.path.join(d, "m.png")
            Image.fromarray(m).save(p)
            b = mask_to_binary(p, "walkscapes")
            self.assertEqual(set(np.unique(b)), {0, 1, 255})
            self.assertEqual(int((b == 1).sum()), 30 * 60)
            boxes = component_boxes(b)
            self.assertEqual(len(boxes), 1)
            np.testing.assert_allclose(boxes[0], (0.25, 0.75, 0.3, 0.3), atol=1e-6)
            j = np.zeros((50, 50), np.uint8)
            j[10:20, 10:20] = 250        # JPEG-ish FPV mask
            pj = os.path.join(d, "f.png")
            Image.fromarray(j).save(pj)
            self.assertEqual(int(mask_to_binary(pj, "fpv").sum()), 100)


class TestModel3Sources(unittest.TestCase):
    def test_rdd2022_sequence_key(self):
        self.assertEqual(sequence_key("rdd2022", "RDD2022/data/images/train/shard_000/China_Drone_000001.jpg"),
                         ("rdd2022:China_Drone", 1))
        self.assertEqual(sequence_key("rdd2022", "x/United_States_000012.jpg"), ("rdd2022:United_States", 12))

    def test_hazards_3a_mapping_complete(self):
        import yaml
        from data.preparation.plan_hazards_3a import target_of
        reg = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "datasets" / "sources.yaml").read_text())
        h = load_ontology()["hazards_3a"]
        rules = target_of(h["sources"]["guidecane"], include_candidates=False)
        self.assertEqual(set(rules), set(reg["datasets"]["guidecane"]["class_names"]))
        # every kept target is one of the 12 approved classes; candidates never reach training
        self.assertEqual({t for t in rules.values() if t}, set(h["classes"].values()))
        rod = target_of(h["sources"]["rod"], include_candidates=False)
        self.assertFalse(set(rod.values()) & set(h["candidate_classes"]))

    def test_project_sidewalk_adapter(self):
        from data.adapters.parsers import parse_project_sidewalk
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "PS" / "Validated" / "SurfaceProblem"
            (root / "csv").mkdir(parents=True)
            (root / "crops").mkdir()
            for name in ("gsv-oradell-1-SurfaceProblem.png", "gsv-oradell-2-SurfaceProblem.png"):
                (root / "crops" / name).write_bytes(b"x")
            (root / "csv" / "train.csv").write_text(
                "filename,normalized_x,normalized_y,cracks,grass\n"
                "gsv-oradell-1-SurfaceProblem.png,0.5,0.75,1,0\n")
            reg = {"_root": Path(d).resolve(), "datasets": {"project_sidewalk": {
                "dir": "PS", "root": "Validated/SurfaceProblem", "splits": ["train"], "class_names": ["cracks", "grass"]}}}
            samples, objects, issues = parse_project_sidewalk(reg)
            self.assertEqual(len(samples), 1)
            self.assertEqual(json.loads(samples[0]["attrs"]), {"x": 0.5, "y": 0.75, "tags": ["cracks"]})
            self.assertEqual(samples[0]["condition"], "oradell")
            self.assertEqual([i["code"] for i in issues], ["orphan_image"])   # crop 2 is in no csv


if __name__ == "__main__":
    unittest.main()
