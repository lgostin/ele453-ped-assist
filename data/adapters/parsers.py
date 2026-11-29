"""Dataset adapters: enumerate samples and parse native annotations without decoding pixels.

Every adapter returns three lists of plain dicts:
  samples  one row per photograph (uid, dataset, split_official, image_rel, ann_rel, task, ...)
  objects  one row per bounding box (detection datasets only; normalized YOLO xc,yc,w,h)
  issues   annotation/file-structure problems found while parsing
Masks are paired here but analysed later by imagescan/validate.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

from ..common import IMAGE_EXTS, dataset_dir, list_images, rel_to_root


def _issue(dataset, code, detail, uid="", path="", severity="warning"):
    return {"dataset": dataset, "uid": uid, "path": path, "severity": severity,
            "code": code, "detail": detail}


# --------------------------------------------------------------------------- YOLO text
def parse_yolo_text(text: str, n_classes: int) -> tuple[list[dict], list[tuple[str, str]]]:
    """Parse a YOLO detection label file. Returns (objects, [(code, detail), ...]).

    Objects carry cls_id, xc, yc, w, h (normalized) and the 1-based line number.
    Lines that are polygons (odd token count > 5) or malformed are reported, not coerced.
    """
    objs, probs = [], []
    for ln, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        tok = line.split()
        try:
            vals = [float(t) for t in tok]
        except ValueError:
            probs.append(("malformed_line", f"line {ln}: non-numeric '{line[:60]}'"))
            continue
        if len(tok) != 5:
            kind = "polygon_line" if len(tok) > 5 and len(tok) % 2 == 1 else "malformed_line"
            probs.append((kind, f"line {ln}: {len(tok)} tokens"))
            continue
        c, xc, yc, w, h = vals
        if c != int(c) or not (0 <= int(c) < n_classes):
            probs.append(("bad_class_id", f"line {ln}: class {tok[0]}"))
            continue
        if any(math.isnan(v) or math.isinf(v) for v in vals):
            probs.append(("nan_coord", f"line {ln}"))
            continue
        objs.append({"cls_id": int(c), "xc": xc, "yc": yc, "w": w, "h": h, "line": ln})
    return objs, probs


def _yolo_samples(reg, key, cfg, split, img_dir: Path, lbl_dir: Path, group_fn=None,
                  split_of=None):
    names = cfg["class_names"]
    samples, objects, issues = [], [], []
    imgs = list_images(img_dir)
    img_stems = {p.stem: p for p in imgs}
    lbls = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else {}
    for stem in sorted(set(lbls) - set(img_stems)):
        issues.append(_issue(key, "orphan_label", "label file without image",
                             path=rel_to_root(lbls[stem], reg)))
    for p in imgs:
        rel = rel_to_root(p, reg)
        uid = f"{key}:{rel.split('/', 1)[1]}"
        lp = lbls.get(p.stem)
        s = {"uid": uid, "dataset": key, "split_official": split_of(p) if split_of else split,
             "image_rel": rel, "ann_rel": rel_to_root(lp, reg) if lp else "",
             "ann_format": "yolo_txt", "task": "object_detection",
             "group_hint": group_fn(p) if group_fn else "", "condition": "", "attrs": "{}"}
        if lp is None:
            issues.append(_issue(key, "missing_label", "image without label file (unknown, NOT background)",
                                 uid=uid, path=rel, severity="error"))
            s["label_status"] = "missing"
        else:
            objs, probs = parse_yolo_text(lp.read_text(encoding="utf-8", errors="replace"), len(names))
            for code, det in probs:
                issues.append(_issue(key, code, det, uid=uid, path=s["ann_rel"], severity="error"))
            s["label_status"] = "empty" if not objs and not probs else "ok"
            for i, o in enumerate(objs):
                o.update(uid=uid, idx=i, cls_name=names[o["cls_id"]], dataset=key)
                objects.append(o)
        samples.append(s)
    return samples, objects, issues


# --------------------------------------------------------------------------- CeyMo / Roboflow
_RF_RE = re.compile(r"^(.*)_(jpe?g|png|bmp|webp)\.rf\.[0-9a-f]+$", re.I)


def roboflow_source_stem(stem: str) -> str:
    """Roboflow appends `_<ext>.rf.<hash>` to the uploaded file name; strip it."""
    m = _RF_RE.match(stem)
    return m.group(1) if m else stem


def ceymo_group(stem: str) -> str:
    """CeyMo files are named 100.jpg, 100a.jpg, 100b.jpg ...: same numeric root = same clip."""
    m = re.match(r"^(\d+)", stem)
    return f"ceymo:{m.group(1)}" if m else ""


_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}-\d{2}_\d{2})_\d{2}-\d+$")


def rf_pedtl_group(stem: str) -> str:
    """imagelable-a contains video frames named <date>-<hh>_<mm>_<ss>-<id>: group by minute (same clip)."""
    src = roboflow_source_stem(stem)
    m = _TS_RE.match(src)
    return f"rfpedtl:{m.group(1)}" if m else f"rf:{src}"


def parse_yolo_dataset(reg, key):
    cfg = reg["datasets"][key]
    root = dataset_dir(reg, key)
    out = ([], [], [])
    for split in cfg["splits"]:
        if key in ("roboflow_pedlight", "uci_pedsignals", "rf_combined"):
            gfn = lambda p: f"rf:{roboflow_source_stem(p.stem)}"  # noqa: E731
        elif key == "rf_pedtl":
            gfn = lambda p: rf_pedtl_group(p.stem)  # noqa: E731
        elif key == "ceymo":
            gfn = lambda p: ceymo_group(p.stem)  # noqa: E731
        else:
            gfn = None
        res = _yolo_samples(reg, key, cfg, split, root / cfg["images"].format(split=split),
                            root / cfg["labels"].format(split=split), group_fn=gfn)
        for acc, part in zip(out, res):
            acc.extend(part)
    if key == "ceymo":
        out[2].extend(_check_ceymo_jsonl(reg, root, cfg, out[0], out[1]))
    return out


def _check_ceymo_jsonl(reg, root, cfg, samples, objects):
    """Cross-check YOLO txt against the redistributor's metadata.jsonl (COCO xywh pixels)."""
    issues = []
    by_uid = {}
    for o in objects:
        by_uid.setdefault(o["uid"], []).append(o["cls_id"])
    for split in cfg["splits"]:
        f = root / "data" / "images" / split / "metadata.jsonl"
        if not f.exists():
            issues.append(_issue("ceymo", "missing_metadata_jsonl", str(f)))
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            uid = f"ceymo:data/images/{split}/{r['file_name']}"
            yolo = sorted(by_uid.get(uid, []))
            meta = sorted(r["objects"]["categories"])
            if yolo != meta:
                issues.append(_issue("ceymo", "jsonl_yolo_mismatch",
                                     f"yolo={yolo} jsonl={meta}", uid=uid, severity="error"))
    return issues


# --------------------------------------------------------------------------- TLoNY
def _unsplash_photographer(stem: str) -> str:
    m = re.match(r"^(.*)-.{11}-unsplash$", stem)
    return m.group(1) if m else stem


def parse_tlony(reg, key="tlony"):
    cfg = reg["datasets"][key]
    root = dataset_dir(reg, key) / "tlony"
    lists = {}
    issues = []
    for split, fname in (("train", "train.txt"), ("val", "val.txt")):
        for line in (root / fname).read_text(encoding="utf-8").splitlines():
            if line.strip():
                name = Path(line.strip()).name
                if name in lists:
                    issues.append(_issue(key, "image_in_multiple_lists", f"{name}: {lists[name]} & {split}",
                                         severity="error"))
                lists[name] = split
                if not (root / line.strip()).exists():
                    issues.append(_issue(key, "list_entry_missing_file", line.strip(), severity="error"))
    samples, objects, iss = _yolo_samples(
        reg, key, cfg, "unassigned", root / "data/images/train", root / "data/labels/train",
        split_of=lambda p: lists.get(p.name, "unassigned"))
    for s in samples:
        # photographer is an attribute, not a leakage group: same author != related frames
        s["attrs"] = json.dumps({"photographer": _unsplash_photographer(Path(s["image_rel"]).stem)})
        if s["split_official"] == "unassigned":
            iss.append(_issue(key, "image_not_in_split_list", "", uid=s["uid"], path=s["image_rel"]))
    return samples, objects, issues + iss


# --------------------------------------------------------------------------- PTL
PTL_SIGNALS = {0: "red", 1: "green", 2: "countdown_green", 3: "countdown_blank", 4: "none"}
PTL_ORIG_W, PTL_ORIG_H = 4032, 3024


def parse_ptl(reg, key="ptl"):
    cfg = reg["datasets"][key]
    root = dataset_dir(reg, key)
    samples, issues = [], []
    for split in cfg["splits"]:
        d = root / split
        files = {p.name: p for p in list_images(d)}
        seen = set()
        with open(d / "metadata.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            name = r["file_name"]
            uid = f"{key}:{split}/{name}"
            if name in seen:
                issues.append(_issue(key, "duplicate_metadata_row", name, uid=uid, severity="error"))
            seen.add(name)
            p = files.get(name)
            if p is None:
                issues.append(_issue(key, "metadata_row_missing_image", name, uid=uid, severity="error"))
                continue
            sid = int(r["signal_id"])
            if PTL_SIGNALS.get(sid) != r["signal"]:
                issues.append(_issue(key, "signal_id_name_mismatch", f"{sid} vs {r['signal']}", uid=uid,
                                     severity="error"))
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            for k, v, lim in (("x1", x1, PTL_ORIG_W), ("x2", x2, PTL_ORIG_W),
                              ("y1", y1, PTL_ORIG_H), ("y2", y2, PTL_ORIG_H)):
                if not (0 <= v <= lim):
                    issues.append(_issue(key, "endpoint_out_of_bounds", f"{k}={v}", uid=uid, severity="error"))
            if (x1, y1) == (x2, y2):
                issues.append(_issue(key, "degenerate_centerline", "endpoints identical", uid=uid,
                                     severity="error"))
            if y2 < y1:
                issues.append(_issue(key, "near_endpoint_above_far", f"y1={y1} y2={y2}", uid=uid,
                                     severity="info"))
            hd = math.degrees(math.atan2(x1 - x2, y2 - y1))
            if abs(hd - float(r["heading_deg"])) > 0.1:
                issues.append(_issue(key, "heading_recompute_mismatch", f"{hd:.2f} vs {r['heading_deg']}",
                                     uid=uid))
            m = re.match(r"^([a-z]+)_", name)
            attrs = {"signal_id": sid, "signal": r["signal"], "go_derived": r["go"] == "True",
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                     "x1n": x1 / PTL_ORIG_W, "y1n": y1 / PTL_ORIG_H,
                     "x2n": x2 / PTL_ORIG_W, "y2n": y2 / PTL_ORIG_H,
                     "heading_deg": float(r["heading_deg"]), "blocked": r["blocked"] == "True",
                     "photographer": m.group(1) if m else "unprefixed"}
            samples.append({"uid": uid, "dataset": key, "split_official": split,
                            "image_rel": rel_to_root(p, reg), "ann_rel": rel_to_root(d / "metadata.csv", reg),
                            "ann_format": "ptl_csv", "task": "image_classification+coordinate_regression",
                            "group_hint": "", "condition": "", "attrs": json.dumps(attrs),
                            "label_status": "ok"})
        for name in sorted(set(files) - seen):
            issues.append(_issue(key, "image_without_metadata_row", name, path=rel_to_root(files[name], reg),
                                 severity="error"))
    return samples, [], issues


# --------------------------------------------------------------------------- segmentation
def _pair_masks(reg, key, img_dir: Path, mask_dir: Path, mask_suffix: str, split: str, condition: str,
                group_fn=None):
    samples, issues = [], []
    imgs = list_images(img_dir)
    masks = {p.stem: p for p in list_images(mask_dir)}
    used = set()
    for p in imgs:
        rel = rel_to_root(p, reg)
        uid = f"{key}:{rel.split('/', 1)[1]}"
        mp = masks.get(p.stem + mask_suffix)
        if mp is not None:
            used.add(mp.stem)
        else:
            issues.append(_issue(key, "missing_mask", "image without mask (unknown, NOT background)",
                                 uid=uid, path=rel, severity="error"))
        samples.append({"uid": uid, "dataset": key, "split_official": split, "image_rel": rel,
                        "ann_rel": rel_to_root(mp, reg) if mp else "", "ann_format": "mask",
                        "task": "semantic_segmentation", "group_hint": group_fn(p) if group_fn else "",
                        "condition": condition, "attrs": "{}",
                        "label_status": "ok" if mp else "missing"})
    for stem in sorted(set(masks) - used):
        issues.append(_issue(key, "orphan_mask", "mask without image", path=rel_to_root(masks[stem], reg),
                             severity="error"))
    return samples, issues


def parse_walkscapes(reg, key="walkscapes"):
    cfg = reg["datasets"][key]
    root = dataset_dir(reg, key) / "dataset"
    samples, issues = [], []
    for split in cfg["splits"]:
        s, i = _pair_masks(reg, key, root / "imgs" / split, root / "masks" / split, "_mask", split, "")
        for row in s:
            m = re.match(r"^(poland(?:_\d+)*)_\d+$", Path(row["image_rel"]).stem)
            row["attrs"] = json.dumps({"series": m.group(1) if m else ""})
        samples += s
        issues += i
    return samples, [], issues


def fpv_video_id(stem: str) -> str:
    m = re.match(r"^(\d{8}_\d{6})\.mp4_", stem)
    return m.group(1) if m else ""


def parse_fpv(reg, key="fpv"):
    root = dataset_dir(reg, key)
    samples, issues = [], []
    for domain, sub in (("real", "Real-world dataset"), ("synthetic", "Synthetic dataset")):
        for wdir in sorted(p for p in (root / sub).iterdir() if p.is_dir()):
            gfn = (lambda p: f"fpv:video:{fpv_video_id(p.stem)}") if domain == "real" else None
            s, i = _pair_masks(reg, key, wdir / "images", wdir / "masks", "_mask", "unsplit",
                               f"{domain}/{wdir.name}", group_fn=gfn)
            samples += s
            issues += i
    seed = root / "Fine-tuning seed images"
    for p in list_images(seed):
        rel = rel_to_root(p, reg)
        samples.append({"uid": f"{key}:{rel.split('/', 1)[1]}", "dataset": key, "split_official": "unsplit",
                        "image_rel": rel, "ann_rel": "", "ann_format": "none", "task": "unlabeled",
                        "group_hint": "", "condition": "seed/unlabeled", "attrs": "{}",
                        "label_status": "unlabeled"})
    stray = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() not in IMAGE_EXTS]
    for p in stray:
        issues.append(_issue(key, "non_image_file", "", path=rel_to_root(p, reg), severity="info"))
    return samples, [], issues


_SEQ_PATTERNS = {
    "ptl": re.compile(r"^(?:([a-z]+)_)?IMG_(\d+)$"),
    "walkscapes": re.compile(r"^(poland(?:_\d+)*)_(\d+)$"),
    "ceymo": re.compile(r"^()(\d+)[a-z]?$"),
    "fpv": re.compile(r"^(img_[a-z]+)_(\d+)$"),
}


def sequence_key(dataset: str, image_rel: str):
    """(series, frame_number) for datasets whose file names encode capture order, else None."""
    pat = _SEQ_PATTERNS.get(dataset)
    if pat is None:
        return None
    m = pat.match(Path(image_rel).stem)
    if not m:
        return None
    return f"{dataset}:{m.group(1) or ''}", int(m.group(2))


ADAPTERS = {
    "yolo_det": parse_yolo_dataset,
    "tlony_det": parse_tlony,
    "ptl_cls": parse_ptl,
    "walkscapes_seg": parse_walkscapes,
    "fpv_seg": parse_fpv,
}


def parse_dataset(reg, key):
    adapter = reg["datasets"][key]["adapter"]
    return ADAPTERS[adapter](reg, key)
