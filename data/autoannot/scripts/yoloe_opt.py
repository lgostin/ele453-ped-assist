"""Bounded YOLOE variants (2026-12-02 authorisation): precision, batching and input resolution. Reference is
teachers.py: fp32, batch 1, imgsz 1280, full frame.

  python -I scripts/yoloe_opt.py --images proxy/3a.txt --out runs/yoloe_opt/<name>/preds.jsonl \
      [--teacher yoloe-26x] [--imgsz 1280] [--half] [--batch 1] [--tiles 0]

--half    FP16 weights and activations (ultralytics half=True). BF16 is not offered by ultralytics' predictor.
--batch   images per predict() call. Ultralytics letterboxes a batch to one shared shape, so mixed aspect ratios can
          get different padding than at batch 1: outputs are compared, not assumed equal.
--imgsz   letterbox long side. Above an image's native size this upsamples (more pixels per small object, no new detail).
--tiles   full frame + N x N overlapping tiles (teachers.tiled), batch 1 only.
Output format equals teachers.py (preds.jsonl + summary.json), so evaluate.py and agreement.py work unchanged.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_budget  # noqa: E402
import teachers as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teacher", default="yoloe-26x", choices=list(T.YOLOE_W))
    ap.add_argument("--vocab", nargs="+", default=["hazards_3a"])
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tiles", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.05)
    a = ap.parse_args()
    assert not (a.tiles and a.batch > 1), "tiles run at batch 1"
    budget_mb = gpu_budget.apply()
    from ultralytics import YOLOE
    w = T.ROOT / "weights" / T.YOLOE_W[a.teacher]
    m = YOLOE(str(w))
    vocab = T.load_vocab(a.vocab)
    cls_of = dict(vocab)
    prompts = [p for p, _ in vocab]
    m.set_classes(prompts, m.get_text_pe(prompts))
    kw = dict(device=0, conf=a.conf, imgsz=a.imgsz, iou=0.6, max_det=300, verbose=False, retina_masks=False, half=a.half)
    m.predict(Image.new("RGB", (64, 64)), **kw)
    shapes = set()
    m.predictor.model.model.register_forward_pre_hook(lambda mod, x: shapes.add(tuple(x[0].shape)))
    version = (f"{w.name} sha256:{hashlib.sha256(w.read_bytes()).hexdigest()[:16]} imgsz={a.imgsz} "
               f"{'fp16' if a.half else 'fp32'} batch={a.batch}" + (f" tiles={a.tiles}x{a.tiles}+full" if a.tiles else ""))
    stages = {"pre": 0.0, "forward": 0.0, "post": 0.0}

    def predict(imgs, timed):
        rs = m.predict(imgs, **kw)
        if timed:
            for r in rs:
                for k, v in (("pre", "preprocess"), ("forward", "inference"), ("post", "postprocess")):
                    stages[k] += r.speed[v] / 1000          # ultralytics reports per-image ms inside a batch
        return [[(prompts[int(c)], float(s), [float(v) for v in b]) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
                for r in rs]

    run1 = (lambda img: predict([img], True)[0])
    run_t = T.tiled(run1, a.tiles) if a.tiles else None
    images = [l.strip() for l in a.images.read_text(encoding="utf-8").splitlines() if l.strip()]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    first = ImageOps.exif_transpose(Image.open(images[0])).convert("RGB")
    predict([first] * a.batch, False)                        # warm-up at the batch shape, untimed
    shapes.clear()
    t_all, t_read, n = 0.0, 0.0, 0
    with open(a.out, "w", encoding="utf-8") as f:
        for i in range(0, len(images), a.batch):
            paths = images[i:i + a.batch]
            t0 = time.time()
            imgs = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in paths]
            t_read += time.time() - t0
            torch.cuda.synchronize(); t = time.time()
            preds = [run_t(im) for im in imgs] if run_t else predict(imgs, True)
            torch.cuda.synchronize(); dt = time.time() - t; t_all += dt; n += len(paths)
            for p, im, pr in zip(paths, imgs, preds):
                f.write(json.dumps({"image": p, "teacher": a.teacher, "teacher_version": version, "width": im.width, "height": im.height,
                                    "ms": round(1000 * dt / len(paths), 1),
                                    "boxes": [{"cls": cls_of[q], "prompt": q, "score": s, "xyxy": [round(v, 1) for v in b]} for q, s, b in pr]}) + "\n")
    s = {"teacher": a.teacher, "teacher_version": version, "images": n, "imgsz": a.imgsz, "precision": "fp16" if a.half else "fp32",
         "batch": a.batch, "tiles": a.tiles, "mean_ms": round(1000 * t_all / n, 1), "images_per_s": round(n / t_all, 2),
         "stage_ms_per_image": {"jpeg_decode": round(1000 * t_read / n, 1), **{k: round(1000 * v / n, 1) for k, v in stages.items()}},
         "model_input_shapes": sorted(shapes)[:6], "vram_budget_mb": budget_mb, **gpu_budget.peaks(),
         "placement": T.placement(m.predictor.model.model)}
    a.out.with_name("summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "placement"}))


if __name__ == "__main__":
    main()
