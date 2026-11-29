"""Annotated thumbnails, contact sheets, crop sheets and duplicate-pair sheets."""
from __future__ import annotations

import colorsys
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

Image.MAX_IMAGE_PIXELS = None


def font(size: int = 14):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def class_color(i: int) -> tuple[int, int, int]:
    h = (i * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


WALKSCAPES_COLORS = {0: (128, 64, 128), 1: (244, 35, 232), 2: (102, 102, 156), 3: (190, 153, 153),
                     4: (152, 251, 152), 5: (70, 130, 180), 6: (220, 20, 60), 7: (0, 0, 142),
                     8: (107, 142, 35), 9: (0, 200, 255), 10: (255, 255, 0), 11: (255, 120, 0),
                     12: (0, 80, 100), 13: (0, 0, 255), 255: (0, 0, 0)}


def load_oriented(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        im.draft("RGB", (1600, 1600))  # fast JPEG downscale on decode; coords stay normalized
        return ImageOps.exif_transpose(im).convert("RGB")


def _fit(im: Image.Image, max_side: int) -> Image.Image:
    s = max_side / max(im.size)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR) if s < 1 else im


def draw_boxes(im: Image.Image, boxes: list[dict], width: int = 3, label: bool = True) -> Image.Image:
    """boxes: dicts with xc, yc, w, h (normalized), cls_id, text."""
    im = im.copy()
    d = ImageDraw.Draw(im)
    f = font(max(11, im.width // 45))
    for b in boxes:
        x1, y1 = (b["xc"] - b["w"] / 2) * im.width, (b["yc"] - b["h"] / 2) * im.height
        x2, y2 = (b["xc"] + b["w"] / 2) * im.width, (b["yc"] + b["h"] / 2) * im.height
        c = class_color(b["cls_id"])
        d.rectangle([x1, y1, x2, y2], outline=c, width=width)
        if label:
            t = b.get("text", str(b["cls_id"]))
            tb = d.textbbox((x1, y1), t, font=f)
            ty = y1 - (tb[3] - tb[1]) - 2 if y1 > (tb[3] - tb[1]) + 2 else y2 + 1
            d.rectangle([x1, ty, x1 + tb[2] - tb[0] + 4, ty + tb[3] - tb[1] + 3], fill=c)
            d.text((x1 + 2, ty), t, fill=(0, 0, 0), font=f)
    return im


def overlay_mask(im: Image.Image, mask_path: str, kind: str, alpha: float = 0.45) -> Image.Image:
    with Image.open(mask_path) as m:
        m = m.convert("L").resize(im.size, Image.NEAREST)
    arr = np.asarray(m)
    base = np.asarray(im).astype(np.float32)
    col = np.zeros_like(base)
    if kind == "walkscapes":
        for v, c in WALKSCAPES_COLORS.items():
            col[arr == v] = c
        a = np.full(arr.shape, alpha, np.float32)
        # emphasise zebra (crosswalk) so it is visible in contact sheets
        a[arr == 10] = 0.7
    else:
        fg = arr >= 128
        col[fg] = (255, 255, 0)
        a = np.where(fg, alpha + 0.1, 0.0).astype(np.float32)
    out = base * (1 - a[..., None]) + col * a[..., None]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def draw_centerline(im: Image.Image, x1n, y1n, x2n, y2n) -> Image.Image:
    im = im.copy()
    d = ImageDraw.Draw(im)
    p1 = (x1n * im.width, y1n * im.height)
    p2 = (x2n * im.width, y2n * im.height)
    w = max(3, im.width // 150)
    d.line([p2, p1], fill=(0, 255, 255), width=w)
    r = w * 2
    d.ellipse([p2[0] - r, p2[1] - r, p2[0] + r, p2[1] + r], fill=(0, 255, 0))      # near end
    d.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill=(255, 0, 255))    # far end
    return im


def caption(im: Image.Image, lines: list[str], size: int = 13) -> Image.Image:
    f = font(size)
    lh = size + 4
    out = Image.new("RGB", (im.width, im.height + lh * len(lines) + 4), (20, 20, 20))
    out.paste(im, (0, 0))
    d = ImageDraw.Draw(out)
    for i, t in enumerate(lines):
        d.text((4, im.height + 2 + i * lh), t, fill=(235, 235, 235), font=f)
    return out


def grid(tiles: list[Image.Image], cols: int, title: str = "", pad: int = 6,
         bg=(40, 40, 40)) -> Image.Image:
    if not tiles:
        tiles = [Image.new("RGB", (200, 50), bg)]
    cw = max(t.width for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    rh = [max(t.height for t in tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
    th = 34 if title else 0
    W = cols * cw + (cols + 1) * pad
    H = sum(rh) + (rows + 1) * pad + th
    out = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(out)
    if title:
        d.text((pad, 6), title, fill=(255, 255, 255), font=font(20))
    y = th + pad
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if i >= len(tiles):
                break
            t = tiles[i]
            out.paste(t, (pad + c * (cw + pad) + (cw - t.width) // 2, y))
        y += rh[r] + pad
    return out


def render_sample(row: dict, objs: list[dict], abs_image: str, abs_mask: str | None,
                  max_side: int = 420, extra_lines: list[str] | None = None) -> Image.Image:
    im = load_oriented(abs_image)
    if abs_mask:
        im = overlay_mask(im, abs_mask, "walkscapes" if row["dataset"] == "walkscapes" else "binary")
    a = json.loads(row.get("attrs") or "{}")
    if row["dataset"] == "ptl" and "x1n" in a:
        im = draw_centerline(im, a["x1n"], a["y1n"], a["x2n"], a["y2n"])
    im = _fit(im, max_side)
    if objs:
        im = draw_boxes(im, objs, width=2)
    lines = [f"{row['dataset']}/{row['split_official']}  {Path(row['image_rel']).name[:42]}"]
    lines += extra_lines or []
    return caption(im, lines)


def crop_box(abs_image: str, o: dict, ctx: float = 0.6, size: int = 96, cache: dict | None = None) -> Image.Image:
    """Crop a box with context margin from the full-resolution image (tiny boxes need it)."""
    if cache is not None and abs_image in cache:
        im = cache[abs_image]
    else:
        with Image.open(abs_image) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
        if cache is not None:
            cache.clear()
            cache[abs_image] = im
    W, H = im.size
    bw, bh = o["w"] * W, o["h"] * H
    side = max(bw, bh) * (1 + ctx) + 4
    cx, cy = o["xc"] * W, o["yc"] * H
    box = [int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)]
    c = im.crop(box).resize((size, size), Image.LANCZOS)
    d = ImageDraw.Draw(c)
    s = size / side
    d.rectangle([(cx - bw / 2 - box[0]) * s, (cy - bh / 2 - box[1]) * s,
                 (cx + bw / 2 - box[0]) * s, (cy + bh / 2 - box[1]) * s], outline=(255, 0, 255), width=1)
    return c
