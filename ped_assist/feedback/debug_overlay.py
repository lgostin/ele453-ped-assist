"""Debug overlay: boxes, track IDs, corridor, last spoken message."""
from __future__ import annotations

import cv2

COLORS = {"hazard": (0, 140, 255), "infra": (255, 160, 0)}


def draw(img, tracks, spoken_msg: str, cfg, fps: float = 0.0):
    H, W = img.shape[:2]
    out = img.copy()
    x1, x2 = int(cfg.left_edge * W), int(cfg.right_edge * W)
    y = int(cfg.corridor_min_bottom * H)
    cv2.rectangle(out, (x1, y), (x2, H - 1), (80, 200, 80), 1)
    for tr in tracks:
        b = [int(v) for v in tr.det.xyxy]
        col = COLORS.get(tr.det.model, (200, 200, 200))
        cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), col, 2)
        cv2.putText(out, f"{tr.cls}#{tr.id} {tr.mean_conf:.2f}", (b[0], max(b[1] - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    if spoken_msg:
        cv2.rectangle(out, (0, 0), (W, 28), (0, 0, 0), -1)
        cv2.putText(out, spoken_msg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if fps:
        cv2.putText(out, f"{fps:.1f} FPS", (W - 110, H - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out
