"""Small IoU tracker (SORT without the Kalman filter).

Each frame, detections are greedily matched to existing tracks of the same
class by IoU. A track is "confirmed" only after `min_hits` matches, which
suppresses one-frame false positives before they ever reach the speaker.
"""
from __future__ import annotations

from typing import Dict, List

from ..contracts.types import Detection, Track


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


class IoUTracker:
    def __init__(self, iou_thresh: float = 0.3, max_misses: int = 8,
                 min_hits: int = 3, conf_window: int = 10):
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.conf_window = conf_window
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, dets: List[Detection], t: float) -> List[Track]:
        unmatched = set(range(len(dets)))
        # candidate pairs sorted by IoU, best first
        pairs = []
        for tid, tr in self.tracks.items():
            for j, d in enumerate(dets):
                if d.cls == tr.cls:
                    v = iou(tr.det.xyxy, d.xyxy)
                    if v >= self.iou_thresh:
                        pairs.append((v, tid, j))
        pairs.sort(reverse=True)
        used_tracks = set()
        for _, tid, j in pairs:
            if tid in used_tracks or j not in unmatched:
                continue
            tr = self.tracks[tid]
            tr.det = dets[j]
            tr.hits += 1
            tr.misses = 0
            tr.last_t = t
            tr.conf_hist = (tr.conf_hist + [dets[j].conf])[-self.conf_window:]
            used_tracks.add(tid)
            unmatched.discard(j)

        for tid, tr in list(self.tracks.items()):
            if tid not in used_tracks:
                tr.misses += 1
                if tr.misses > self.max_misses:
                    del self.tracks[tid]

        for j in unmatched:
            d = dets[j]
            self.tracks[self._next_id] = Track(self._next_id, d.cls, d, first_t=t,
                                               last_t=t, conf_hist=[d.conf])
            self._next_id += 1
        return self.confirmed()

    def confirmed(self) -> List[Track]:
        """Tracks seen enough times and matched in the current frame."""
        return [tr for tr in self.tracks.values()
                if tr.hits >= self.min_hits and tr.misses == 0]

    def recently_lost(self) -> List[Track]:
        """Confirmed tracks that were missed this frame (may come back)."""
        return [tr for tr in self.tracks.values()
                if tr.hits >= self.min_hits and tr.misses > 0]
