"""Load configs/datasets/ontology.yaml and apply source -> target class mappings."""
from __future__ import annotations

from dataclasses import dataclass

from ..common import CONFIG_DIR, load_yaml


def load_ontology() -> dict:
    return load_yaml(CONFIG_DIR / "ontology.yaml")


@dataclass
class BoxDecision:
    action: str            # keep | drop_box | exclude_image
    target: str | None
    target_id: int | None
    style: str | None
    require_contained_state: bool = False


def _contains(outer: dict, inner: dict) -> bool:
    """Center of `inner` lies inside `outer` (normalized xc, yc, w, h)."""
    return (abs(inner["xc"] - outer["xc"]) <= outer["w"] / 2 and
            abs(inner["yc"] - outer["yc"]) <= outer["h"] / 2)


class SignalMapper:
    """Maps detection boxes of one source dataset into the traffic_signals ontology."""

    def __init__(self, onto: dict, dataset: str):
        ts = onto["traffic_signals"]
        self.class_ids = {v: int(k) for k, v in ts["classes"].items()}
        self.rules = ts["sources"][dataset]
        self.dataset = dataset

    def decide(self, cls_name: str) -> BoxDecision:
        r = self.rules.get(cls_name)
        if r is None:
            raise KeyError(f"{self.dataset}: class '{cls_name}' has no mapping in ontology.yaml")
        tgt = r.get("target")
        return BoxDecision(r["action"], tgt, self.class_ids.get(tgt) if tgt else None, r.get("style"),
                           bool(r.get("require_contained_state", False)))

    def map_image(self, objs: list[dict]) -> tuple[list[dict], str]:
        """Return (target_boxes, exclusion_reason). exclusion_reason == '' means usable.

        Rules (in order):
          * any box whose class action is exclude_image  -> image excluded
          * drop_box boxes are removed; if require_contained_state, each must contain the centre of
            at least one kept box, else the image is excluded (its signal would be unlabeled)
        """
        kept, dropped = [], []
        for o in objs:
            d = self.decide(o["cls_name"])
            if d.action == "exclude_image":
                return [], f"contains '{o['cls_name']}' (exclude_image)"
            if d.action == "drop_box":
                dropped.append((o, d))
                continue
            kept.append({"src_cls": o["cls_name"], "src_line": int(o["line"]), "target": d.target,
                         "target_id": d.target_id, "style": d.style,
                         "xc": o["xc"], "yc": o["yc"], "w": o["w"], "h": o["h"]})
        for o, d in dropped:
            if d.require_contained_state and not any(_contains(o, k) for k in kept):
                return [], f"'{o['cls_name']}' box without a contained state box"
        return kept, ""


def presence_rules(onto: dict) -> dict:
    return onto["crossing_context"]["presence"]
