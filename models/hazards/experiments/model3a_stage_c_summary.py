#!/usr/bin/env python3
"""Stage C comparisons from corrected-evaluation output (`model3a_corrected_eval.py --runs ...`), read-only.

  python models/hazards/experiments/model3a_stage_c_summary.py --corrected <corrected.json> --out <dir>

**Pairs, at every epoch both runs have, for EMA and raw weights:**
- B2 - E7;
- B2 - A1 (`stage_c_a1`);
- A1 - M-on (`diag_a0_mosaic_on`, A0's mosaic-on control).

**Each row reports:**
- the cmAP difference;
- the mean difference over the 11 non-bollard classes ("beyond stone bollards");
- person, vehicle and pole retention;
- per-class AP50-95, precision and recall differences, with the two bollard components separate.
"""
import argparse, json
from pathlib import Path

PAIRS = (("B2 - E7", "stage_c_b2", "E7"), ("B2 - A1", "stage_c_b2", "stage_c_a1"), ("A1 - M-on", "stage_c_a1", "diag_a0_mosaic_on"))
KEEP = ("person", "vehicle", "pole")


def flat(x):
    """Per-class AP / P / R with bollard split into its thin and stone components."""
    per = {c: v for c, v in x["per_class"].items() if c != "bollard"}
    per.update(x["per_class"]["bollard"]["components"])
    return per


def diff(x, y):
    fx, fy = flat(x), flat(y)
    per = {c: {k: round(fx[c][k] - fy[c][k], 4) for k in ("AP50_95", "P", "R")} for c in fx}
    others = [c for c in x["per_class"] if c != "bollard"]
    return {"cmAP50_95": round(x["cmAP50_95"] - y["cmAP50_95"], 4),
            "original_mAP50_95": round(x["original_mAP50_95"] - y["original_mAP50_95"], 4),
            "non_bollard_mean_AP50_95": round(sum(x["per_class"][c]["AP50_95"] - y["per_class"][c]["AP50_95"] for c in others) / len(others), 4),
            "bollard_AP50_95": round(x["per_class"]["bollard"]["AP50_95"] - y["per_class"]["bollard"]["AP50_95"], 4),
            "per_class": per}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corrected", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = json.loads(a.corrected.read_text())
    def get(run, kind, ep):
        return res["E7"] if run == "E7" else res["runs"].get(run, {}).get(kind, {}).get(str(ep))
    out, lines = {}, ["| pair | weights | epoch | cmAP diff | original diff | non-bollard mean diff | bollard diff | person / vehicle / pole diff |",
                      "|---|---|---|---|---|---|---|---|"]
    for name, x, y in PAIRS:
        for kind in ("ema", "raw"):
            for ep in sorted(map(int, res["runs"].get(x, {}).get(kind, {}))):
                mx, my = get(x, kind, ep), get(y, kind, ep)
                if mx and my:
                    d = diff(mx, my)
                    out.setdefault(name, {}).setdefault(kind, {})[ep] = d
                    keep = " / ".join(f"{d['per_class'][c]['AP50_95']:+.3f}" for c in KEEP)
                    lines.append(f"| {name} | {kind} | {ep} | {d['cmAP50_95']:+.4f} | {d['original_mAP50_95']:+.4f} | "
                                 f"{d['non_bollard_mean_AP50_95']:+.4f} | {d['bollard_AP50_95']:+.3f} | {keep} |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "comparisons.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
