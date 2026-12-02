"""Multiplicity check for pre-registered family #10 (physics losses and HAND post-masks on the transfer).

Exploratory check. #10 asked whether any of four losses or four SAR-only post-masks
improves the SAR-only U-Net in flood or all-water event-mean IoU: 16 comparisons. For each, the per-event gain
(seeds averaged, paired by seed) is tested with a two-sided Wilcoxon signed-rank test over events, and the 16
p-values are Holm-adjusted.

    python scripts/holm_family10.py --runs $S/runs/all --out $S/reports/holm_family10.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from hand_gate import load  # noqa: E402

LOSSES = ("sar_mono", "sar_ceil", "sar_mono3_w1", "sar_mono3_w10")
MASKS = (5, 10, 15, 20)


def event_iou(d: pd.DataFrame) -> pd.DataFrame:
    """Event IoU per (seed, event) for one variant; events with labelled water."""
    ev = d.groupby(["seed", "event"])[["tp", "fp", "fn"]].sum()
    return (ev.tp / (ev.tp + ev.fp + ev.fn)).where((ev.tp + ev.fn) > 0).dropna()


def gain(x: pd.Series, y: pd.Series) -> pd.Series:
    seeds = sorted(set(x.index.get_level_values("seed")) & set(y.index.get_level_values("seed")))
    dx = x[x.index.get_level_values("seed").isin(seeds)]
    return (dx - y).dropna().groupby("event").mean()


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values().index
    m, run, out = len(p), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return pd.Series(out)[p.index]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True, help="runs/all")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for name, label in (("geoid_test_flood", "flooded only"), ("geoid_test", "all water")):
        base = load(args.runs, name)
        only = event_iou(base[base.variant == "sar_only"])
        for v in LOSSES:
            g = gain(event_iou(base[base.variant == v]), only)
            rows.append({"test": label, "comparison": f"{v} - sar_only", "events": len(g), "gain": g.mean(),
                         "improved": int((g > 0).sum()), "p": wilcoxon(g).pvalue})
        for t in MASKS:
            m = load(args.runs, f"{name}_mask{t}")
            g = gain(event_iou(m[m.variant == "sar_only"]), only)
            rows.append({"test": label, "comparison": f"sar_only + mask {t} m - sar_only", "events": len(g),
                         "gain": g.mean(), "improved": int((g > 0).sum()), "p": wilcoxon(g).pvalue})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
