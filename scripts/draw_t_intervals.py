"""Sensitivity of the learning-curve CIs to the bootstrap: t-intervals over training draws.

Exploratory check. With 5 draws the two-way bootstrap (draws x events) can understate
draw-to-draw variance. Here each draw's HAND gain (event-mean flood IoU on the unseen activations) is one
observation and the interval is mean +/- t(0.975, R-1) * sd / sqrt(R), which ignores event variance and so is
conservative in the other direction.

    python scripts/draw_t_intervals.py --runs $S/runs --train-list $S/data/geoid_trainval/splits/train.txt \
        --out $S/reports/draw_t_intervals.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).parent))
from hand_gate import load  # noqa: E402
from learning_curve_report import unseen_only  # noqa: E402


def per_draw_gain(d: pd.DataFrame) -> pd.Series:
    ev = d.groupby(["variant", "seed", "event"])[["tp", "fp", "fn"]].sum()
    pos = (ev.tp + ev.fn).groupby("event").max() > 0
    ev = ev[ev.index.get_level_values("event").isin(pos[pos].index)]
    iou = ev.tp / (ev.tp + ev.fp + ev.fn)
    return (iou.loc["sar_hand"] - iou.loc["sar_only"]).dropna().groupby("seed").mean()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--train-list", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for n in (10, 20, 40, 80):
        d = unseen_only(load(args.runs / "geoid_lc" / f"e{n}", "geoid_test_flood"), args.train_list)
        g = per_draw_gain(d[d.variant.isin(["sar_hand", "sar_only"])])
        r = len(g)
        half = student_t.ppf(0.975, r - 1) * g.std(ddof=1) / np.sqrt(r)
        rows.append({"events": n, "draws": r, "mean": g.mean(), "t_lo": g.mean() - half, "t_hi": g.mean() + half,
                     "min_draw": g.min(), "max_draw": g.max()})
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
