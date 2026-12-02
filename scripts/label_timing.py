"""Does the HAND gain depend on how far the CEMS delineation is from the Sentinel-1 scene the model sees?

Exploratory check. GEOID-Flood's tile catalog gives the time of the imagery each
CEMS delineation was drawn from (`delineation_time_post`); the post-event Sentinel-1 file name gives the
scene's acquisition time. A gap under an hour means the label was drawn from that acquisition (almost
certainly the same Sentinel-1 scene); larger gaps mean other imagery, hours or days apart. If HAND mainly
helped by predicting water the radar could not see, its gain would vanish where the gap is zero.

    python scripts/label_timing.py --catalog $S/geoid_hf/geoid-flood/tile_catalog.parquet \
        --s1 $S/geoid_data/geoid-flood --runs $S/runs/all --out $S/reports/label_timing.csv

Per activation: median absolute gap over its test tiles. Groups: < 1 h, 1-24 h, >= 24 h. For each group and
label mode, SAR + HAND minus SAR only (all seeds) with the paper's two-way bootstrap (hand_gate.compare), and
Spearman's rho between the gap and the per-event gain.
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from hand_gate import compare, load  # noqa: E402

GROUPS = (("< 1 h", 0.0, 1.0), ("1-24 h", 1.0, 24.0), (">= 24 h", 24.0, np.inf))
TESTS = (("geoid_test_flood", "flooded only"), ("geoid_test", "all water"))


def event_gaps(catalog: Path, s1: Path) -> pd.Series:
    t = pd.read_parquet(catalog)
    t = t[t.split == "test"]

    def s1_time(r) -> pd.Timestamp:
        f = glob.glob(str(s1 / f"{r.event_id}-{r.tile_id}" / "s1grd" / f"{r.event_id}-{r.tile_id}-{r.bbox_id}_s1grd_post_*.tif"))
        return pd.Timestamp(re.search(r"post_(\d{8}T\d{6})", f[0]).group(1)) if f else pd.NaT

    gap = (pd.to_datetime(t.delineation_time_post) - t.apply(s1_time, axis=1)).dt.total_seconds().abs() / 3600
    return gap.groupby(t.event_id).median().dropna().rename("gap_h")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--s1", type=Path, required=True, help="unpacked GEOID-Flood tree with <AoI>/s1grd/*_post_*.tif")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    gaps = event_gaps(args.catalog, args.s1)
    rows = []
    for name, label in TESTS:
        d = load(args.runs, name)
        d = d[d.variant.isin(["sar_hand", "sar_only"])]
        ev = d.groupby(["variant", "seed", "event"])[["tp", "fp", "fn"]].sum()
        pos = (ev.tp + ev.fn).groupby("event").max() > 0  # events with labelled water, as compare()
        ev = ev[ev.index.get_level_values("event").isin(pos[pos].index)]
        iou = (ev.tp / (ev.tp + ev.fp + ev.fn)).groupby(["variant", "event"]).mean()
        gain = (iou.loc["sar_hand"] - iou.loc["sar_only"]).dropna()
        g = gaps.reindex(gain.index)
        rho, prho = spearmanr(g, gain, nan_policy="omit")
        for grp, lo, hi in GROUPS:
            evs = g[(g >= lo) & (g < hi)].index
            r = compare(d[d.event.isin(evs)], "sar_hand", "sar_only", np.random.default_rng(0), args.boot)
            rows.append({"test": label, "gap": grp, **{k: r[k] for k in ("events", "seeds", "event_mean", "ev_lo", "ev_hi", "improved", "worse")}})
        rows.append({"test": label, "gap": f"Spearman rho(gap, gain) = {rho:+.2f}, p = {prho:.2f}", "events": int(g.notna().sum())})
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"activations with a gap: {len(gaps)}; < 1 h {int((gaps < 1).sum())}, 1-24 h {int(((gaps >= 1) & (gaps < 24)).sum())}, "
          f">= 24 h {int((gaps >= 24).sum())}")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
