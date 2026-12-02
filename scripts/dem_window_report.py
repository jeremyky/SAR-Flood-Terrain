"""Does the DEM baseline lose in the transfer because its channel is centred differently at test time?

Exploratory check. The DEM enters as relief relative to the tile median: the
5.12-km chip in Sen1Floods11 training, the 10.24-km tile in GEOID-Flood testing, so the test-time relief range
is wider. The DEM models are re-scored with the DEM centred on 512-pixel windows (`eval_external.py
--dem-window 512`, outputs external_<name>_demw512) and compared with the SAR-only and SAR + HAND models as in
Table IV (seeds 0-2, two-way CIs).

    python scripts/dem_window_report.py --runs $S/runs/all --out $S/reports/dem_window.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hand_gate import compare, load  # noqa: E402

SEEDS = ["seed0", "seed1", "seed2"]
PAIRS = (("sar_dem_slope", "sar_only"), ("sar_hand", "sar_dem_slope"), ("sar_terrain", "sar_only"),
         ("sar_terrain", "sar_hand"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True, help="runs/all")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for name, label in (("geoid_test_flood", "flooded only"), ("geoid_test", "all water")):
        base = load(args.runs, name, SEEDS)
        win = load(args.runs, f"{name}_demw512", SEEDS)
        for dem, tag in ((base, "tile-centred DEM (as trained, Table IV)"), (win, "DEM centred on 512-px windows")):
            d = pd.concat([base[~base.variant.isin(["sar_dem_slope", "sar_terrain"])],
                           dem[dem.variant.isin(["sar_dem_slope", "sar_terrain"])]])
            for x, y in PAIRS:
                r = compare(d, x, y, np.random.default_rng(0), args.boot)
                rows.append({"test": label, "dem": tag, "comparison": f"{x} - {y}",
                             **{k: r[k] for k in ("events", "seeds", "event_mean", "ev_lo", "ev_hi", "improved", "worse")}})
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
