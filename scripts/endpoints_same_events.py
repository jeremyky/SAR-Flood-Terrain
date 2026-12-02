"""HAND gain of the 11-event (Sen1Floods11) and 159-event (GEOID-Flood) U-Nets on the same test events.

Exploratory check. The paper's two endpoints are scored on different event sets:
the Sen1Floods11-trained models on all 77/79 GEOID-Flood test events, the GEOID-trained models on the 38/39
activations absent from GEOID-Flood train. This scores both on the latter set, so the contrast is between
training data only (dataset and number of events together), not test events.

    python scripts/endpoints_same_events.py --runs $S/runs --train-list $S/data/geoid_trainval/splits/train.txt \
        --out $S/reports/endpoints_same_events.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hand_gate import compare, load  # noqa: E402
from learning_curve_report import unseen_only  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True, help="root holding runs/all (Sen1Floods11) and runs/geoid (159 events)")
    p.add_argument("--train-list", type=Path, required=True)
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for name, label in (("geoid_test_flood", "flooded only"), ("geoid_test", "all water")):
        for group, sub in (("Sen1Floods11, 11 events", "all"), ("GEOID-Flood, 159 events", "geoid")):
            d = unseen_only(load(args.runs / sub, name), args.train_list)
            r = compare(d, "sar_hand", "sar_only", np.random.default_rng(0), args.boot)
            rows.append({"test": f"{label}, unseen activations", "training": group,
                         **{k: r[k] for k in ("events", "seeds", "event_mean", "ev_lo", "ev_hi", "improved", "worse")}})
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
