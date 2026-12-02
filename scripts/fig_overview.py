"""Overview figure (manuscript Fig. 1): models trained on the 11 Sen1Floods11 events, tested on GEOID-Flood.

(a), (b) Every test flood as one dot: event IoU of the SAR-only U-Net (x) against the SAR + HAND U-Net (y),
    each averaged over seeds 0-4; all water (79 events) and flooded water only (77). Dots above the diagonal
    are floods that HAND improves. Event IoU pools a flood's tiles, as Table III.
(c) Gain over the SAR-only U-Net in event-mean flood IoU on 77 GEOID-Flood events for terrain inputs and for
    TerraMind with and without HAND (two-way 95% CIs). + HAND uses every seed (0-4, #15); the other rows use
    the seeds of Tables IV and VI (0-2).

    python scripts/fig_overview.py --scratch /scratch/$USER/floodseg --out figures/fig_overview.png \
        --fm fm_sar_lr1e-4 fm_sar_hand_lr1e-4 --fm-report transfer_fm_lr.csv

Reads the run outputs under runs/all (per-chip confusion counts), reports/transfer_headline.csv
(scripts/revision_transfer_report.py headline) and reports/ablation_all.csv (scripts/ablation_all_report.py
--seeds seed0 seed1 seed2; or --fm-report); only the TerraMind + HAND row, which no table reports, is computed
here with the same bootstrap (hand_gate.compare).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hand_gate import compare, load  # noqa: E402
from make_figures import COLORS, INK, INK2, SURFACE, plt, save  # noqa: E402

GREY = "#8a8984"


def seed_gains(d: pd.DataFrame, x: str, y: str) -> pd.Series:
    """Per-seed event-mean IoU of x minus y (events with labelled pixels), as hand_gate.compare."""
    ev = d.groupby(["variant", "seed", "event"])[["tp", "fp", "fn"]].sum()
    pos = (ev.tp + ev.fn).groupby("event").max() > 0
    ev = ev[ev.index.get_level_values("event").isin(pos[pos].index)]
    iou = ev.tp / (ev.tp + ev.fp + ev.fn)
    return (iou.loc[x] - iou.loc[y]).dropna().groupby("seed").mean()


def event_iou(d: pd.DataFrame, variant: str) -> pd.Series:
    """Event IoU (tiles pooled within the event) per seed, averaged over seeds; events with labelled pixels."""
    ev = d[d.variant == variant].groupby(["seed", "event"])[["tp", "fp", "fn"]].sum()
    ev = ev[(ev.tp + ev.fn) > 0]
    return (ev.tp / (ev.tp + ev.fp + ev.fn)).groupby("event").mean()


def per_flood(ax, d: pd.DataFrame, title: str, color: str) -> None:
    x, y = event_iou(d, "sar_only"), event_iou(d, "sar_hand")
    x, y = x.align(y, join="inner")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, zorder=1)
    ax.scatter(x, y, s=13, color=color, edgecolor=SURFACE, linewidth=0.5, zorder=2)
    up, down = int((y > x).sum()), int((y < x).sum())
    ax.text(0.04, 0.96, f"{up} of {len(x)} floods\nbetter with HAND", transform=ax.transAxes, va="top",
            fontsize=7.5, color=INK)
    tie = len(x) - up - down
    ax.text(0.96, 0.04, f"{down} worse" + (f", {tie} tie" if tie else ""), transform=ax.transAxes, ha="right",
            fontsize=7.5, color=INK2)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.set_xlabel("SAR only (event IoU)")
    ax.set_ylabel("SAR + HAND")
    ax.set_title(title, loc="left")
    print(title, {"floods": len(x), "better": up, "mean": (round(float(x.mean()), 3), round(float(y.mean()), 3))})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("figures/fig_overview.png"))
    p.add_argument("--fm", nargs=2, default=["fm_sar", "fm_sar_hand"], metavar=("TM", "TM_HAND"),
                   help="TerraMind run dirs under runs/all (the learning rates selected in PREREGISTRATIONS.md #12)")
    p.add_argument("--fm-report", default="ablation_all.csv",
                   help="report under reports/ holding '<TM> - sar_only' (Table VI): ablation_all.csv or transfer_fm_lr.csv")
    args = p.parse_args()
    rep, runs = args.scratch / "reports", args.scratch / "runs"
    c = COLORS["sar_hand"]

    W, H = 7.16, 2.45
    fig = plt.figure(figsize=(W, H))
    side = 1.3  # square scatter panels, inches
    a1 = fig.add_axes([0.075, 0.25, side / W, side / H])
    a2 = fig.add_axes([0.335, 0.25, side / W, side / H])
    b = fig.add_axes([0.71, 0.25, 0.255, side / H])
    head = pd.read_csv(rep / "transfer_headline.csv").set_index(["test", "comparison"])
    water = load(runs / "all", "geoid_test")
    flood = load(runs / "all", "geoid_test_flood")
    per_flood(a1, water, "(a) Water", c)
    per_flood(a2, flood, "(b) Flood extent", c)

    # (c) what helps on new floods
    abl = pd.read_csv(rep / "ablation_all.csv").set_index(["test", "comparison"])
    tm, tmh = args.fm
    fmr = pd.read_csv(rep / args.fm_report).set_index(["test", "comparison"])
    fl = flood.assign(variant=flood.variant.replace({tm: "TM", tmh: "TM_HAND"}))
    dw = pd.read_csv(rep / "dem_window.csv")
    dw = dw[dw.dem.str.startswith("DEM centred")].set_index(["test", "comparison"])
    items = [("+ DEM, slope", abl.loc[("flooded only", "sar_dem_slope - sar_only")], GREY),
             ("+ DEM, slope †", dw.loc[("flooded only", "sar_dem_slope - sar_only")], GREY),
             ("+ HAND", head.loc[("flooded only", "sar_hand - sar_only")], c),
             ("+ HAND, DEM, slope", abl.loc[("flooded only", "sar_terrain - sar_only")], c),
             ("TerraMind (101 M)", fmr.loc[("flooded only", f"{tm} - sar_only")], COLORS["sar_only"]),
             ("TerraMind + HAND", pd.Series(compare(fl, "TM_HAND", "sar_only", np.random.default_rng(0), 10000)), COLORS["sar_only"])]
    for i, (label, r, col) in enumerate(items):
        b.plot([r.ev_lo, r.ev_hi], [i, i], color=col, lw=2, solid_capstyle="round")
        b.plot(r.event_mean, i, "o", ms=7, color=col, mec=SURFACE, mew=1.2)
        b.annotate(f"{r.event_mean:+.3f}".replace("-", "−"), (r.ev_hi, i), xytext=(6, 0),
                   textcoords="offset points", va="center", fontsize=7.5, color=INK2)
    b.set_yticks(range(len(items)), [it[0] for it in items])
    b.set_xlabel("Gain over SAR-only U-Net (7.8 M)\n(event-mean flood IoU)")
    b.set_title(f"(c) Gains on {int(items[1][1]['events'])} new floods", loc="left")
    b.axvline(0, color=INK2, lw=0.8)
    b.invert_yaxis()
    b.grid(axis="y", visible=False)
    b.tick_params(axis="y", length=0)
    b.set_xlim(-0.08, 0.10)
    fig.suptitle("Trained on the 11 Sen1Floods11 events, tested on new GEOID-Flood floods", x=0.01, y=0.97, ha="left",
                 fontsize=10)
    b.tick_params(axis="y", labelsize=8)
    save(fig, args.out)
    print({k: {q: round(float(it[1][q]), 4) for q in ("event_mean", "ev_lo", "ev_hi", "seeds")}
           for k, it in zip([i[0] for i in items], items)})


if __name__ == "__main__":
    main()
