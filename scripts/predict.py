"""Water map for a new Sentinel-1 scene from a trained run (config.yaml + best.pt, e.g. from the Zenodo archive).

Inputs are GeoTIFFs on one grid: the S1 GRD image as two bands VV, VH in dB (as Sen1Floods11's S1Hand), and,
if the run uses them, HAND (m), DEM (m) and slope (degrees) resampled onto that grid (scripts/build_terrain.py
does this for Sen1Floods11-style tiles). Scaling is floodseg.data.normalize, as in training; pixels with a
missing input are written as nodata (255). Large scenes are processed in windows.

    python scripts/predict.py --run runs/all/sar_hand/seed0 --s1 scene_S1.tif --hand scene_HAND.tif \
        --out scene_water.tif [--prob scene_prob.tif] [--hand-mask 15]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np  # noqa: F401  (import before torch: the conda libstdc++ must load first)
import rasterio
import torch
import torch.nn.functional as F
import yaml

from floodseg.data import normalize
from floodseg.model import build_model

NODATA = 255


def load_run(run: Path, device) -> tuple[torch.nn.Module, list[str], float]:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    channels = list(cfg["data"]["channels"])
    if any(c.endswith("_pre") or c == "jrc" for c in channels):
        raise SystemExit(f"{run}: inputs {channels} are not supported here (change-detection / JRC runs)")
    mcfg = dict(cfg.get("model", {}))
    if mcfg.get("arch") == "terramind":
        mcfg["pretrained"] = False  # weights come from best.pt
    elif mcfg.get("encoder"):
        mcfg["encoder_weights"] = None
    model = build_model(len(channels), mcfg).to(device).eval()
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    return model, channels, cfg.get("eval", {}).get("threshold", 0.5)


def read(path: Path, profile: dict | None, bands: int) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        if profile and (src.shape != (profile["height"], profile["width"]) or src.transform != profile["transform"]):
            raise SystemExit(f"{path} is not on the S1 grid (shape {src.shape}, transform {src.transform})")
        arr = src.read(list(range(1, bands + 1))).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        return arr, src.profile


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="run directory with config.yaml and best.pt")
    p.add_argument("--s1", type=Path, required=True, help="GeoTIFF, bands VV, VH in dB")
    p.add_argument("--hand", type=Path)
    p.add_argument("--dem", type=Path)
    p.add_argument("--slope", type=Path)
    p.add_argument("--out", type=Path, required=True, help="uint8 GeoTIFF: 1 water, 0 dry, 255 nodata")
    p.add_argument("--prob", type=Path, help="optional float32 GeoTIFF of the water probability")
    p.add_argument("--threshold", type=float, help="default: the run's eval.threshold (0.5)")
    p.add_argument("--hand-mask", type=float, help="set water above this HAND (m) to dry (post-processing)")
    p.add_argument("--window", type=int, default=1024)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, channels, thr = load_run(args.run, device)
    thr = args.threshold if args.threshold is not None else thr

    s1, profile = read(args.s1, None, 2)
    raw = {"vv": s1[0], "vh": s1[1]}
    for ch in ("hand", "dem", "slope"):
        path = getattr(args, ch)
        if ch in channels or (ch == "hand" and args.hand_mask is not None):
            if path is None:
                raise SystemExit(f"the run uses {ch}: pass --{ch}")
            raw[ch] = read(path, profile, 1)[0][0]
    x = np.stack([normalize(ch, raw[ch]) for ch in channels])  # dem: relief relative to the scene median
    missing = ~np.isfinite(x).all(axis=0)
    x = torch.from_numpy(np.nan_to_num(x, nan=0.0))

    h, w = missing.shape
    prob = np.zeros((h, w), np.float32)
    win = args.window
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for i in range(0, h, win):
            for j in range(0, w, win):
                tile = x[:, i:i + win, j:j + win]
                th, tw = tile.shape[1:]
                ph, pw = -th % 32, -tw % 32  # four 2x downsamplings (U-Net) / 16-px patches (TerraMind)
                tile = F.pad(tile[None], (0, pw, 0, ph), mode="reflect" if min(th, tw) > 32 else "constant")
                logits = model(tile.to(device)).float()[0, 0, :th, :tw]
                prob[i:i + th, j:j + tw] = torch.sigmoid(logits).cpu().numpy()

    water = (prob >= thr).astype(np.uint8)
    if args.hand_mask is not None:
        water[np.nan_to_num(raw["hand"], nan=0.0) > args.hand_mask] = 0
    water[missing] = NODATA
    out = dict(profile, count=1, dtype="uint8", nodata=NODATA, compress="deflate")
    with rasterio.open(args.out, "w", **out) as dst:
        dst.write(water, 1)
    if args.prob:
        prob[missing] = np.nan
        with rasterio.open(args.prob, "w", **dict(profile, count=1, dtype="float32", nodata=np.nan,
                                                   compress="deflate")) as dst:
            dst.write(prob, 1)
    valid = ~missing
    print(f"{args.out}: water {water[valid].mean():.3%} of {valid.sum()} valid pixels (threshold {thr})")


if __name__ == "__main__":
    main()
