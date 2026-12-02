# Height Above Nearest Drainage for Cross-Event Sentinel-1 Flood Mapping: code, run outputs and checkpoints

Jeremy Ky, Bao Duong, Rich Nguyen (University of Virginia). Code repository:
https://github.com/jeremyky/SAR-Flood-Terrain (the `code_<commit>.tar.gz` here is that repository at the
commit the paper's numbers come from).

## Files

| file | size | contents |
|---|---|---|
| `code_<commit>.tar.gz` | ~5 MB | the repository: code (MIT), configs, SLURM jobs, `REPRODUCE.md`, `PREREGISTRATIONS.md`, locked environments, paper source |
| `run_outputs.tar.gz` | ~0.2 GB | `runs/` and `reports/`: every run directory without weights (resolved `config.yaml`, `history.json`, `metrics.json`, per-chip confusion counts and probability histograms for every evaluation) and every report table the paper quotes |
| `metadata.tar.gz` | ~1 MB | small files derived from the public data that the report scripts read: split lists (`data/*/splits/*.txt`, which define training subsets and "unseen" test events), land-cover fractions, GEOID-Flood tile catalogs. No imagery |
| `checkpoints_sen1floods11_unet.tar` | ~2 GB | `best.pt` of every U-Net / ResNet-34 U-Net trained on the 11 Sen1Floods11 events (`runs/all/...`) |
| `checkpoints_sen1floods11_terramind.tar` | ~12 GB | TerraMind-1.0-base fine-tuned on Sen1Floods11, all learning rates (`runs/all/fm_*`) |
| `checkpoints_geoid_unet.tar` | ~5 GB | U-Net and change-detection U-Net trained on GEOID-Flood (159 events, learning-curve and equal-tiles subsets, 30-epoch subsets) |
| `checkpoints_geoid_terramind.tar` | ~6 GB | TerraMind fine-tuned on GEOID-Flood (20 and 159 events) |
| `checkpoints_*.list` | | the run directories in each checkpoint tar |
| `SHA256SUMS` | | `sha256sum -c SHA256SUMS` (`--ignore-missing` if you downloaded only some files) |

Every tar unpacks into the same tree (`runs/<group>/<variant>/seed<k>/`), so the checkpoints land next to
their run outputs. Leave-one-event-out checkpoints are not included (they retrain in minutes).

## Run layout

| path | what (paper section) |
|---|---|
| `runs/all/<variant>/seed<k>` | trained on all 11 Sen1Floods11 events, scored on GEOID-Flood (V-B to V-E); `fm_*` TerraMind, `r34_*` ResNet-34 |
| `runs/<variant>/seed<k>` | Sen1Floods11 official split (V-A) |
| `runs/loeo/<event>/<variant>/seed<k>` | leave-one-event-out (V-A, Table S1) |
| `runs/geoid/<variant>/seed<k>` | trained on GEOID-Flood train, 159 events (V-F, VI-D) |
| `runs/geoid_lc/e<N>/<variant>/seed<k>` | learning curve, N training events, draw k (V-F) |
| `runs/geoid_tm/e<N>/...` | equal-tiles control, 500 tiles; seeds 3-5 are the pre-registered confirmation draws |
| `runs/geoid_lc_ep30/e<N>/...` | learning curve at 30 epochs (Table S13) |
| `runs/pilot_fm/...` | TerraMind learning-rate pilot for GEOID-Flood training |
| `<run>/external_<test set>/` | one evaluation: `chips.csv` (per-tile confusion counts), `metrics.json`, `prob_hist.npz` |

Variants: `sar_only` (VV, VH), `sar_hand` (+ HAND), `sar_dem_slope`, `sar_terrain` (HAND, DEM, slope),
`sar_jrc` / `sar_hand_jrc` (+ permanent water), `sar_hand_md` (HAND dropout), `sar_hand_swap` (another event's
HAND), `sar_mono*` / `sar_ceil` (physics losses), `cd_*` (pre + post image).

## Check the paper's numbers (no data download, no GPU)

```bash
# in the directory holding the downloaded files
sha256sum -c --ignore-missing SHA256SUMS
tar xzf code_*.tar.gz && tar xzf run_outputs.tar.gz && tar xzf metadata.tar.gz
export FLOODSEG_ROOT=$PWD
conda env create -p ./env -f sar-flood-terrain/env/environment.lock.yml && conda activate ./env
cd sar-flood-terrain && pip install -e . && pytest -q tests
python scripts/revision_transfer_report.py headline --runs $FLOODSEG_ROOT/runs/all   # Table III
OUT=$FLOODSEG_ROOT/reports/check bash slurm/paper_reports.sbatch                       # Tables VII-VIII, S2-S7
```

`REPRODUCE.md` maps every table and figure to its command; compare with the files under `reports/`
(the report job's output with `reports/paper_20261124/`). Every
model comparison regenerates this way; only the label check (Table S15), the split-overlap counts and the
example-tile figure read the imagery. We regenerated the tables from these files alone, in a fresh
environment and with the original data hidden, before upload.

## Use a checkpoint on a new scene

```bash
tar -C $FLOODSEG_ROOT -xf checkpoints_sen1floods11_unet.tar   # lands next to the run outputs
python scripts/predict.py --run $FLOODSEG_ROOT/runs/all/sar_hand/seed0 \
    --s1 scene_S1.tif --hand scene_HAND.tif --out scene_water.tif
```

Inputs: Sentinel-1 GRD as a 2-band GeoTIFF (VV, VH, dB) and HAND (m) on the same grid, e.g. ASF GLO-30
HAND resampled with `scripts/build_terrain.py`. Models trained with DEM and slope need `--dem`/`--slope`. On
GEOID-Flood test tiles `predict.py` reproduces the archived evaluation counts (U-Net exactly; ResNet-34 and
TerraMind to within a few pixels per tile, from GPU floating-point differences). TerraMind checkpoints need
the second environment (`env/README-fm.md`).

## Retrain

Download the public data and run the sweeps: `REPRODUCE.md`, sections 1-3.

## Licenses

Run outputs, reports, metadata and checkpoints: CC BY 4.0. Code: MIT (`LICENSE` in the code archive).
TerraMind checkpoints are fine-tuned from IBM/ESA TerraMind-1.0-base (Apache-2.0); ResNet-34 encoders start
from torchvision ImageNet weights (BSD-3-Clause). Derived from Sen1Floods11, GEOID-Flood (CC BY 4.0),
Copernicus GLO-30 DEM, ASF GLO-30 HAND, ESA WorldCover and JRC Global Surface Water, which keep their own
licenses and are not redistributed here.

## Cite

Cite the paper (see the repository README) and this archive: doi:10.5281/zenodo.24725960.
