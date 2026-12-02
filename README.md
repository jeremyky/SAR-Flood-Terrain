# Height Above Nearest Drainage for Cross-Event Sentinel-1 Flood Mapping

Code and paper for an event-level study of height above nearest drainage (HAND) as an input to Sentinel-1
flood segmentation models, tested on flood events they were not trained on.

Jeremy Ky, Bao Duong, Rich Nguyen (University of Virginia).
Preprint (paper + supplement): [`paper/preprint.pdf`](paper/preprint.pdf). LaTeX source: `paper/jstars/`.

## Findings

A U-Net trained on the 11 events of Sen1Floods11 and tested on 79 external Copernicus emergency activations
from GEOID-Flood:

- **Improved cross-event flood segmentation.** With HAND as an extra input channel, water mapping improves on
  68 of 79 floods (event IoU 0.572 → 0.635, 5 seeds) and flood-extent mapping on 57 of 77 (0.317 → 0.350).
  The gain holds without a threshold and under GEOID-Flood's own pre/post protocol, where the model matches
  U-Nets trained on GEOID-Flood's 159 training events, and the flood gain is largest on floods whose labels
  were drawn from the input scene itself.
- **The gain needs correctly located terrain.** At the event level, HAND shifted by 500 m or taken from
  another flood recovers none of it; elevation and slope recover about half once the DEM is normalized as in
  training; a permanent-water map recovers none of the flood-extent gain.
- **HAND works best as an input.** As a post-processing mask it recovers about a third of the input's
  event-mean gain, and as a physics loss, suggestively, about a quarter of the flood gain. With the same
  training data, a 7.8 M-parameter U-Net with HAND beats a fine-tuned 101 M-parameter TerraMind without it
  at all five learning rates tried.

Limits: on nine later (2026) floods only the water gain replicates; on Sen1Floods11's own test tiles the
gain is near zero; and models trained on GEOID-Flood's 159 events show no detectable flood-extent gain.

## Setup

```bash
conda env create -p ~/.conda/envs/floodseg -f env/environment.lock.yml   # exact versions used
conda activate ~/.conda/envs/floodseg
pip install -e .
pytest -q tests

python scripts/download_sen1floods11.py --root /scratch/$USER/floodseg/data/sen1floods11   # ~0.7 GB
python scripts/build_terrain.py        --root /scratch/$USER/floodseg/data/sen1floods11   # GLO-30 DEM, HAND, slope
```

GEOID-Flood preparation, the TerraMind environment and every experiment are in `REPRODUCE.md`.

## Without retraining

The Zenodo archive ([doi:10.5281/zenodo.24725960](https://doi.org/10.5281/zenodo.24725960)) holds the code at the paper's commit, every run's outputs and
reports, the split lists, and the checkpoints. Unpacked into `$FLOODSEG_ROOT`, it regenerates every model
comparison in the paper without the data or a GPU (`paper/zenodo_README.md`). To map water on a new
Sentinel-1 scene with a trained model:

```bash
python scripts/predict.py --run $FLOODSEG_ROOT/runs/all/sar_hand/seed0 \
    --s1 scene_S1.tif --hand scene_HAND.tif --out scene_water.tif   # VV, VH in dB; HAND (m) on the same grid
```

## Running

```bash
# one model (SLURM); variants are command-line overrides of the config
sbatch slurm/train.sbatch configs/base.yaml name=sar_hand seed=0 data.channels=[vv,vh,hand]

# leave one event out
sbatch slurm/train.sbatch configs/base.yaml name=loeo/Bolivia/sar_only split.mode=loeo split.held_out=Bolivia
```

Outputs go to `<output_root>/<name>/seed<k>/`: `best.pt` (selected on validation IoU), `config.yaml`
(fully resolved), `history.json`, `metrics.json` and per-chip confusion counts.

## Layout

| path | contents |
|---|---|
| `src/floodseg/` | data loading (Sen1Floods11 / GEOID-Flood tiles + terrain), U-Net and TerraMind models, losses, metrics, training |
| `configs/` | base configs; variants are overrides (`configs/experiments.md`) |
| `scripts/` | data download and preparation, sweeps, evaluation, report and figure scripts |
| `slurm/` | SLURM jobs for training, evaluation, reports, figures and the archive |
| `env/` | locked environments (main and TerraMind) |
| `experiments/slurm_history.tsv` | every SLURM submission of the study, with the exact command |
| `figures/` | paper figures (PNG and PDF) |
| `paper/jstars/` | manuscript and supplement (LaTeX) |
| `tests/` | unit tests for losses, metrics, model and HAND dropout |
| `paper/zenodo*` | Zenodo archive README and metadata (`slurm/archive.sbatch`, `scripts/zenodo_upload.sh`) |

## Data

All public: Sen1Floods11 v1.1 (`gs://sen1floods11`), GEOID-Flood (CC BY 4.0), Copernicus GLO-30 DEM
(`s3://copernicus-dem-30m`), ASF GLO-30 HAND (`s3://glo-30-hand`), ESA WorldCover 2021, JRC Global Surface
Water. Terrain is resampled bilinearly onto each tile's 10-m grid, so every channel lines up pixel for
pixel with the labels.

## License

Code: MIT (`LICENSE`). Data are third-party and keep their own licenses; this repository does not
redistribute them.
