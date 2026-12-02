#!/bin/bash
# Regenerate the report tables that the manuscript quotes for GEOID-Flood-trained models and the protocol (Sections V-B
# to V-F and VI-D, Tables VII-VIII, S2-S7, S13-S14), into one dated folder. Needs only run outputs, reports/hand_stats_geoid_test.csv
# and the split lists (all in the Zenodo deposit), not the imagery.
# All scripts use fixed bootstrap seeds, so re-running reproduces the numbers exactly.
#   sbatch slurm/paper_reports.sbatch
#SBATCH --job-name=floodseg-paper-reports
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/%u/floodseg/logs/%x-%j.out

set -uo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
ENV=${FLOODSEG_ENV:-$HOME/.conda/envs/floodseg}; [ -d "$ENV" ] && conda activate "$ENV"   # else the active env
[ -f pyproject.toml ] || { echo "run from the repository root (sbatch starts in the submit directory)" >&2; exit 1; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # this checkout's floodseg
S=${FLOODSEG_ROOT:-/scratch/$USER/floodseg}
TRAIN=${TRAIN:-$S/data/geoid_trainval/splits/train.txt}   # train_valid.txt: unseen by train and validation (#11)
OUT=${OUT:-$S/reports/paper_$(date +%Y%m%d)}
mkdir -p $OUT
CONFIRM=$(echo geoid_tm/e{20,40,159}/seed{3,4,5})  # pre-registered confirmation draws (§5.4)
lc() { python scripts/learning_curve_report.py --runs $S/runs "$@"; }
{
  echo "# paper report tables, $(date), commit $(git rev-parse --short HEAD)"
  for name in geoid_test_flood geoid_test; do
    echo; echo "## §5.3/5.4 learning curve (exploratory draws 0-4, full 159 seeds 0-2), unseen, $name"
    lc --name $name --unseen-only $TRAIN --out $OUT/lc_unseen_$name.csv
    echo; echo "## §5.4 equal-tiles control (500 tiles, exploratory draws 0-2), unseen, $name"
    lc --name $name --curve-dir geoid_tm --full-dir "" --unseen-only $TRAIN --draws seed0 seed1 seed2 \
       --out $OUT/tiles_unseen_$name.csv
    echo; echo "## §5.4 events vs tiles (exploratory draws), unseen, $name"
    python scripts/volume_vs_diversity.py --runs $S/runs --name $name --unseen-only $TRAIN \
       --exclude-draws $CONFIRM --out $OUT/volume_vs_diversity_unseen_$name.csv
  done
  for name in geoid_test_flood geoid_test; do
    for pair in sar_dem_slope:sar_only sar_hand:sar_only sar_terrain:sar_only sar_hand:sar_dem_slope sar_terrain:sar_hand \
                sar_jrc:sar_only sar_hand:sar_jrc sar_hand_jrc:sar_hand fm_sar_hand:fm_sar fm_sar:sar_only sar_hand:fm_sar; do
      echo; echo "## §5.4 terrain / JRC ablation and TerraMind (Table S3), unseen, $name, ${pair%:*} vs ${pair#*:}"
      lc --name $name --unseen-only $TRAIN --variant ${pair%:*} --base ${pair#*:} --out $OUT/ablate_${name}_${pair/:/_vs_}.csv
    done
  done
  echo; echo "## §5.3 shared activations, geoid_test_flood"
  lc --name geoid_test_flood --shared-only $TRAIN --out $OUT/lc_shared_geoid_test_flood.csv
  echo; echo "## §5.3 held-out 2026, geoid_heldout_flood"
  lc --name geoid_heldout_flood --out $OUT/lc_heldout_geoid_heldout_flood.csv
  echo; echo "## Table VII, Sen1Floods11 minus overlapping events, GEOID-trained (159 events)"
  python scripts/external_report.py --runs $S/runs/geoid --name sen1floods11 --pairs sar_hand:sar_only
  echo "## Table S18 and V-B: Sen1Floods11-trained models on the held-out 2026 events (registered #4/#5; row 1 all seeds)"
  python scripts/ablation_all_report.py --runs $S/runs/all --seeds seed0 seed1 seed2 --out $OUT/ablation_all_registered.csv
  python scripts/ablation_all_report.py --runs $S/runs/all --out $OUT/ablation_all_allseeds.csv
  echo "## Table S19: additional checks (exploratory)"
  python scripts/endpoints_same_events.py --runs $S/runs --train-list $TRAIN --out $OUT/endpoints_same_events.csv
  python scripts/holm_family10.py --runs $S/runs/all --out $OUT/holm_family10.csv
  python scripts/draw_t_intervals.py --runs $S/runs --train-list $TRAIN --out $OUT/draw_t_intervals.csv
  if [ -d $S/runs/all/sar_dem_slope/seed0/external_geoid_test_flood_demw512 ]; then   # needs the GPU re-scoring (REPRODUCE.md)
    python scripts/dem_window_report.py --runs $S/runs/all --out $OUT/dem_window.csv
  fi
  if [ -d $S/geoid_data/geoid-flood ]; then   # needs the GEOID-Flood file names (acquisition times), not in the archive
    python scripts/label_timing.py --catalog $S/geoid_hf/geoid-flood/tile_catalog.parquet --s1 $S/geoid_data/geoid-flood \
      --runs $S/runs/all --out $OUT/label_timing.csv
  fi
  for name in geoid_test_flood geoid_test; do
    echo; echo "## §5.3 threshold-free (AP), GEOID-trained (159 events), unseen, $name"
    python scripts/eval_prob_hist.py report --runs $S/runs/geoid --name $name --train-list $TRAIN
  done
  for runs in all geoid geoid_lc/e20; do
    for split in test heldout; do
      echo; echo "## §5.2/5.3/5.5 GEOID-Flood protocol, runs/$runs, $split"
      python scripts/eval_geoid_protocol.py report --runs $S/runs/$runs --name geoid_proto_$split --train-list $TRAIN \
         --out $OUT/proto_${runs//\//_}_$split.csv
    done
  done
  for name in geoid_test_flood geoid_test; do
    echo; echo "## §5.4 pre-registered confirmation test (draws 3-5), unseen, $name"
    python scripts/confirm_gain_vs_events.py --runs $S/runs --name $name --unseen-only $TRAIN
  done
  for runs in geoid_lc/e20 geoid; do
    for name in geoid_test_flood geoid_test geoid_proto_test; do
      echo; echo "## §5.7 relief gate (Table S6), runs/$runs, $name"
      python scripts/hand_gate.py report --runs $S/runs/$runs --stats $S/reports/hand_stats_geoid_test.csv --name $name \
         --train-list $TRAIN --out $OUT/gate_${runs//\//_}_$name.csv
    done
    echo; echo "## §5.7 HAND dropout (Table S7), runs/$runs"
    python scripts/dropout_report.py --runs $S/runs/$runs --train-list $TRAIN --out $OUT/dropout_${runs//\//_}.csv
  done
} > $OUT/report.txt 2>&1
echo "wrote $OUT"
