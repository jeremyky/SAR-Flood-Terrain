#!/bin/bash
# Build the Zenodo deposit: code snapshot, run outputs + reports, the small data-derived files the reports
# need, and checkpoints in four groups, with SHA-256 sums and a README. Nothing is uploaded here
# (scripts/zenodo_upload.sh creates an unpublished draft; metadata: paper/zenodo.json).
#   sbatch slurm/archive.sbatch            # FLOODSEG_ROOT and OUT are optional
#SBATCH --job-name=floodseg-archive
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/floodseg/logs/%x-%j.out

set -euo pipefail
[ -f pyproject.toml ] || { echo "run from the repository root (sbatch starts in the submit directory)" >&2; exit 1; }
S=${FLOODSEG_ROOT:-/scratch/$USER/floodseg}
git diff --quiet HEAD || { echo "uncommitted changes; commit first" >&2; exit 1; }
if git grep -q 'zenodo[.]PENDING' -- . ':!scripts' ':!slurm' && [ -z "${ALLOW_NO_DOI:-}" ]; then
  echo "placeholder Zenodo DOI still in: $(git grep -l 'zenodo[.]PENDING' -- . ':!scripts' ':!slurm' | tr '\n' ' ')" >&2
  echo "reserve it (scripts/zenodo_upload.sh create), fill it in and commit first" >&2; exit 1
fi
commit=$(git rev-parse --short HEAD)
OUT=${OUT:-$S/archive_$commit}
mkdir -p "$OUT"

# 1. code at the commit the paper's numbers come from
git archive --format=tar.gz --prefix=sar-flood-terrain/ -o "$OUT/code_$commit.tar.gz" HEAD

# 2. every run directory without weights (resolved config incl. git commit, training history, metrics,
#    per-chip confusion counts and probability histograms of every evaluation) and every report;
#    failed attempts excluded
tar -C "$S" --exclude='*.pt' --exclude='*.failed_*' -czf "$OUT/run_outputs.tar.gz" runs reports

# 3. small files derived from the public data that the report scripts read (no imagery): split lists
#    (which events are "unseen"), land-cover fractions, GEOID-Flood tile catalogs
(cd "$S" && { find data -path '*/splits/*.txt'; find data -maxdepth 2 -name '*.csv';
              find geoid_hf -name tile_catalog.parquet 2>/dev/null || true; } | sort) > "$OUT/metadata.list"
tar -C "$S" -czf "$OUT/metadata.tar.gz" -T "$OUT/metadata.list"

# 4. checkpoints of every model behind a GEOID-Flood result (leave-one-event-out models retrain in minutes)
ck() {  # group name, then find paths and tests
  local name=$1; shift
  (cd "$S" && find "$@" -name best.pt -not -path '*.failed_*' | sort) > "$OUT/checkpoints_$name.list"
  tar -C "$S" -cf "$OUT/checkpoints_$name.tar" -T "$OUT/checkpoints_$name.list"
}
G="runs/geoid runs/geoid_lc runs/geoid_tm runs/geoid_lc_ep30"
ck sen1floods11_unet       runs/all -not -path '*/fm_*'
ck sen1floods11_terramind  runs/all -path '*/fm_*'
ck geoid_unet              $G -not -path '*/fm_*'
ck geoid_terramind         $G -path '*/fm_*'

cp paper/zenodo_README.md "$OUT/README.md"
(cd "$OUT" && sha256sum code_*.tar.gz run_outputs.tar.gz metadata.tar.gz checkpoints_*.tar *.list README.md > SHA256SUMS)
du -sh "$OUT"/*
echo "wrote $OUT (commit $commit)"
