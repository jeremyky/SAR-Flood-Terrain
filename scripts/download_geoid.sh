#!/bin/bash
# Download GEOID-Flood v1.0 (Chiriaco et al., arXiv 2608.02315; CC BY 4.0), the version used in this study.
# We downloaded Hugging Face revision 868407460b (2026-08-04), whose shard index and tile catalogs are
# identical to the v1.0 tag. v1.1 (2026-10-29, now the default) has different splits (80 test / 159 train / 34 val
# activations instead of 82 / 161 / 35), so every download here is pinned to v1.0. The dataset's own
# downloader (at the code commit we used) has no revision option; it is run with the revision preset.
#
#   FLOODSEG_ROOT=/scratch/$USER/floodseg bash scripts/download_geoid.sh     # ~190 GB
set -euo pipefail
ROOT=${FLOODSEG_ROOT:-/scratch/$USER/floodseg}
cd "$ROOT"
mkdir -p logs geoid_hf
[ -d geoid-flood-code ] || git clone -q https://github.com/links-ads/geoid-flood.git geoid-flood-code
git -C geoid-flood-code checkout -q 3a1647ed11aea0c81d5f59a8022e9cb8548bddab
export GEOID_REVISION=778056948b8da6e752e5641c555bba758d637663   # tag v1.0

# catalogs (tile_catalog.parquet per tree) and README
python - <<'EOF'
from huggingface_hub import snapshot_download
import os
snapshot_download(repo_id="links-ads/geoid-flood", repo_type="dataset", revision=os.environ["GEOID_REVISION"],
                  allow_patterns=["*.md", "*.json", "*/tile_catalog.parquet", "*/*.csv"], local_dir="geoid_hf")
EOF

get_data() {  # the dataset's downloader with every Hugging Face call pinned to $GEOID_REVISION
  python - "$@" <<'PY'
import functools, os, runpy, sys
import huggingface_hub
for name in ("hf_hub_download", "snapshot_download"):
    setattr(huggingface_hub, name,
            functools.partial(getattr(huggingface_hub, name), revision=os.environ["GEOID_REVISION"]))
script = "geoid-flood-code/scripts/get_data.py"
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
PY
}
get_data --dest geoid_data --tree geoid-flood --split test      --layer s1grd label --workers 6 > logs/geoid_download_test.log 2>&1
get_data --dest geoid_data --tree geoid-flood --split train val --layer s1grd label --workers 6 > logs/geoid_download_trainval.log 2>&1
get_data --dest geoid_data --tree geoid-flood-heldout           --layer s1grd label --workers 6 > logs/geoid_download_heldout.log 2>&1
echo "done; next: sbatch slurm/prepare_geoid.sbatch and slurm/prepare_geoid_trainval.sbatch (see REPRODUCE.md)"
