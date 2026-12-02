"""Paths recorded in a run's config.yaml are absolute on the machine that trained it. `data_root` re-roots a
run's data.root under $FLOODSEG_ROOT/data when FLOODSEG_ROOT is set, so archived runs (Zenodo) work elsewhere."""
from __future__ import annotations

import os
from pathlib import Path


def data_root(configured: str | Path) -> Path:
    p = Path(configured)
    root = os.environ.get("FLOODSEG_ROOT")
    return Path(root) / "data" / p.name if root else p
