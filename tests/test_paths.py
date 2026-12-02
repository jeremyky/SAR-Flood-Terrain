from pathlib import Path

from floodseg.paths import data_root


def test_data_root_rerooted_under_floodseg_root(monkeypatch):
    monkeypatch.setenv("FLOODSEG_ROOT", "/elsewhere/floodseg")
    assert data_root("/scratch/someone/floodseg/data/geoid_trainval") == Path("/elsewhere/floodseg/data/geoid_trainval")


def test_data_root_unchanged_without_floodseg_root(monkeypatch):
    monkeypatch.delenv("FLOODSEG_ROOT", raising=False)
    assert data_root("/scratch/someone/floodseg/data/sen1floods11") == Path("/scratch/someone/floodseg/data/sen1floods11")
