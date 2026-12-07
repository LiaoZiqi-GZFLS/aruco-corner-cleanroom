"""Committed assets must be path-free and keyed by dataset-relative names."""

import json
import re
from pathlib import Path

import pytest

from cr64.evaluate import dataset_root
from tools.sanitize_assets import ann_name, dataset_key

ROOT = Path(__file__).resolve().parents[1]
SETS = ("fa", "gplus_ho", "liu4k")
# A committed key may not leak a drive letter, a UNC path, a leading separator
# or a Windows separator.
_ABS = re.compile(r"^([A-Za-z]:|/|\\\\)|\\\\|:")


def test_dataset_keys():
    assert dataset_key("fa", "D:/x/data/raw/flyingarucov2/000000000089.jpg") == "000000000089.jpg"
    assert dataset_key("liu4k", "D:/x/data/raw/liu4k/liu4k_markers_1024/441.jpg") == "441.jpg"
    assert dataset_key("gplus_ho", "D:/x/data/raw/gplus_aruco/seq_00/00/0001.jpg") == "seq_00/00/0001.jpg"


def test_dataset_keys_windows_separators():
    """The frozen dets are recorded with whichever separator the producer used."""
    assert dataset_key("fa", "D:\\x\\data\\raw\\flyingarucov2\\000000000089.jpg") == "000000000089.jpg"
    assert dataset_key("liu4k", "D:\\x\\liu4k\\liu4k_markers_1024\\441.jpg") == "441.jpg"
    assert dataset_key("gplus_ho", "data\\raw\\gplus_aruco\\seq_00\\00\\0001.jpg") == "seq_00/00/0001.jpg"


def test_ann_names():
    assert ann_name("fa", "000000000089.jpg") == "000000000089.json"
    assert ann_name("gplus_ho", "seq_00/00/0001.jpg") == "00_0001.json"


def test_ann_names_flat_sets():
    assert ann_name("liu4k", "441.jpg") == "441.json"


def test_committed_assets_are_path_free():
    for set_name in SETS:
        dets = json.loads((ROOT / "assets/dets" / f"{set_name}.json")
                          .read_text(encoding="utf-8"))
        gt = json.loads((ROOT / "assets/gt" / f"{set_name}.json")
                        .read_text(encoding="utf-8"))
        assert dets, f"{set_name}: no frozen detections"
        keys = [rec["image"] for rec in dets]
        assert set(keys) == set(gt), f"{set_name}: dets/gt keys disagree"
        for key in keys:
            assert not _ABS.search(key), f"{set_name}: absolute key {key!r}"
            assert key == dataset_key(set_name, key), f"{set_name}: key {key!r} not canonical"


def test_dataset_root_precedence(tmp_path, monkeypatch):
    """Environment override wins over the config file; neither set is an error."""
    cfg = tmp_path / "datasets.yaml"
    cfg.write_text("fa: /cfg/fa\n", encoding="utf-8")
    monkeypatch.delenv("CR64_FA_ROOT", raising=False)
    assert dataset_root("fa", str(cfg)) == Path("/cfg/fa")
    monkeypatch.setenv("CR64_FA_ROOT", str(tmp_path / "env_fa"))
    assert dataset_root("fa", str(cfg)) == tmp_path / "env_fa"
    monkeypatch.delenv("CR64_FA_ROOT")
    with pytest.raises(SystemExit):
        dataset_root("gplus_ho", str(cfg))
