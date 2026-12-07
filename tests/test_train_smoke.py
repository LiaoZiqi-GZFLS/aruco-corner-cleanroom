import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def _tiny_cache(root: Path, n=8, seed=0):
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    np.save(root / "images.npy", rng.integers(0, 255, (n, 64, 64, 3), np.uint8))
    base = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], np.float32)
    np.save(root / "labels.npy", np.tile(base, (n, 1, 1)))


def test_train_smoke(tmp_path):
    _run_smoke(tmp_path)


def test_train_smoke_width_half(tmp_path):
    """--width reaches Cr64Net: a 0.5 run writes a narrower checkpoint."""
    import torch
    _run_smoke(tmp_path, "--width", "0.5")
    sd = torch.load(tmp_path / "run/best.pth", map_location="cpu")
    assert tuple(sd["stem.0.weight"].shape) == (12, 3, 3, 3)


def _run_smoke(tmp_path, *extra):
    tr, va = tmp_path / "tr", tmp_path / "va"
    _tiny_cache(tr)
    _tiny_cache(va, seed=1)
    out = tmp_path / "run"
    cmd = [sys.executable, "-m", "cr64.train",
           "--train-cache", str(tr), "--valid-cache", str(va),
           "--epochs", "1", "--batch-size", "4", "--workers", "0",
           "--limit", "8", "--out", str(out), *extra]
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1])
    assert (out / "best.pth").exists() and (out / "log.jsonl").exists()
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["epochs"] == 1 and config["limit"] == 8
