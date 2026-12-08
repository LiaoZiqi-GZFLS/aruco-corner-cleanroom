"""Smoke tests for the ``dacore.train`` entry point.

One epoch on a tiny synthetic cache is enough to prove the loop wires the
dataset, the summed-Gaussian target, the weighted MSE, the scheduler and the
checkpoint/log convention together. Each case runs the real CLI in a subprocess
so an ``argparse`` or ``__main__`` break cannot hide behind an import.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CORNERS = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], np.float32)


def _tiny_cache(root: Path, n=8, seed=0):
    """A cache in the reg64 layout: uint8 BGR crops + float32 [N,4,2] corners."""
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    np.save(root / "images.npy", rng.integers(0, 255, (n, 64, 64, 3), np.uint8))
    np.save(root / "labels.npy", np.tile(CORNERS, (n, 1, 1)))


def _run(tmp_path, out, *extra):
    tr, va = tmp_path / "tr", tmp_path / "va"
    if not (tr / "images.npy").exists():
        _tiny_cache(tr)
        _tiny_cache(va, seed=1)
    cmd = [sys.executable, "-m", "dacore.train",
           "--train-cache", str(tr), "--valid-cache", str(va),
           "--epochs", "1", "--batch-size", "4", "--workers", "0",
           "--limit", "8", "--out", str(out), *extra]
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1])


def _log(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_train_one_epoch_writes_best_last_config_and_log(tmp_path):
    out = tmp_path / "run"
    _run(tmp_path, out)
    for name in ("best.pth", "last.pth", "config.json", "log.jsonl"):
        assert (out / name).exists(), name
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["epochs"] == 1 and config["limit"] == 8
    assert config["batch_size"] == 4 and config["train_cache"].endswith("tr")
    recs = _log(out / "log.jsonl")
    assert len(recs) == 1
    rec = recs[0]
    assert rec["epoch"] == 1
    assert np.isfinite(rec["train_loss"]) and np.isfinite(rec["val_loss"])
    assert rec["train_loss"] > 0.0 and rec["val_loss"] > 0.0
    assert rec["lr"] == 1e-3
    assert isinstance(rec["time"], str) and rec["time"]
    # The one epoch is the best epoch, so best and last hold the same weights.
    best = torch.load(out / "best.pth", map_location="cpu")
    last = torch.load(out / "last.pth", map_location="cpu")
    assert best.keys() == last.keys() and best.keys()
    assert all(torch.equal(best[k], last[k]) for k in best)


def test_train_is_deterministic_across_runs(tmp_path):
    """Seeds pin torch/np init, the loader order and the augmentation stream.

    The comparison is tight but not bitwise on purpose: two *processes* can
    differ by a few float32 ulp (~1e-8 here) because the CPU convolution
    kernels' summation order follows buffer alignment, which the allocator
    varies per process. Unseed the init or the shuffle and the gap is orders
    of magnitude larger, so this still fails when seeding breaks.
    """
    _run(tmp_path, tmp_path / "a")
    _run(tmp_path, tmp_path / "b")
    a = _log(tmp_path / "a/log.jsonl")
    b = _log(tmp_path / "b/log.jsonl")
    assert len(a) == len(b) == 1
    for key in ("train_loss", "val_loss"):
        assert a[0][key] == pytest.approx(b[0][key], rel=1e-9, abs=1e-12)
    wa = torch.load(tmp_path / "a/best.pth", map_location="cpu")
    wb = torch.load(tmp_path / "b/best.pth", map_location="cpu")
    assert wa.keys() == wb.keys()
    assert all(torch.allclose(wa[k], wb[k], rtol=0.0, atol=1e-6) for k in wa)
