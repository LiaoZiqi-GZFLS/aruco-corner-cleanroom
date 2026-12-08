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


def _run(tmp_path, out, *extra, n=8, limit=8):
    tr, va = tmp_path / "tr", tmp_path / "va"
    if not (tr / "images.npy").exists():
        _tiny_cache(tr, n=n)
        _tiny_cache(va, n=n, seed=1)
    cmd = [sys.executable, "-m", "dacore.train",
           "--train-cache", str(tr), "--valid-cache", str(va),
           "--epochs", "1", "--batch-size", "4", "--workers", "0",
           "--limit", str(limit), "--out", str(out), *extra]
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


def test_resume_continues_at_the_next_epoch(tmp_path):
    """One epoch, then ``--resume --epochs 2``: epoch 2 runs, epoch 1 does not.

    This is the bounded-session contract of a ~1000-epoch run: the second
    process must pick up the optimizer, scheduler, selection and shuffle stream
    from ``state.pt`` instead of restarting the schedule.
    """
    out = tmp_path / "run"
    _run(tmp_path, out)
    first = _log(out / "log.jsonl")
    assert [r["epoch"] for r in first] == [1]
    assert first[0]["resumed_from"] == 0 and first[0]["amp"] is False
    assert (out / "state.pt").exists()

    _run(tmp_path, out, "--resume", "--epochs", "2")
    recs = _log(out / "log.jsonl")
    # Appended, not rewritten: epoch 1 appears exactly once, epoch 2 follows.
    assert [r["epoch"] for r in recs] == [1, 2]
    assert recs[1]["resumed_from"] == 1
    state = torch.load(out / "state.pt", map_location="cpu")
    for key in ("model", "optimizer", "scheduler", "epoch", "best",
                "best_epoch", "generator", "scaler"):
        assert key in state, key
    assert state["epoch"] == 2 and state["best_epoch"] >= 1
    assert state["scaler"] is None  # AMP off, so no scaler state to carry


def test_patience_1000_cannot_stop_a_1000_epoch_run(tmp_path):
    """``--patience 1000`` is the 22-hour run's "no early stop" switch.

    A resumed state can carry ``best_epoch == 0`` before the first selection, so
    the guard is checked at both ends: with ``best_epoch >= 1`` the earliest
    stop is epoch 1001, and an unset selection epoch never counts.
    """
    from dacore.train import should_early_stop

    for best_epoch in range(1, 1001):
        for epoch in range(best_epoch, 1001):
            assert not should_early_stop(epoch, best_epoch, 1000)
    assert not should_early_stop(1000, 0, 1000)
    # Still a real early stop for the ordinary recipe.
    assert should_early_stop(9, 1, 8) and not should_early_stop(8, 1, 8)
    # The CLI keeps both flags: a 2-epoch run at patience 1000 logs both epochs.
    out = tmp_path / "run"
    _run(tmp_path, out, "--patience", "1000", "--epochs", "2")
    assert [r["epoch"] for r in _log(out / "log.jsonl")] == [1, 2]


def test_amp_flag_is_logged_and_stays_fp32_without_cuda(tmp_path):
    """``--amp`` is a CUDA switch: where CUDA is absent the run stays fp32 and
    says so in ``config.json``/``log.jsonl`` rather than silently changing the
    dtype of the recipe."""
    if torch.cuda.is_available():
        pytest.skip("this host has CUDA; the fp32 fallback cannot be observed")
    out = tmp_path / "run"
    _run(tmp_path, out, "--amp")
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["amp"] is True and config["amp_effective"] is False
    recs = _log(out / "log.jsonl")
    assert len(recs) == 1 and recs[0]["amp"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="AMP is CUDA only")
def test_amp_run_saves_and_restores_the_scaler(tmp_path):
    """With CUDA, ``--amp`` turns autocast on, the scaler is checkpointed, and
    ``--resume --amp`` keeps it - so a split AMP run does not restart the loss
    scale from 65536 mid-schedule."""
    out = tmp_path / "run"
    _run(tmp_path, out, "--amp")
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["amp"] is True and config["amp_effective"] is True
    recs = _log(out / "log.jsonl")
    assert recs[0]["amp"] is True
    state = torch.load(out / "state.pt", map_location="cpu")
    assert state["amp"] is True
    assert state["scaler"] and "scale" in state["scaler"]

    _run(tmp_path, out, "--resume", "--amp", "--epochs", "2")
    recs = _log(out / "log.jsonl")
    assert [r["epoch"] for r in recs] == [1, 2]
    assert recs[1]["amp"] is True and recs[1]["resumed_from"] == 1


def test_reference_iteration_smoke_train(tmp_path):
    """``--reference-iteration --epochs 1 --limit 64`` runs and records the mode.

    With the targets precomputed at init this epoch is bounded by process
    startup and the 32 tiny batches, so a generous wall-clock ceiling still
    fails if the draw path regresses to a per-draw reconstruction.
    """
    import time

    out = tmp_path / "run"
    started = time.monotonic()
    _run(tmp_path, out, "--reference-iteration", "--epochs", "1",
         "--limit", "64", n=64, limit=64)
    elapsed = time.monotonic() - started
    assert elapsed < 120.0, elapsed
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["reference_iteration"] is True
    assert config["iteration"] == "reference" and config["limit"] == 64
    recs = _log(out / "log.jsonl")
    assert len(recs) == 1 and recs[0]["iteration"] == "reference"
    assert np.isfinite(recs[0]["train_loss"]) and np.isfinite(recs[0]["val_loss"])
    assert recs[0]["train_loss"] > 0.0 and recs[0]["val_loss"] > 0.0
    for name in ("best.pth", "last.pth", "state.pt"):
        assert (out / name).exists(), name


def test_reference_iteration_wires_augmented_valid_and_no_shuffle(tmp_path):
    """Reference mode: valid is augmented off seed+1, both loaders are sequential.

    ``--limit`` must also be spent on the pool before ``ceil(N/batch)``, so a
    limit of 10 at batch 4 gives 3 unique crops (12 draws), not 5 (20 draws).
    """
    from types import SimpleNamespace

    from dacore.data import DaCoreDataset, ReferenceDrawDataset
    from dacore.train import build_datasets, build_loaders

    tr, va = tmp_path / "tr", tmp_path / "va"
    _tiny_cache(tr, n=20)
    _tiny_cache(va, n=20, seed=1)
    args = SimpleNamespace(reference_iteration=True, train_cache=str(tr),
                           valid_cache=str(va), batch_size=4, seed=7,
                           limit=10, workers=0)
    train_ds, valid_ds = build_datasets(args)
    assert isinstance(train_ds, ReferenceDrawDataset)
    assert isinstance(valid_ds, ReferenceDrawDataset)
    assert train_ds.augment is True and valid_ds.augment is True
    assert train_ds.seed == 7 and valid_ds.seed == 8  # reference valid: seed+1
    assert train_ds.n == 10 and train_ds.length == 3 and len(train_ds) == 12
    assert valid_ds.length == 3 and len(valid_ds) == 12

    train_loader, valid_loader, _ = build_loaders(train_ds, valid_ds, args)
    for loader in (train_loader, valid_loader):
        assert isinstance(loader.sampler, torch.utils.data.SequentialSampler)
        assert loader.drop_last is False and loader.batch_size == 4
    assert len(train_loader) == 3  # every draw kept, drop_last=False
    assert list(train_loader.sampler) == list(range(12))
    # The draw order is the dataset's fixed one, not a fresh permutation.
    np.testing.assert_array_equal(train_ds.order,
                                  np.random.default_rng(7).permutation(10))

    args.reference_iteration = False
    train_ds, valid_ds = build_datasets(args)
    assert isinstance(train_ds, DaCoreDataset)
    assert isinstance(valid_ds, DaCoreDataset) and valid_ds.augment is False
    loader, _, _ = build_loaders(train_ds, valid_ds, args)
    assert isinstance(loader.sampler, torch.utils.data.RandomSampler)

