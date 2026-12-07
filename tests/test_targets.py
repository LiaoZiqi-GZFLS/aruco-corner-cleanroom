import numpy as np
import torch

from cr64.data import RegLumaDataset, crop_window, encode_targets, normalize_crop


def test_encode_targets_shapes_and_peak():
    c = np.array([[0.2, 0.3], [0.8, 0.25], [0.82, 0.75], [0.18, 0.78]], np.float32)
    hm, off, cells = encode_targets(c, 64)
    assert hm.shape == (4, 64, 64) and off.shape == (4, 2) and cells.shape == (4, 2)
    for k in range(4):
        assert hm[k].max() == 1.0
        assert 0.0 <= off[k, 0] < 1.0 and 0.0 <= off[k, 1] < 1.0
        assert cells[k, 0] == int(np.floor(c[k, 0] * 64))
        assert cells[k, 1] == int(np.floor(c[k, 1] * 64))


def test_normalize_minmax_and_255():
    img = np.array([[[10, 20, 30], [20, 30, 40]]], np.uint8)
    a = normalize_crop(img, "minmax")
    b = normalize_crop(img, "255")
    assert a.min() == 0.0 and a.max() == 1.0
    np.testing.assert_allclose(b, img / 255.0, atol=1e-6)


def test_dataset_item_from_cache(tmp_path):
    n, s = 3, 64
    imgs = np.random.default_rng(0).integers(0, 255, (n, s, s, 3), np.uint8)
    labs = np.tile(np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
                            np.float32), (n, 1, 1))
    np.save(tmp_path / "images.npy", imgs)
    np.save(tmp_path / "labels.npy", labs)
    ds = RegLumaDataset(tmp_path, input_size=64, norm="minmax")
    x, hm, off, cells = ds[0]
    assert x.shape == (3, 64, 64) and hm.shape == (4, 64, 64)
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
    assert torch.isfinite(hm).all()


def test_crop_window_expands_then_clamps():
    """DeepArUco-style expansion (+0.5 px round, then clamp inside the image)."""
    # dx = 0.2*20 + 0.5 = 4.5, dy = 0.2*40 + 0.5 = 8.5
    assert crop_window((10, 20, 30, 60), 0.2, 64, 64) == (5, 11, 34, 63)
    # Both sides run off the image: clamp to [0, w-1] x [0, h-1], never negative.
    assert crop_window((-5, -5, 5, 5), 0.2, 64, 64) == (0, 0, 7, 7)
    # Unknown image extent -> no far-edge clamp.
    assert crop_window((10, 20, 30, 60), 0.2, None, None) == (5, 11, 34, 68)


def test_augment_is_seeded_and_keeps_corners_inside(tmp_path):
    n, s = 4, 64
    rng = np.random.default_rng(1)
    imgs = rng.integers(0, 255, (n, s, s, 3), np.uint8)
    labs = np.tile(np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
                            np.float32), (n, 1, 1))
    np.save(tmp_path / "images.npy", imgs)
    np.save(tmp_path / "labels.npy", labs)

    def item(ds, i):
        x, hm, off, cells = ds[i]
        return x, hm, off, cells

    ds = RegLumaDataset(tmp_path, augment=True, seed=7)
    a, b = item(ds, 0), item(ds, 0)
    for u, v in zip(a, b):
        assert torch.equal(u, v), "same epoch must replay the same augmentation"
    same = RegLumaDataset(tmp_path, augment=True, seed=7)
    for u, v in zip(a, item(same, 0)):
        assert torch.equal(u, v), "seed must pin the augmentation stream"

    before = [item(ds, i)[0] for i in range(n)]
    ds.set_epoch(1)
    after = [item(ds, i)[0] for i in range(n)]
    assert any(not torch.equal(u, v) for u, v in zip(before, after)), \
        "a new epoch must draw a new augmentation stream"
    for x, hm, off, cells in (item(ds, i) for i in range(n)):
        assert x.shape == (3, s, s) and x.dtype == torch.float32
        assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
        assert torch.isfinite(hm).all() and hm.max() == 1.0
        assert int(cells.min()) >= 0 and int(cells.max()) <= s - 1
        assert float(off.min()) >= 0.0 and float(off.max()) < 1.0
