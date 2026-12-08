"""Focused tests for the da_core clean-room U-Net corner core (no training).

The package implements the published DeepArUco++ corner core from its paper
facts only: a 4-level U-Net regressing a single 64x64 heatmap, a summed-Gaussian
target with a weighted MSE, and a blob-based decoder with a 60-90 px area gate.
These tests pin the shapes, the target covariance, the loss formula, the decoder
geometry and the dataset contract; accuracy is a later task.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from dacore.data import DaCoreDataset, augment_geometry, augment_photometric
from dacore.decode import (_blob_params, _detect_blobs, heatmap_to_corners,
                           map_quad, order_corners)
from dacore.model import DaCoreUNet
from dacore.targets import corner_targets, weighted_mse

S = 64
# Corners sit exactly on pixel centers (10, 53) so each Gaussian peak is 1.0
# before the target's min-max; the four are far apart, so peaks stay separate.
PIXEL_CORNERS = np.array([[10, 10], [53, 10], [53, 53], [10, 53]],
                         np.float32) / (S - 1)
OFF_GRID_CORNERS = np.array([[0.25, 0.2], [0.75, 0.3],
                             [0.7, 0.75], [0.2, 0.8]], np.float32)


def _gaussians(corners, size=S, sigma2=10.0):
    """Raw (unnormalised) sum of the four corner Gaussians, as float32 [S,S]."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    acc = np.zeros((size, size), np.float32)
    for cx, cy in np.asarray(corners, np.float32) * (size - 1):
        acc += np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma2))
    return acc


# ---------------------------------------------------------------- model


def test_model_output_shape_range_and_budget():
    net = DaCoreUNet().eval()
    with torch.no_grad():
        y = net(torch.zeros(2, 3, S, S))
    assert y.shape == (2, 1, S, S)
    assert 0.0 <= float(y.min()) and float(y.max()) <= 1.0
    n = sum(p.numel() for p in net.parameters())
    assert 400_000 < n < 700_000, n


def test_model_is_unet_with_four_levels_and_no_norm_layers():
    net = DaCoreUNet()
    mods = list(net.modules())
    assert sum(isinstance(m, nn.MaxPool2d) for m in mods) == 4
    ups = [m for m in mods if isinstance(m, nn.ConvTranspose2d)]
    assert len(ups) == 4
    assert all(m.stride == (2, 2) and m.kernel_size == (3, 3) for m in ups)
    # 8/16/32/64 encoders with a 128-channel bottleneck, as published.
    convs = [m for m in mods if isinstance(m, nn.Conv2d)]
    assert any(m.in_channels == 128 and m.out_channels == 128 for m in convs)
    assert any(m.in_channels == 3 and m.out_channels == 8 for m in convs)
    assert any(m.out_channels == 1 and m.kernel_size == (3, 3) for m in convs)
    # The paper's default is no BatchNorm, and we must not smuggle one in.
    norm = (nn.BatchNorm1d, nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm,
            nn.LayerNorm, nn.LocalResponseNorm)
    assert not any(isinstance(m, norm) for m in mods)


# ---------------------------------------------------------------- targets


def test_target_has_four_gaussian_peaks_and_normalized_extremes():
    t = corner_targets(PIXEL_CORNERS)
    assert t.shape == (1, S, S) and t.dtype == torch.float32
    assert float(t.max()) == pytest.approx(1.0, abs=1e-6)
    assert float(t.min()) == pytest.approx(0.0, abs=1e-6)
    a = t[0].numpy()
    peaks = []
    for y in range(1, S - 1):
        for x in range(1, S - 1):
            v = a[y, x]
            if v >= 0.5 and v == a[y - 1:y + 2, x - 1:x + 2].max():
                peaks.append((x, y))
    px = np.round(PIXEL_CORNERS * (S - 1)).astype(int)
    assert len(peaks) == 4
    assert {(int(x), int(y)) for x, y in px} == set(peaks)


def test_target_gaussian_covariance_is_ten_identity():
    """Value at 3 px off a peak pins exp(-9/20): covariance 10*I, i.e. std 3.16."""
    t = corner_targets(PIXEL_CORNERS)[0].numpy()
    ratio = t[10, 13] / t[10, 10]
    assert ratio == pytest.approx(float(np.exp(-9.0 / 20.0)), rel=1e-4)


def test_weighted_mse_formula_and_optimum():
    t = corner_targets(PIXEL_CORNERS)
    zeros = torch.zeros_like(t)
    # Pins the published weighting: mean((t - p)^2 * (9*t + 1)).
    assert float(weighted_mse(t, zeros)) == pytest.approx(
        float((t * t * (9.0 * t + 1.0)).mean()), rel=1e-6)
    assert float(weighted_mse(t, t)) == pytest.approx(0.0, abs=1e-12)
    assert float(weighted_mse(t, t)) < float(weighted_mse(t, zeros))
    shifted = torch.roll(t, shifts=4, dims=2)
    assert float(weighted_mse(t, shifted)) > float(weighted_mse(t, t))
    assert torch.isfinite(weighted_mse(t, torch.rand_like(t)))


@pytest.mark.parametrize("bad", [np.zeros((3, 2), np.float32),
                                 np.zeros((4, 3), np.float32),
                                 np.zeros((5, 2), np.float32),
                                 np.zeros(8, np.float32),
                                 np.zeros((1, 4, 2), np.float32)])
def test_corner_targets_rejects_anything_but_four_by_two(bad):
    """A silent reshape would fabricate corners; the guard must refuse instead."""
    with pytest.raises(ValueError, match=r"\(4, 2\)"):
        corner_targets(bad)


# ---------------------------------------------------------------- decode


def test_blob_params_keep_opencv_defaults_except_colour_and_area():
    """The published demo only sets blobColor + the 60-90 area band."""
    params = _blob_params()
    default = cv2.SimpleBlobDetector_Params()
    assert params.filterByColor is True and params.blobColor == 0
    assert params.filterByArea is True
    assert (params.minArea, params.maxArea) == (60.0, 90.0)
    untouched = ("filterByCircularity", "minCircularity", "maxCircularity",
                 "filterByConvexity", "minConvexity", "maxConvexity",
                 "filterByInertia", "minInertiaRatio", "maxInertiaRatio",
                 "minThreshold", "maxThreshold", "thresholdStep",
                 "minRepeatability", "minDistBetweenBlobs")
    for field in untouched:
        assert getattr(params, field) == getattr(default, field), field


def test_synthetic_four_blobs_decode_within_two_pixels_and_ordered():
    hm = _gaussians(OFF_GRID_CORNERS)
    q = heatmap_to_corners(hm[None])
    assert q is not None and q.shape == (4, 2) and q.dtype == np.float32
    assert np.all(q >= 0.0) and np.all(q <= 1.0)
    expected = order_corners(OFF_GRID_CORNERS)
    np.testing.assert_allclose(q, expected, atol=2.0 / (S - 1), rtol=0.0)
    # Each decoded corner is within 2 px of some ground-truth corner.
    d = np.linalg.norm((q[:, None, :] - OFF_GRID_CORNERS[None, :, :]) * (S - 1),
                       axis=-1)
    assert float(d.min(axis=1).max()) <= 2.0


def test_top4_mass_ranking_drops_a_weak_fifth_blob():
    """Five detected blobs: the low-mass one is dropped, the strong four kept."""
    strong = np.array([[8, 8], [54, 8], [54, 54], [8, 54]], np.float32) / (S - 1)
    weak = np.array([[31, 31]], np.float32) / (S - 1)
    hm = _gaussians(strong) + 0.6 * _gaussians(weak)
    # Show the ranking is really exercised: the detector sees five blobs here,
    # all inside the published area band (else this test would pass trivially).
    norm = (hm - hm.min()) / (hm.max() - hm.min())
    inverted = np.clip(np.rint(255.0 * (1.0 - norm)), 0, 255).astype(np.uint8)
    assert len(_detect_blobs(inverted)) == 5
    q = heatmap_to_corners(hm[None])
    assert q is not None
    np.testing.assert_allclose(q, order_corners(strong), atol=2.0 / (S - 1),
                               rtol=0.0)
    # The weak peak never survives as a corner.
    d_weak = np.linalg.norm((q - weak[0]) * (S - 1), axis=1)
    assert float(d_weak.min()) > 10.0


def test_decode_accepts_batched_and_plain_maps():
    hm = _gaussians(OFF_GRID_CORNERS)
    a = heatmap_to_corners(hm)
    b = heatmap_to_corners(torch.from_numpy(hm)[None])
    assert a is not None and b is not None
    np.testing.assert_array_equal(a, b)


def test_decode_returns_none_with_fewer_than_four_blobs():
    three = _gaussians(OFF_GRID_CORNERS[:3])
    assert heatmap_to_corners(three) is None
    # A flat map has no blob at all; the decoder must not fabricate corners.
    assert heatmap_to_corners(np.zeros((S, S), np.float32)) is None
    assert heatmap_to_corners(np.full((S, S), 0.5, np.float32)) is None
    # Non-finite input is rejected rather than turned into garbage blobs.
    assert heatmap_to_corners(np.full((S, S), np.nan, np.float32)) is None


def test_order_corners_starts_top_most_then_clockwise():
    q = np.array([[0.8, 0.8], [0.2, 0.2], [0.8, 0.15], [0.2, 0.8]], np.float32)
    expected = np.array([[0.8, 0.15], [0.8, 0.8], [0.2, 0.8], [0.2, 0.2]],
                        np.float32)
    np.testing.assert_allclose(order_corners(q), expected)
    np.testing.assert_allclose(order_corners(order_corners(q)), expected)


def test_map_quad_uses_pixel_center_shift():
    rect = (10, 20, 40, 30)  # x, y, w, h
    q = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    np.testing.assert_allclose(map_quad(rect, q), np.array(
        [[9.5, 19.5], [49.5, 19.5], [49.5, 49.5], [9.5, 49.5]], np.float32))


# ---------------------------------------------------------------- dataset


def _write_cache(tmp_path, imgs, labs):
    np.save(tmp_path / "images.npy", imgs)
    np.save(tmp_path / "labels.npy", labs)


def _square_labels(n):
    return np.tile(np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
                            np.float32), (n, 1, 1))


def test_dataset_item_shapes_and_per_crop_minmax(tmp_path):
    n = 4
    imgs = np.random.default_rng(0).integers(0, 255, (n, S, S, 3), np.uint8)
    imgs[1] = 17  # truly constant crop: min-max must fall back, not divide by 0
    imgs[2] = 9
    imgs[2, 5, 7, 2] = 200  # non-constant crop with the narrow range 9..200
    _write_cache(tmp_path, imgs, _square_labels(n))
    ds = DaCoreDataset(tmp_path)
    x, y = ds[0]
    assert x.shape == (3, S, S) and x.dtype == torch.float32
    assert y.shape == (1, S, S) and y.dtype == torch.float32
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert float(y.max()) == pytest.approx(1.0, abs=1e-6)
    # Per-crop min-max, not a global scale: crop 2 only spans 9..200.
    x2, _ = ds[2]
    assert float(x2.min()) == pytest.approx(0.0, abs=1e-6)
    assert float(x2.max()) == pytest.approx(1.0, abs=1e-6)
    assert torch.isfinite(x2).all()
    # A truly constant crop cannot be rescaled: the floor yields a finite
    # all-zero tensor instead of NaN/inf.
    x1, _ = ds[1]
    assert torch.isfinite(x1).all()
    assert float(x1.abs().max()) == 0.0


def test_dataset_augmentation_is_seeded_and_epoch_dependent(tmp_path):
    n = 4
    imgs = np.random.default_rng(1).integers(0, 255, (n, S, S, 3), np.uint8)
    _write_cache(tmp_path, imgs, _square_labels(n))

    ds = DaCoreDataset(tmp_path, augment=True, seed=7)
    a, b = ds[0], ds[0]
    for u, v in zip(a, b):
        assert torch.equal(u, v), "one epoch must replay identically"
    same = DaCoreDataset(tmp_path, augment=True, seed=7)
    for u, v in zip(a, same[0]):
        assert torch.equal(u, v), "the seed must pin the stream"
    before = [ds[i][0] for i in range(n)]
    ds.set_epoch(1)
    after = [ds[i][0] for i in range(n)]
    assert any(not torch.equal(u, v) for u, v in zip(before, after))
    for x, y in (ds[i] for i in range(n)):
        assert x.shape == (3, S, S) and y.shape == (1, S, S)
        assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
        assert float(y.max()) == pytest.approx(1.0, abs=1e-6)


def test_geometry_augmentation_keeps_corners_on_their_markers():
    """Rotation/flip must move image and corners together for every draw."""
    corners = np.array([[13, 13], [50, 13], [50, 50], [13, 50]],
                       np.float32) / (S - 1)
    base = np.full((S, S, 3), 20, np.uint8)
    for x, y in np.round(corners * (S - 1)).astype(int):
        base[y - 2:y + 3, x - 2:x + 3] = 255
    for seed in range(40):
        img, moved = augment_geometry(base.copy(), corners.copy(),
                                      np.random.default_rng(seed))
        moved_px = np.round(moved * (S - 1)).astype(int)
        assert len({tuple(p) for p in moved_px}) == 4
        for x, y in moved_px:
            assert (img[y - 2:y + 3, x - 2:x + 3] == 255).all()
        # Exactly the four moved 5x5 blocks are bright; nothing smears.
        assert int((img == 255).all(axis=2).sum()) == 4 * 25
        assert int((img == 20).all(axis=2).sum()) == S * S - 4 * 25


def test_photometric_augmentation_keeps_shape_and_dtype():
    img = np.random.default_rng(2).integers(0, 255, (S, S, 3), np.uint8)
    for seed in range(10):
        out = augment_photometric(img.copy(), np.random.default_rng(seed))
        assert out.shape == img.shape and out.dtype == np.uint8


REAL_CACHE = Path(__file__).resolve().parents[1] / "cache/reg64/valid"


@pytest.mark.skipif(not (REAL_CACHE / "images.npy").exists(),
                    reason="reg64 valid cache not present")
def test_dataset_reads_real_cache():
    ds = DaCoreDataset(REAL_CACHE, limit=2)
    assert len(ds) == 2
    x, y = ds[0]
    assert x.shape == (3, S, S) and y.shape == (1, S, S)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
