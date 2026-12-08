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

from dacore.data import (DaCoreDataset, ReferenceDrawDataset, augment_geometry,
                         augment_photometric)
from dacore.decode import (_blob_params, _detect_blobs, heatmap_to_corners,
                           map_quad, order_corners)
from dacore.model import DaCoreUNet
from dacore.shadows import (ShadowCache, _radial_falloff, augment_shadow,
                            circular, gradient, lines, perlin, shadow_pattern)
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


def test_every_upsample_conv_is_followed_by_a_relu():
    """``unet_upsample`` declares ``activation='relu'`` on the transposed conv.

    The ReLU must sit between the upsample and the skip concat (the reference
    chain is upsample -> ReLU -> concat), it must be a real ReLU, and - because
    it carries no parameters - the ``upN.weight`` keys must not move, or every
    checkpoint from before the fix would stop loading.
    """
    net = DaCoreUNet().eval()
    assert sum(p.numel() for p in net.parameters()) == 540_281
    sd = net.state_dict()
    for name in ("up4", "up3", "up2", "up1"):
        assert f"{name}.weight" in sd and f"{name}.bias" in sd, name

    trace = []
    captured = {}
    handles = [
        m.register_forward_hook(
            lambda mod, inp, out, n=name: trace.append(n))
        for name, m in net.named_modules()
        if isinstance(m, (nn.ConvTranspose2d, nn.ReLU))]
    handles.append(net.dec4.register_forward_pre_hook(
        lambda mod, inp: captured.setdefault("dec4", inp[0].detach().clone())))
    try:
        with torch.no_grad():
            net(torch.zeros(1, 3, S, S))
    finally:
        for h in handles:
            h.remove()
    for level in (4, 3, 2, 1):
        i = trace.index(f"up{level}")
        assert trace[i + 1] == f"relu{level}", trace[i:i + 3]

    # A real ReLU, not some other activation wearing the name.
    t = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    for level in (4, 3, 2, 1):
        act = getattr(net, f"relu{level}")
        assert isinstance(act, nn.ReLU)
        assert torch.equal(act(t), torch.clamp(t, min=0.0))

    # The concat into dec4 receives the *activated* upsample: 128 channels,
    # the first 64 (c4) all non-negative.
    cat = captured["dec4"]
    assert cat.shape[1] == 128
    assert float(cat[:, :64].min()) >= 0.0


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


# ---------------------------------------------------------------- shadows

SHADOW_COMPONENTS = {"gradient": gradient, "lines": lines,
                     "circular": circular, "perlin": perlin}


@pytest.mark.parametrize("name", sorted(SHADOW_COMPONENTS))
def test_shadow_components_are_finite_and_minmax_normalized(name):
    """Each plane is a real field: finite, spanning [0,1], never a flat plate."""
    fn = SHADOW_COMPONENTS[name]
    for seed in range(8):
        p = fn(S, S, np.random.default_rng(seed))
        assert p.shape == (S, S) and p.dtype == np.float32
        assert np.isfinite(p).all()
        assert float(p.min()) == pytest.approx(0.0, abs=1e-6)
        assert float(p.max()) == pytest.approx(1.0, abs=1e-6)
        assert np.unique(p).size > 4, "a constant plane cannot cast a shadow"


def test_shadow_components_depend_on_the_rng():
    for name, fn in SHADOW_COMPONENTS.items():
        a = fn(S, S, np.random.default_rng(0))
        b = fn(S, S, np.random.default_rng(1))
        assert not np.array_equal(a, b), name


@pytest.mark.parametrize("w,h", [(64, 48), (37, 64), (100, 40), (5, 5)])
def test_shadow_components_respect_a_non_square_crop(w, h):
    """The tile is ``2*max(w,h)``; the returned plane is exactly the crop."""
    for name, fn in SHADOW_COMPONENTS.items():
        p = fn(w, h, np.random.default_rng(2))
        assert p.shape == (h, w), name
        assert p.dtype == np.float32, name
        assert np.isfinite(p).all(), name
        assert float(p.min()) == pytest.approx(0.0, abs=1e-6), name
        assert float(p.max()) == pytest.approx(1.0, abs=1e-6), name


def test_perlin_equals_a_direct_seeded_library_call():
    """``perlin`` is the library recipe, not a look-alike: same rng, same plane.

    The tile and period counts below are the reference arithmetic, written out
    here so a change to the module's lcm/gcd path cannot hide behind its own
    helper.
    """
    from math import gcd, lcm

    from perlin_numpy import generate_fractal_noise_2d

    octaves = 4
    factor = 2 ** (octaves - 1)
    t_w, t_h = lcm(S, factor), lcm(S, factor)
    g = gcd(t_w, t_h)
    pic = generate_fractal_noise_2d((t_h, t_w), (t_h // g, t_w // g), octaves,
                                    rng=np.random.default_rng(5))
    pic = pic[:S, :S]
    ref = (pic - pic.min()) / (pic.max() - pic.min())
    got = perlin(S, S, np.random.default_rng(5))
    assert got.shape == (S, S) and got.dtype == np.float32
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref.astype(np.float32), rtol=0, atol=1e-6)


def test_perlin_crops_odd_and_non_square_tiles_back_to_the_crop():
    """A crop side the library cannot tile (not a multiple of 2**(octaves-1))
    still returns exactly that crop, normalized, with the rng consumed once."""
    for w, h in ((65, 65), (100, 40), (37, 64)):
        p = perlin(w, h, np.random.default_rng(3))
        assert p.shape == (h, w) and p.dtype == np.float32
        assert np.isfinite(p).all()
        assert float(p.min()) == pytest.approx(0.0, abs=1e-6)
        assert float(p.max()) == pytest.approx(1.0, abs=1e-6)
        assert np.unique(p).size > 4


def test_circular_falloff_is_linear_at_half_radius():
    """The published cone is ``1 - d/r``. A squared cone would read 0.75 here."""
    r = 20.0
    f = _radial_falloff(S, S, 32, 32, r)
    assert f.shape == (S, S) and f.dtype == np.float32
    assert float(f[32, 32]) == pytest.approx(1.0, abs=1e-6)  # centre
    assert float(f[32, 42]) == pytest.approx(0.5, abs=1e-6)  # d = r/2
    assert float(f[32, 47]) == pytest.approx(0.25, abs=1e-6)  # d = 3r/4
    assert float(f[32, 52]) == pytest.approx(0.0, abs=1e-6)  # d = r
    assert float(f[32, 60]) == 0.0  # beyond the disc
    # Symmetry and exact linearity on one side of the centre (the peak itself is
    # a kink: the profile is |x - cx|, linear per side).
    np.testing.assert_allclose(f[32, 22:32], f[32, 33:43][::-1], atol=1e-6)
    steps = np.diff(f[32, 32:53])
    assert np.allclose(steps, -0.05, atol=1e-6)


def test_circular_plane_stays_linear_through_its_peak():
    """After min-max, a row through the centre is still an affine function of x."""
    p = circular(S, S, np.random.default_rng(0))
    cy, cx = np.unravel_index(int(np.argmax(p)), p.shape)
    assert float(p[cy, cx]) == pytest.approx(1.0, abs=1e-6)
    row = p[cy].astype(np.float64)
    # Each side of the peak is linear (the peak is a |x - cx| kink, not a bend),
    # and the clip at 0 is a knee outside the lit run. A squared cone fails.
    for side in (row[:cx + 1], row[cx:]):
        lit = side[side > 0]
        assert lit.size >= 2
        assert float(np.abs(np.diff(lit, 2)).max()) < 1e-4
    # And the profile actually falls off from the peak.
    assert float(row[cx - 1] if cx else row[cx + 1]) < 1.0


def test_gradient_is_an_affine_ramp_on_the_crop():
    """Centre-cropped rotation of a linear ramp is still affine in (x, y)."""
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float32)
    a = np.stack([xs.ravel(), ys.ravel(), np.ones(S * S, np.float32)], axis=1)
    for seed in range(6):
        g = gradient(S, S, np.random.default_rng(seed))
        assert g.shape == (S, S) and g.dtype == np.float32
        assert float(g.min()) == pytest.approx(0.0, abs=1e-6)
        assert float(g.max()) == pytest.approx(1.0, abs=1e-6)
        coef, *_ = np.linalg.lstsq(a, g.ravel(), rcond=None)
        resid = np.abs(a @ coef - g.ravel()).max()
        assert float(resid) < 1e-3
        # The ramp spans half of the 2*max tile, so its slope is ~1/S per px.
        slope = float(np.hypot(coef[0], coef[1]))
        assert 0.005 < slope < 0.03, slope
        # A ramp has no flat plateaus; the banded component below does.
        assert not np.any(np.abs(np.diff(g, axis=1)) < 1e-7)


def test_lines_is_a_banded_plane_not_a_ramp():
    """Three rotated paint/skip passes leave flat plateaus and non-affine edges."""
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float32)
    a = np.stack([xs.ravel(), ys.ravel(), np.ones(S * S, np.float32)], axis=1)
    for seed in range(4):
        l = lines(S, S, np.random.default_rng(seed))
        assert l.shape == (S, S) and l.dtype == np.float32
        assert float(l.min()) == pytest.approx(0.0, abs=1e-6)
        assert float(l.max()) == pytest.approx(1.0, abs=1e-6)
        interior = l[1:-1, 1:-1]
        local = np.zeros(interior.shape, np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                local = np.maximum(local, np.abs(interior - l[1 + dy:S - 1 + dy,
                                                               1 + dx:S - 1 + dx]))
        # Band interiors are exactly constant; the rotation/perspective only
        # touches their edges, so a healthy share of the crop stays flat.
        assert float((local < 1e-6).mean()) > 0.1
        # The bands are not an affine plane (the ramp above is).
        coef, *_ = np.linalg.lstsq(a, l.ravel(), rcond=None)
        assert float(np.abs(a @ coef - l.ravel()).max()) > 0.05


def test_shadow_components_replay_exactly_from_their_seed():
    for name, fn in SHADOW_COMPONENTS.items():
        a = fn(S, S, np.random.default_rng(13))
        b = fn(S, S, np.random.default_rng(13))
        np.testing.assert_array_equal(a, b, err_msg=name)


class _ScriptedPNum:
    """An rng whose first scalar ``integers`` call returns a fixed ``p_num``.

    Everything after that delegates to a real ``Generator``, so the generated
    plane is still a real shadow plane; only the cache lookup is scripted.
    """

    def __init__(self, rng, p_num):
        self._rng = rng
        self._p_num = int(p_num)
        self._used = False

    def integers(self, low, high=None, size=None, **kwargs):
        if not self._used and size is None:
            self._used = True
            return np.int64(self._p_num)
        if size is None:
            return self._rng.integers(low, high, **kwargs)
        return self._rng.integers(low, high, size=size, **kwargs)

    def __getattr__(self, name):
        return getattr(self._rng, name)


def test_shadow_cache_grows_by_one_per_miss_and_reuses_the_index():
    """``p_num > len`` appends and returns the new plane; otherwise ``cache[p_num-1]``."""
    cache = ShadowCache(S)
    assert len(cache) == 0 and cache.hits == 0 and cache.misses == 0

    a = cache.get(_ScriptedPNum(np.random.default_rng(0), 7))
    assert len(cache) == 1 and cache.misses == 1 and a is cache[0]

    # p_num 2 exceeds the one existing plane -> grow instead of indexing.
    b = cache.get(_ScriptedPNum(np.random.default_rng(1), 2))
    assert len(cache) == 2 and cache.misses == 2 and b is cache[1]
    assert not np.array_equal(a, b)

    # p_num 1 and 2 now fit: pure reuse, cache length unchanged.
    c = cache.get(_ScriptedPNum(np.random.default_rng(2), 1))
    d = cache.get(_ScriptedPNum(np.random.default_rng(3), 2))
    assert len(cache) == 2 and cache.hits == 2 and cache.misses == 2
    assert c is cache[0] and d is cache[1]
    for p in (a, b):
        assert p.shape == (S, S) and p.dtype == np.float32
        assert 0.0 <= float(p.min()) and float(p.max()) <= 2.0


def test_shadow_cache_grows_monotonically_and_returns_cached_planes():
    cache = ShadowCache(S)
    rng = np.random.default_rng(4)
    lengths, seen = [], []
    for _ in range(120):
        seen.append(cache.get(rng))
        lengths.append(len(cache))
    assert lengths == sorted(lengths)
    assert 1 <= lengths[-1] <= 120
    assert cache.hits + cache.misses == 120 and cache.misses == len(cache)
    ids = {id(p) for p in cache.patterns}
    assert all(id(p) in ids for p in seen), "a draw used a plane outside the cache"


def test_augment_shadow_reads_the_cache_only_when_the_05_passes():
    """The 0.5 decision is separate: a skipped draw must not grow or hit the cache."""
    img = np.full((S, S, 3), 0.6, np.float32)
    cache = ShadowCache(S)
    applied = 0
    for seed in range(60):
        out = augment_shadow(img, np.random.default_rng(seed), cache)
        assert out.shape == img.shape and 0.0 <= float(out.min()) <= float(out.max()) <= 1.0
        if not np.array_equal(out, img):
            applied += 1
    assert applied > 0
    assert cache.hits + cache.misses == applied
    assert cache.misses == len(cache) > 0


def test_shadow_pattern_rescales_into_the_uniform_zero_two_band():
    """gradient x optional lines/perlin/circular, then [gmin,gmax] from U(0,2)^2."""
    seen = []
    for seed in range(16):
        p = shadow_pattern(S, S, np.random.default_rng(seed))
        assert p.shape == (S, S) and p.dtype == np.float32
        assert np.isfinite(p).all()
        assert 0.0 <= float(p.min()) and float(p.max()) <= 2.0
        assert float(p.max()) - float(p.min()) > 1e-3
        seen.append(p)
    assert any(not np.array_equal(seen[0], p) for p in seen[1:])
    # The paper's factor reaches 2, so a shadow may brighten: clamp at 1 would
    # silently delete half the published range.
    assert max(float(p.max()) for p in seen) > 1.0


def test_augment_shadow_is_a_capped_multiply_half_the_time():
    img = np.full((S, S, 3), 0.8, np.float32)
    bright = np.full((S, S), 2.0, np.float32)  # 0.8 * 2 -> clipped to 1
    applied = skipped = 0
    for seed in range(20):
        out = augment_shadow(img, np.random.default_rng(seed), bright)
        assert out.shape == img.shape and out.dtype == np.float32
        assert np.isfinite(out).all()
        assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
        if np.array_equal(out, img):
            skipped += 1
        else:
            applied += 1
            np.testing.assert_allclose(out, 1.0, atol=1e-6)
    assert applied > 0 and skipped > 0


def test_augment_shadow_draws_its_own_pattern_and_replays_from_the_seed():
    img = np.linspace(0.0, 1.0, S * S * 3, dtype=np.float32).reshape(S, S, 3)
    a = augment_shadow(img, np.random.default_rng(4))
    b = augment_shadow(img, np.random.default_rng(4))
    np.testing.assert_array_equal(a, b)
    assert a.shape == img.shape and a.dtype == np.float32
    assert 0.0 <= float(a.min()) and float(a.max()) <= 1.0


def test_augment_shadow_with_a_unit_pattern_changes_nothing():
    """Pins the helper itself: any difference a draw shows is the pattern."""
    img = np.linspace(0.0, 1.0, S * S * 3, dtype=np.float32).reshape(S, S, 3)
    unit = np.ones((S, S), np.float32)
    for seed in range(10):
        np.testing.assert_array_equal(
            augment_shadow(img, np.random.default_rng(seed), unit), img)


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


MARKER_CORNERS = np.array([[13, 13], [50, 13], [50, 50], [13, 50]],
                          np.float32) / (S - 1)


def _marker_cache(tmp_path, n):
    """Crop cache whose only content is a bright 5x5 block on each corner."""
    imgs = np.full((n, S, S, 3), 20, np.uint8)
    px = np.round(MARKER_CORNERS * (S - 1)).astype(int)
    for k in range(n):
        for x, y in px:
            imgs[k, y - 2:y + 3, x - 2:x + 3] = 255
    _write_cache(tmp_path, imgs, np.tile(MARKER_CORNERS, (n, 1, 1)))


def _peaks(heat):
    """All 3x3 local maxima of a target map that reach 0.5, as (x, y) pixels."""
    out = []
    for y in range(1, S - 1):
        for x in range(1, S - 1):
            v = heat[y, x]
            if v >= 0.5 and v == heat[y - 1:y + 2, x - 1:x + 2].max():
                out.append((x, y))
    return out


def _geometry_variants(corners):
    """The 4 quarter-turns x 4 independent H/V flips, as corner arrays."""
    out = []
    for k in range(4):
        c = np.asarray(corners, np.float32).copy()
        for _ in range(k):
            c = np.stack([1.0 - c[:, 1], c[:, 0]], axis=1).astype(np.float32)
        for flip_h in (False, True):
            for flip_v in (False, True):
                d = c.copy()
                if flip_h:
                    d[:, 0] = 1.0 - d[:, 0]
                if flip_v:
                    d[:, 1] = 1.0 - d[:, 1]
                out.append(d)
    return out


def test_dataset_paper_augmentation_puts_target_peaks_on_bright_markers(tmp_path):
    """Order is min-max, then geometry, then the 50% shadow multiply.

    Because the crop is already normalized when the shadow lands, the background
    stays exactly 0 under any multiply, so the only non-zero input pixels are the
    four moved markers and the target peaks must sit on them. A photometric step
    (blur or noise) would smear or lift that background and fail both halves.
    """
    n = 4
    _marker_cache(tmp_path, n)
    ds = DaCoreDataset(tmp_path, augment=True, seed=5)
    pset_variants = [{tuple(int(c) for c in p)
                      for p in np.round(v * (S - 1)).astype(int)}
                     for v in _geometry_variants(MARKER_CORNERS)]
    for epoch in range(4):
        ds.set_epoch(epoch)
        for i in range(n):
            x, y = ds[i]
            xv = x.numpy()
            assert np.isfinite(xv).all()
            assert 0.0 <= float(xv.min()) and float(xv.max()) <= 1.0
            peaks = _peaks(y[0].numpy())
            assert len(peaks) == 4, peaks
            # The target follows the moved corners, never the source ones.
            assert set(peaks) in pset_variants, (epoch, i, peaks)
            mask = np.zeros((S, S), bool)
            for px, py in peaks:
                mask[py - 2:py + 3, px - 2:px + 3] = True
            assert np.all(xv[:, ~mask] == 0.0), "the shadow painted background"
            assert float(xv[:, mask].sum()) > 0.0


def test_dataset_shadow_splits_a_binary_crop_into_intermediate_values(tmp_path):
    """A marker crop min-maxes to exactly {0,1}; only the shadow can split that."""
    n = 4
    _marker_cache(tmp_path, n)
    ds = DaCoreDataset(tmp_path, augment=True, seed=11)
    interior = 0
    for epoch in range(4):
        ds.set_epoch(epoch)
        for i in range(n):
            xv = ds[i][0].numpy()
            assert np.isfinite(xv).all()
            assert 0.0 <= float(xv.min()) and float(xv.max()) <= 1.0
            if ((xv > 1e-6) & (xv < 1.0 - 1e-6)).any():
                interior += 1
    assert interior > 0, "no draw ever received a multiplicative shadow"


def test_dataset_shadow_pool_is_seeded_sized_and_absent_for_validation(tmp_path):
    _marker_cache(tmp_path, 2)
    a = DaCoreDataset(tmp_path, augment=True, seed=3)
    b = DaCoreDataset(tmp_path, augment=True, seed=3)
    assert a.shadows.shape == (512, S, S) and a.shadows.dtype == np.float32
    np.testing.assert_array_equal(a.shadows, b.shadows)
    assert np.isfinite(a.shadows).all()
    assert 0.0 <= float(a.shadows.min()) and float(a.shadows.max()) <= 2.0
    assert DaCoreDataset(tmp_path).shadows is None


REAL_CACHE = Path(__file__).resolve().parents[1] / "cache/reg64/valid"


@pytest.mark.skipif(not (REAL_CACHE / "images.npy").exists(),
                    reason="reg64 valid cache not present")
def test_dataset_reads_real_cache():
    ds = DaCoreDataset(REAL_CACHE, limit=2)
    assert len(ds) == 2
    x, y = ds[0]
    assert x.shape == (3, S, S) and y.shape == (1, S, S)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()


# ------------------------------------------------- reference draw schedule


def _index_cache(tmp_path, n):
    """Crop ``i`` carries one bright pixel at (row i%8, col i//8).

    After min-max the pixel is exactly 1.0 and everything else 0, so a draw's
    source crop is readable from the tensor without trusting the dataset's own
    bookkeeping: ``i == col * 8 + row``.
    """
    imgs = np.zeros((n, S, S, 3), np.uint8)
    for i in range(n):
        imgs[i, i % 8, i // 8] = 255
    _write_cache(tmp_path, imgs, _square_labels(n))


def _crop_id(x):
    row, col = np.unravel_index(int(x.numpy()[0].argmax()), (S, S))
    return int(col) * 8 + int(row)


def test_reference_draw_lengths_follow_ceil_n_over_batch(tmp_path):
    """L = ceil(N/B) unique crops, len = L*B draws, order a seeded permutation.

    The published numbers fall out of the same arithmetic: 103,850/32 -> 3,245
    unique crops and 103,840 draws; 25,850/32 -> 808 and 25,856.
    """
    _index_cache(tmp_path, 10)
    ds = ReferenceDrawDataset(tmp_path, batch_size=4, augment=False, seed=5)
    assert ds.n == 10 and ds.length == 3 and len(ds) == 12
    ref = np.random.default_rng(5).permutation(10)
    np.testing.assert_array_equal(ds.order, ref)
    # Only the first L of the permutation is ever used.
    np.testing.assert_array_equal(ds.unique, ref[:3])
    # The same arithmetic with a different batch: ceil(10/5) -> 2, so 10 draws.
    also = ReferenceDrawDataset(tmp_path, batch_size=5, augment=False, seed=5)
    assert also.length == 2 and len(also) == 10


def test_reference_draw_maps_draw_to_order_index_and_repeats_batches(tmp_path):
    """``draw`` -> ``order[draw % L]``: the reference's ``crops[i % L]``."""
    _index_cache(tmp_path, 10)
    ds = ReferenceDrawDataset(tmp_path, batch_size=4, augment=False, seed=5)
    L = ds.length
    for draw in range(len(ds)):
        x, y = ds[draw]
        assert _crop_id(x) == ds.cache_index(draw) == int(ds.order[draw % L])
        assert y.shape == (1, S, S)
        assert float(y.max()) == pytest.approx(1.0, abs=1e-6)
    # Draws one period apart read the same crop, as in the reference.
    for draw in range(len(ds) - L):
        assert ds.cache_index(draw) == ds.cache_index(draw + L)


# Asymmetric corners: every quarter-turn / flip variant yields a distinct map.
ASYM_CORNERS = np.array([[0.15, 0.2], [0.85, 0.25], [0.75, 0.9], [0.2, 0.8]],
                        np.float32)


def test_reference_draw_target_is_the_cached_map_under_the_draw_geometry(
        tmp_path):
    """A draw re-maps the precomputed heatmap; it never rebuilds Gaussians.

    The expected map is replayed here from the draw's own ``(seed, epoch,
    draw)`` stream: the same quarter-turn as the crop (``np.rot90`` about the
    map's ``(1, 2)`` axes) and the same independent flips on the last
    (horizontal) and second-last (vertical) axes.
    """
    import dacore.data as data_mod

    n = 8
    imgs = np.random.default_rng(4).integers(0, 255, (n, S, S, 3), np.uint8)
    _write_cache(tmp_path, imgs, np.tile(ASYM_CORNERS, (n, 1, 1)))
    ds = ReferenceDrawDataset(tmp_path, batch_size=4, augment=True, seed=21)
    assert ds.targets.shape == (ds.length, 1, S, S)
    assert ds.targets.dtype == np.float32
    # The cache holds exactly the map of each reachable crop's label.
    for i, idx in enumerate(ds.unique):
        np.testing.assert_array_equal(
            ds.targets[i], corner_targets(ds.labels[int(idx)]).numpy())

    seen = set()
    for draw in range(len(ds)):
        _, y = ds[draw]
        assert y.shape == (1, S, S) and y.dtype == torch.float32
        rng = data_mod.item_rng(ds.seed, ds.epoch, draw)
        t = ds.targets[draw % ds.length]
        k = int(rng.integers(0, 4))
        if k:
            t = np.rot90(t, k, axes=(1, 2))
        if rng.random() < 0.5:
            t = np.flip(t, axis=2)
        if rng.random() < 0.5:
            t = np.flip(t, axis=1)
        np.testing.assert_array_equal(y.numpy(), t)
        seen.add(y.numpy().tobytes())
    assert len(seen) > 1, "the geometry was never applied to the target"


def test_reference_draw_builds_each_target_once_and_never_per_draw(
        tmp_path, monkeypatch):
    """Exactly ``L`` Gaussian builds at init, none at draw time.

    The default ``DaCoreDataset`` path stays per-item, so the counting covers
    both halves of the contract: the reference path is the only one that moved
    the target into ``__init__``.
    """
    import dacore.data as data_mod

    calls = []
    real = data_mod.corner_targets

    def spy(corners, *args, **kwargs):
        calls.append(np.asarray(corners).shape)
        return real(corners, *args, **kwargs)

    monkeypatch.setattr(data_mod, "corner_targets", spy)
    _marker_cache(tmp_path, 8)
    ds = ReferenceDrawDataset(tmp_path, batch_size=4, augment=True, seed=3)
    assert len(calls) == ds.length == 2 and set(calls) == {(4, 2)}
    after_init = len(calls)
    for draw in range(len(ds)):
        _, y = ds[draw]
        assert y.shape == (1, S, S)
    assert len(calls) == after_init, "a draw rebuilt the Gaussians"

    default = DaCoreDataset(tmp_path, augment=False)
    assert len(calls) == after_init  # its init computes no targets
    default[0]
    assert len(calls) == after_init + 1


def test_reference_draw_never_reshuffles_but_augments_per_draw(tmp_path):
    """One permutation for the whole run; only the epoch stream moves.

    The reference shuffles once at init and re-indexes the same crops every
    epoch, while each of the B copies of a crop gets its own augmentation draw.
    """
    _marker_cache(tmp_path, 6)
    ds = ReferenceDrawDataset(tmp_path, batch_size=4, augment=True, seed=9)
    order = ds.order.copy()
    assert len(ds) == 8 and ds.length == 2
    first = [ds[d][0] for d in range(len(ds))]
    # Same epoch replays exactly while the fresh cache keeps missing: every
    # p_num (~1..1e5) is far above a cache of a few planes, so each replay
    # regenerates the same plane from the same draw stream.
    assert all(torch.equal(a, ds[d][0]) for d, a in enumerate(first))

    ds.set_epoch(1)
    np.testing.assert_array_equal(ds.order, order)
    np.testing.assert_array_equal(ds.unique, order[:2])
    second = [ds[d][0] for d in range(len(ds))]
    assert any(not torch.equal(a, b) for a, b in zip(first, second))

    # Copies of one crop (draws a period apart) differ from each other.
    groups = {}
    for draw in range(len(ds)):
        groups.setdefault(ds.cache_index(draw), []).append(ds[draw][0])
    assert any(len({t.numpy().tobytes() for t in v}) > 1 for v in groups.values())


def test_reference_draw_limit_trims_the_pool_before_computing_l(tmp_path):
    _index_cache(tmp_path, 12)
    ds = ReferenceDrawDataset(tmp_path, batch_size=4, augment=False, seed=1,
                              limit=10)
    assert ds.n == 10 and ds.length == 3 and len(ds) == 12
    np.testing.assert_array_equal(ds.order,
                                  np.random.default_rng(1).permutation(10))
    assert max(int(ds.order[d % 3]) for d in range(len(ds))) < 10


def test_reference_draw_shadows_come_from_the_growing_cache(tmp_path):
    """Reference mode swaps the 512-plane pool for the published growing cache.

    A clean twin with the supply removed sees the same geometry (the shadow is
    the last draw), so any tensor difference marks a draw that took a plane from
    the cache. Every such draw must be one cache access (miss or hit), and the
    misses are exactly the cache length, so the cache is the only supply.
    """
    n = 8
    imgs = np.random.default_rng(3).integers(0, 255, (n, S, S, 3), np.uint8)
    _write_cache(tmp_path, imgs, _square_labels(n))
    ds = ReferenceDrawDataset(tmp_path, batch_size=4, augment=True, seed=13)
    assert isinstance(ds.shadows, ShadowCache)
    assert len(ds.shadows) == 0, "the cache starts empty, as published"
    # The same schedule with the shadow supply removed: identical geometry, so
    # a differing tensor means a shadow was applied.
    clean = ReferenceDrawDataset(tmp_path, batch_size=4, augment=True, seed=13)
    clean.shadows = None

    applied = 0
    for draw in range(len(ds)):
        x, y = ds[draw]
        xc, _ = clean[draw]
        v = x.numpy()
        assert np.isfinite(v).all()
        assert 0.0 <= float(v.min()) and float(v.max()) <= 1.0
        if not np.array_equal(v, xc.numpy()):
            applied += 1
        assert float(y.max()) == pytest.approx(1.0, abs=1e-6)
    assert applied > 0, "no draw ever received a shadow"
    assert ds.shadows.hits + ds.shadows.misses == applied
    assert ds.shadows.misses == len(ds.shadows) > 0

    # A clean reference dataset has no shadow supply at all.
    clean = ReferenceDrawDataset(tmp_path, batch_size=4, augment=False, seed=13)
    assert clean.shadows is None
    # The default (epoch-shuffle) dataset keeps its fixed pool, not the cache.
    from dacore.data import DaCoreDataset
    assert isinstance(DaCoreDataset(tmp_path, augment=True, seed=13).shadows,
                      np.ndarray)


@pytest.mark.skipif(not (REAL_CACHE / "labels.npy").exists(),
                    reason="reg64 valid cache not present")
def test_reference_draw_real_cache_batch_counts():
    """ceil(N/32) on the shared cache: valid 25,850 -> 808 batches, 25,856 draws.

    Note ceil, not floor: the recipe note's "103,850/32 -> 3,245" rounds down,
    while the published ``self.length = ceil(len(crops) / batch_size)`` gives
    3,246 for train (``ceil(103850/32)``) and the 808 above for valid.
    """
    ds = ReferenceDrawDataset(REAL_CACHE, batch_size=32, augment=False)
    assert ds.n == 25_850 and ds.length == 808 and len(ds) == 25_856
    train_root = REAL_CACHE.parent / "train"
    if (train_root / "labels.npy").exists():
        tr = ReferenceDrawDataset(train_root, batch_size=32, augment=False)
        assert tr.n == 103_850 and tr.length == 3_246 and len(tr) == 103_872
