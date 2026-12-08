"""Small-marker diagnostic helpers: peak counting, blob gates, quad ordering."""

import cv2
import numpy as np

from cr64.evaluate import quad_dist
from tools import diag_small_markers as sm

CENTERS = ((16, 16), (48, 16), (48, 48), (16, 48))


def _peaks(size=64, centers=CENTERS, sigma=3.2):
    """Synthetic four-Gaussian heatmap with the given peak centers."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    hm = np.zeros((size, size), np.float32)
    for cx, cy in centers:
        hm += np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma * sigma))
    return hm / hm.max()


def _detect(norm, gate):
    inverted = np.clip(np.rint(255.0 * (1.0 - norm)), 0, 255).astype(np.uint8)
    return cv2.SimpleBlobDetector_create(sm.gate_params(gate)).detect(inverted)


def test_peak_counts_finds_four_peaks():
    """Four separated Gaussians -> four maxima above 0.5 and above 0.2."""
    counts = sm.peak_counts(_peaks())
    assert counts["n_local_max_0_5"] == 4
    assert counts["n_local_max_0_2"] == 4


def test_peak_counts_collapses_plateau():
    """A flat 2x2 plateau is one peak, not four tied cells."""
    hm = np.zeros((16, 16), np.float32)
    hm[4:6, 4:6] = 1.0
    assert sm.peak_counts(hm)["n_local_max_0_5"] == 1


def test_gate_params_carry_area_band_and_min_dist():
    """Only colour, area band and ``minDist`` are set; the rest stay default."""
    params = sm.gate_params(sm.LOOSE_GATE)
    assert (params.minArea, params.maxArea) == (20.0, 90.0)
    assert params.minDistBetweenBlobs == 5
    assert params.blobColor == 0
    # OpenCV defaults kept by the production decode path
    assert params.minRepeatability == 2
    assert not params.filterByCircularity


def test_blobs_to_quad_returns_the_peak_centres_topmost_first():
    """Four synthetic peaks decode to their own centres, top-most first."""
    norm = _peaks()
    kps = _detect(norm, sm.DEFAULT_GATE)
    assert len(kps) == 4
    quad = sm.blobs_to_quad(norm, kps)
    assert quad.shape == (4, 2)
    expect = np.array([[cx / 63.0, cy / 63.0] for cx, cy in CENTERS], np.float32)
    # order_corners starts at the top-most corner; quad_dist folds the cycle
    assert quad[0][1] == quad[:, 1].min()
    assert quad_dist(quad, expect) < 0.06


def test_blobs_to_quad_needs_four_keypoints():
    """Three peaks cannot form a quad."""
    norm = _peaks(centers=((16, 16), (48, 16), (48, 48)))
    kps = _detect(norm, sm.DEFAULT_GATE)
    assert len(kps) == 3
    assert sm.blobs_to_quad(norm.astype(np.float32), kps) is None
