"""hit@tol and extra/img: rotation/reversal-invariant quad distance and scoring."""

import numpy as np

from cr64.evaluate import quad_dist, score


def _q(x, y, s=10):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)


def test_quad_dist_rotation_invariance():
    a = _q(0, 0)
    assert quad_dist(a, np.roll(a, 2, axis=0)) < 1e-6
    assert quad_dist(a, np.roll(a, 1, axis=0)) < 1e-6


def test_quad_dist_reversal_invariance():
    a = _q(0, 0)
    assert quad_dist(a, a[::-1]) < 1e-6
    assert quad_dist(a, np.roll(a[::-1], 3, axis=0)) < 1e-6


def test_quad_dist_is_mean_corner_error():
    a = _q(0, 0)
    b = _q(3, 4)  # every corner shifted by (3,4) -> mean distance 5
    assert abs(quad_dist(a, b) - 5.0) < 1e-5


def test_score_hit_and_extra():
    gt = {"img.jpg": [{"marker_id": 7, "corners": _q(0, 0)}]}
    preds = {"img.jpg": [(7, _q(0, 0)), (9, _q(100, 100))]}
    m = score(preds, gt, tol=10.0)
    assert m["n_gt"] == 1 and m["hit"] == 1 and m["extra_per_img"] == 1.0


def test_score_wrong_id_is_extra_not_hit():
    gt = {"img.jpg": [{"marker_id": 7, "corners": _q(0, 0)}]}
    preds = {"img.jpg": [(8, _q(0, 0))]}
    m = score(preds, gt, tol=10.0)
    assert m["n_gt"] == 1 and m["hit"] == 0 and m["extra_per_img"] == 1.0


def test_score_far_corner_is_not_hit():
    gt = {"img.jpg": [{"marker_id": 7, "corners": _q(0, 0)}]}
    preds = {"img.jpg": [(7, _q(50, 50))]}
    m = score(preds, gt, tol=10.0)
    assert m["n_gt"] == 1 and m["hit"] == 0 and m["extra_per_img"] == 1.0


def test_score_one_hit_per_gt():
    """A duplicate detection of the same id may not double-count a single GT."""
    gt = {"img.jpg": [{"marker_id": 7, "corners": _q(0, 0)}]}
    preds = {"img.jpg": [(7, _q(0, 0)), (7, _q(1, 1))]}
    m = score(preds, gt, tol=10.0)
    assert m["n_gt"] == 1 and m["hit"] == 1 and m["extra_per_img"] == 1.0


def test_score_only_decoded_images_count_toward_hit():
    """GT on an image with no decoded marker is excluded, matching opt_Aruco eval_cpp."""
    gt = {
        "a.jpg": [{"marker_id": 1, "corners": _q(0, 0)},
                  {"marker_id": 2, "corners": _q(100, 100)}],
        "b.jpg": [{"marker_id": 3, "corners": _q(0, 0)}],
    }
    preds = {"a.jpg": [(1, _q(0, 0))]}
    m = score(preds, gt, tol=10.0)
    assert m["n_gt"] == 2  # only a.jpg contributes; b.jpg has no decode
    assert m["hit"] == 0.5
    assert m["extra_per_img"] == 0.0


def test_score_empty_preds():
    gt = {"a.jpg": [{"marker_id": 1, "corners": _q(0, 0)}]}
    m = score({}, gt, tol=10.0)
    assert m["n_gt"] == 0 and m["hit"] == 0 and m["extra_per_img"] == 0.0
