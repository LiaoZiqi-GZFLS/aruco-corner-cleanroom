import numpy as np

from cr64.data import encode_targets
from cr64.decode import decode_argmax, decode_heatmaps, quad_ok


def _logit(p, eps=1e-9):
    return float(np.log(p / (1 - p) + eps))


def _input_from_corners(c, size=64, sigma_div=6.0):
    hm, off, cells = encode_targets(c, size, sigma_div)
    hm_logits = np.where(hm > 0.999, 20.0, np.log(hm / (1 - hm + 1e-9) + 1e-9))
    off_logits = np.zeros((8, size, size), np.float32)
    for k in range(4):
        r, cix = cells[k, 1], cells[k, 0]
        off_logits[2 * k, r, cix] = _logit(off[k, 0])
        off_logits[2 * k + 1, r, cix] = _logit(off[k, 1])
    return hm_logits.astype(np.float32), off_logits


def test_roundtrip_argmax_and_gated():
    c = np.array([[0.2, 0.3], [0.8, 0.25], [0.82, 0.75], [0.18, 0.78]], np.float32)
    hm, off = _input_from_corners(c)
    np.testing.assert_allclose(decode_argmax(hm, off), c, atol=1.5 / 64)
    gated = decode_heatmaps(hm, off, score_thr=0.2)
    assert gated is not None
    np.testing.assert_allclose(gated, c, atol=1.5 / 64)


def test_missing_channel_returns_none():
    c = np.array([[0.2, 0.3], [0.8, 0.25], [0.82, 0.75], [0.18, 0.78]], np.float32)
    hm, off = _input_from_corners(c)
    hm[3] = -20.0
    assert decode_heatmaps(hm, off) is None


def test_bowtie_rejected():
    c = np.array([[0.2, 0.2], [0.8, 0.8], [0.2, 0.8], [0.8, 0.2]], np.float32)
    hm, off = _input_from_corners(c)
    assert decode_heatmaps(hm, off) is None


def test_argmax_never_rejects():
    """The argmax baseline is the validation path: always [4,2], even on junk."""
    flat = np.zeros((4, 8, 8), np.float32)
    off = np.zeros((8, 8, 8), np.float32)
    q = decode_argmax(flat, off)
    assert q.shape == (4, 2) and q.dtype == np.float32
    assert np.isfinite(q).all()
    assert np.all(q >= 0.0) and np.all(q <= 1.0)


def test_quad_ok_accepts_square_rejects_degenerate():
    square = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], np.float32)
    assert quad_ok(square)
    # Same quad traversed the other way round.
    assert quad_ok(square[::-1])
    # Collapsed to a line / a point.
    assert not quad_ok(np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]))
    # Self-intersecting bow-tie.
    assert not quad_ok(np.array([[0.2, 0.2], [0.8, 0.8], [0.2, 0.8], [0.8, 0.2]]))
    # Too thin: side ratio beyond 4.
    assert not quad_ok(np.array([[0.1, 0.5], [0.9, 0.5], [0.9, 0.55], [0.1, 0.55]]))
    # Too small in area, and too large in area.
    assert not quad_ok(np.array([[0.50, 0.50], [0.52, 0.50], [0.52, 0.52], [0.50, 0.52]]))
    assert not quad_ok(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))
    # Non-finite input is rejected instead of raising.
    assert not quad_ok(np.array([[0.0, 0.0], [1.0, 0.0], [np.nan, 1.0], [0.0, 1.0]]))
