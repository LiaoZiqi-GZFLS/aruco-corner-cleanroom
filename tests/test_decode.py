import numpy as np

import cr64.decode as decode
from cr64.data import encode_targets
from cr64.decode import decode_argmax, decode_heatmaps, quad_ok

CORNERS = np.array([[0.2, 0.3], [0.8, 0.25], [0.82, 0.75], [0.18, 0.78]], np.float32)
S = 64


def _logit(p, eps=1e-9):
    return float(np.log(p / (1 - p) + eps))


def _input_from_corners(c, size=S, sigma_div=6.0):
    hm, off, cells = encode_targets(c, size, sigma_div)
    hm_logits = np.where(hm > 0.999, 20.0, np.log(hm / (1 - hm + 1e-9) + 1e-9))
    off_logits = np.zeros((8, size, size), np.float32)
    for k in range(4):
        r, cix = cells[k, 1], cells[k, 0]
        off_logits[2 * k, r, cix] = _logit(off[k, 0])
        off_logits[2 * k + 1, r, cix] = _logit(off[k, 1])
    return hm_logits.astype(np.float32), off_logits, off, cells


def _frac(q, size=S):
    """Sub-cell part of decoded corners: exactly what the offset heads encode."""
    px = np.asarray(q, np.float32) * size
    return (px - np.floor(px)).astype(np.float32)


def test_roundtrip_argmax_and_gated():
    hm, off_logits, off, cells = _input_from_corners(CORNERS)
    argmax = decode_argmax(hm, off_logits)
    np.testing.assert_allclose(argmax, CORNERS, atol=1.5 / S)
    np.testing.assert_array_equal(np.floor(argmax * S), cells)
    np.testing.assert_allclose(_frac(argmax), off, atol=1e-5)
    gated = decode_heatmaps(hm, off_logits, score_thr=0.2)
    assert gated is not None
    np.testing.assert_allclose(gated, CORNERS, atol=1.5 / S)
    np.testing.assert_array_equal(np.floor(gated * S), cells)
    np.testing.assert_allclose(_frac(gated), off, atol=1e-5)
    # Guard the guard: a transposed offset axis keeps both floor(q*S)==cells and
    # the 1.5/S corner tolerance (the error is only off/64 <= 0.0156 per axis),
    # so only the offset comparison above and this mutation check see it.
    assert not np.allclose(_frac(gated), off[:, ::-1], atol=1e-5)


def test_missing_channel_returns_none():
    hm, off_logits, _, _ = _input_from_corners(CORNERS)
    hm[3] = -20.0
    assert decode_heatmaps(hm, off_logits) is None


def test_low_amplitude_nonflat_channel_returns_none():
    """Signal present but no peak above ``score_thr``: reject via the peak path.

    The channel is not flat (so the flat early exit cannot be what rejects it),
    but every cell stays below ``score_thr``, leaving zero candidates.
    """
    hm, off_logits, _, _ = _input_from_corners(CORNERS)
    hm[3] = -2.0
    hm[3, 10, 10] += 0.5  # sigmoid(-1.5) = 0.18 < score_thr = 0.2
    hm_3 = decode.sigmoid(hm[3])
    assert not decode._flat(hm_3)
    assert float(hm_3.max()) < 0.2
    assert decode_heatmaps(hm, off_logits) is None


def test_bowtie_rejected():
    c = np.array([[0.2, 0.2], [0.8, 0.8], [0.2, 0.8], [0.8, 0.2]], np.float32)
    hm, off_logits, _, _ = _input_from_corners(c)
    assert decode_heatmaps(hm, off_logits) is None


def test_flat_channel_returns_none_without_scanning(monkeypatch):
    """A flat channel (logits ~0 -> sigmoid 0.5 everywhere) has no peak.

    Rejecting it must not depend on enumerating the full 4096-cell plateau: the
    mass scan is what made an early-training crop cost ~16k ``_mass`` calls.
    """
    hm, off_logits, _, _ = _input_from_corners(CORNERS)
    hm[0] = 0.0
    calls = []
    real_mass = decode._mass

    def counting_mass(*args, **kwargs):
        calls.append(1)
        return real_mass(*args, **kwargs)

    monkeypatch.setattr(decode, "_mass", counting_mass)
    assert decode_heatmaps(hm, off_logits) is None
    assert calls == []
    # All four channels flat: no peak anywhere, still rejected without a scan.
    assert decode_heatmaps(np.zeros_like(hm), off_logits) is None
    assert calls == []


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
