"""Independent heatmap decoder for the 64x64 corner crop regressor.

Two entry points share the same encoding contract: one channel per corner, a
sigmoid'd heatmap in ``[0,1]`` and two sigmoid'd sub-cell offsets per corner, so
a corner reconstructs as ``(cell + off) / S``. ``decode_argmax`` is the tolerant
baseline used to report validation error and never rejects; ``decode_heatmaps``
is the deployable gate that picks exactly one peak per channel, applies a mass
gate and rejects geometrically impossible quads.
"""

import numpy as np

# A channel whose values span less than this carries no peak at all; used to
# short-circuit the gated decode before the per-cell mass scan.
_FLAT_EPS = 1e-6


def sigmoid(x):
    """Logit -> probability; applied at decode time, never inside the loss."""
    return 1.0 / (1.0 + np.exp(-x))


def _local_maxima(hm, radius=2):
    """Boolean mask of cells that equal the max of their ``radius`` window.

    The -1 constant padding makes border cells compete against values no
    sigmoid'd heatmap can reach, so a peak touching the crop edge still passes.
    """
    pad = np.pad(hm, radius, mode="constant", constant_values=-1.0)
    win = np.lib.stride_tricks.sliding_window_view(
        pad, (2 * radius + 1, 2 * radius + 1))
    return hm >= win.max(axis=(-1, -2))


def _mass(hm, r, c, radius=2):
    """Summed heatmap mass in the window around ``(r, c)``; the size gate."""
    r0, r1 = max(r - radius, 0), min(r + radius + 1, hm.shape[0])
    c0, c1 = max(c - radius, 0), min(c + radius + 1, hm.shape[1])
    return float(hm[r0:r1, c0:c1].sum())


def _flat(hm):
    """True when a channel is constant to within ``_FLAT_EPS``: no peak exists."""
    return float(hm.max()) - float(hm.min()) <= _FLAT_EPS


def _area(q):
    """Shoelace area of the quad, in normalized image units."""
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def quad_ok(q):
    """Reject non-finite, non-convex/bow-tie, sliver and extreme-area quads.

    A valid marker is convex, so all four turn cross products share a sign; the
    side ratio catches slivers while the normalized area range rejects both
    collapsed and whole-frame quads.
    """
    q = np.asarray(q, np.float32).reshape(4, 2)
    if not np.isfinite(q).all():
        return False
    cross = []
    for i in range(4):
        a = q[(i + 1) % 4] - q[i]
        b = q[(i + 2) % 4] - q[(i + 1) % 4]
        cross.append(a[0] * b[1] - a[1] * b[0])
    if not (all(v > 0 for v in cross) or all(v < 0 for v in cross)):
        return False
    sides = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if sides.min() < 1e-3 or sides.max() / sides.min() > 4.0:
        return False
    return 0.05 <= _area(q) <= 0.98


def decode_argmax(hm_logits, off_logits):
    """Per-channel global argmax -> ``float32[4,2]``; never rejects.

    Used for validation error so training progress is measurable even before the
    gated decoder accepts anything.
    """
    hm = sigmoid(np.asarray(hm_logits))
    off = sigmoid(np.asarray(off_logits))
    s = hm.shape[-1]
    out = np.zeros((4, 2), np.float32)
    for k in range(4):
        r, c = divmod(int(np.argmax(hm[k])), s)
        out[k] = ((c + off[2 * k, r, c]) / s, (r + off[2 * k + 1, r, c]) / s)
    return out


def decode_heatmaps(hm_logits, off_logits, *, score_thr=0.2,
                    mass_range=(1.0, 80.0)):
    """Gated decode -> ``float32[4,2]`` or ``None``.

    Exactly one peak is accepted per channel: candidates are the local maxima
    above ``score_thr`` whose window mass falls inside ``mass_range``, ranked by
    ``peak * mass``. Any channel without a candidate rejects the whole crop, as
    does a quad that fails ``quad_ok``. A channel that is flat to within
    ``_FLAT_EPS`` has no peak by definition (e.g. an untrained model's sigmoid
    saturating at 0.5) and is rejected up front, so the cost of a plateau does
    not grow with the number of cells.
    """
    hm = sigmoid(np.asarray(hm_logits))
    off = sigmoid(np.asarray(off_logits))
    s = hm.shape[-1]
    peaks = []
    for k in range(4):
        if _flat(hm[k]):
            return None
        maxima = _local_maxima(hm[k]) & (hm[k] >= score_thr)
        rs, cs = np.nonzero(maxima)
        best = None
        for r, c in zip(rs, cs):
            m = _mass(hm[k], r, c)
            if mass_range[0] <= m <= mass_range[1]:
                score = float(hm[k, r, c]) * m
                if best is None or score > best[0]:
                    best = (score, r, c)
        if best is None:
            return None
        _, r, c = best
        peaks.append(((c + off[2 * k, r, c]) / s, (r + off[2 * k + 1, r, c]) / s))
    q = np.asarray(peaks, np.float32)
    return q if quad_ok(q) else None
