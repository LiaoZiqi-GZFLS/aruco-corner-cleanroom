"""Multiplicative shadow patterns for the published da_core augmentation.

The paper's trainer builds one shadow plane per crop, out of a linear gradient
that every other component multiplies, and applies it with probability 0.5:

    shadows = gradient(w, h) * U(0,1) < 0.5 -> lines * -> perlin * -> circular
    shadows = rescale(shadows, U(0,2), U(0,2))   # two draws, sorted => [gmin,gmax]
    crop    = clip(crop * shadows[..., None], 0, 1)

The ``gradient`` / ``lines`` / ``circular`` helpers are independent
implementations from that recipe, written on numpy + OpenCV. ``perlin`` is the
recipe itself: the reference feeds the perlin plane through
``perlin_numpy.generate_fractal_noise_2d`` (MIT), so this module calls that
library with the same tile/period arithmetic instead of substituting value
noise. Planes are float32 ``[h, w]`` and min-max normalized to ``[0, 1]`` so a
component can be multiplied without rescaling the others. ``shadow_pattern``
returns a plane in ``[0, 2]``: a shadow may darken *and* brighten, which is why
the crop is only clipped after the multiply.
"""

import math

import cv2
import numpy as np
from perlin_numpy import generate_fractal_noise_2d


def _minmax(a):
    """float32 plane -> ``[0,1]`` rescaled by its own range.

    The denominator is floored at 1e-6, so a degenerate plane (flat, or a single
    line) becomes zeros instead of NaN/inf.
    """
    a = np.asarray(a, np.float32)
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def gradient(w, h, rng):
    """Linear ramp at a random angle over ``[h,w]``, min-max to ``[0,1]``.

    The ramp is evaluated on coordinates scaled to ``[-1,1]`` so the angle means
    the same thing on a non-square plane.
    """
    w, h = int(w), int(h)
    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xs - 0.5 * (w - 1)) / max(w - 1, 1) * 2.0
    v = (ys - 0.5 * (h - 1)) / max(h - 1, 1) * 2.0
    return _minmax(np.cos(ang) * u + np.sin(ang) * v)


def lines(w, h, rng):
    """Random horizontal bands, rotated (and optionally skewed), min-max.

    Each band is filled with its own ``uniform(0,2)`` so the plate starts with
    the paper's two-stop intensity spread; the rotation gives the band edge a
    random direction instead of always reading as a horizon.
    """
    w, h = int(w), int(h)
    n = int(rng.integers(4, 10))
    # Interior edges only, so the draws cannot collapse into one full-height
    # band; a flat plate would normalize into amplified rounding noise.
    inner = rng.integers(1, max(h, 2), size=n - 1)
    edges = np.unique(np.concatenate(([0, h], inner))).astype(np.int64)
    if len(edges) < 3:
        edges = np.unique(np.array([0, h // 2, h], np.int64))
    band = np.zeros((h, w), np.float32)
    for lo, hi in zip(edges[:-1], edges[1:]):
        band[lo:hi, :] = float(rng.uniform(0.0, 2.0))
    ang = float(rng.uniform(0.0, 180.0))
    m = cv2.getRotationMatrix2D((0.5 * (w - 1), 0.5 * (h - 1)), ang, 1.0)
    band = cv2.warpAffine(band, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        # A small perspective keeps the bands from staying strictly parallel.
        j = 0.12 * min(w, h)
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
        band = cv2.warpPerspective(
            band, cv2.getPerspectiveTransform(src, dst), (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return _minmax(band)


def circular(w, h, rng):
    """Radial falloff from a random centre and radius, min-max to ``[0,1]``.

    The centre is always inside the crop and the radius spans at least the crop
    diagonal, so the plane varies instead of saturating to a constant disc.
    """
    w, h = int(w), int(h)
    cx = float(rng.uniform(0.0, max(w - 1, 1)))
    cy = float(rng.uniform(0.0, max(h - 1, 1)))
    r = float(rng.uniform(0.5, 1.2) * np.hypot(w, h))
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.clip(np.hypot(xs - cx, ys - cy) / max(r, 1e-6), 0.0, 1.0)
    return _minmax((1.0 - d) ** 2)


def perlin(w, h, rng, octaves=4, base=None):
    """The reference perlin plane: ``generate_fractal_noise_2d``, min-max to [0,1].

    The library only accepts a tile whose sides are multiples of
    ``2**(octaves-1)``, so the tile is the lcm of the crop side with that
    factor; the period counts follow from the tile's shared gcd, which keeps the
    noise isotropic (one period count per gcd unit on both axes). The tile is
    cropped back to ``[h, w]`` because the callers' planes are exactly crop
    sized. No binning: the reference runs the library default ``bins=0``, so the
    plane is continuous fractal noise. ``base`` is ignored and kept only so old
    call sites still type-check.
    """
    w, h = int(w), int(h)
    octaves = int(octaves)
    factor = 2 ** max(octaves - 1, 0)
    t_w, t_h = math.lcm(w, factor), math.lcm(h, factor)
    g = math.gcd(t_w, t_h)
    res_x, res_y = t_w // g, t_h // g
    pic = generate_fractal_noise_2d((t_h, t_w), (res_y, res_x), octaves,
                                    rng=rng)
    return _minmax(np.asarray(pic[:h, :w], np.float32))


def shadow_pattern(w, h, rng):
    """The paper's shadow plane: gradient x optional lines/perlin/circular.

    After the optional multiplies the plane is min-max normalized to ``[0,1]``
    and rescaled to ``[gmin, gmax]``, where the two bounds are independent
    ``uniform(0,2)`` draws (sorted, so ``gmin <= gmax``).
    """
    w, h = int(w), int(h)
    s = gradient(w, h, rng)
    for component in (lines, perlin, circular):
        if rng.random() < 0.5:
            s = s * component(w, h, rng)
    s = _minmax(s)
    gmin, gmax = sorted((float(rng.uniform(0.0, 2.0)),
                         float(rng.uniform(0.0, 2.0))))
    return (s * (gmax - gmin) + gmin).astype(np.float32)


def augment_shadow(img, rng, pattern=None):
    """Multiply a float crop by a shadow plane half the time, clipped to [0,1].

    ``img`` is already min-max normalized, which is the whole point of the
    order: a background of 0 stays 0 under any factor, so the shadow only
    re-lights the content. ``pattern`` lets a dataset replay one plane from its
    pool; when it is ``None`` a fresh plane is drawn from ``rng``. The clip runs
    after the multiply because a factor above 1 brightens.
    """
    x = np.asarray(img, np.float32)
    if float(rng.random()) >= 0.5:
        return x.copy()
    if pattern is None:
        h, w = x.shape[:2]
        pattern = shadow_pattern(w, h, rng)
    p = np.asarray(pattern, np.float32)
    if x.ndim == 3:
        p = p[..., None]
    return np.clip(x * p, 0.0, 1.0).astype(np.float32)
