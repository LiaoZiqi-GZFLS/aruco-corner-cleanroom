"""Multiplicative shadow patterns, replayed from the published recipe.

The reference trainer builds one shadow plane per crop and applies it with
probability 0.5:

    shadows = gradient(w, h)
    shadows *= lines / perlin / circular        # each with probability 0.5
    shadows = minmax(shadows); rescale to [gmin, gmax]   # two U(0,2), sorted
    crop    = clip(crop * shadows[..., None], 0, 1)

Every helper here is an independent implementation of that math on numpy +
OpenCV: the same tile sizes, rotations, bands and falloffs, none of the
reference source. ``perlin`` is the one component whose recipe is a library
call - the reference feeds the plane through
``perlin_numpy.generate_fractal_noise_2d`` (MIT), so this module calls the same
library with the same lcm/gcd tile arithmetic. Planes are float32 ``[h, w]`` and
min-max normalized to ``[0, 1]`` so a component can be multiplied without
rescaling the others (``shadow_pattern`` rescales once, at the end, into
``[gmin, gmax]`` inside ``[0, 2]``: a shadow may darken *and* brighten, which is
why the crop is only clipped after the multiply).

Planes are generated on a ``2*max(w, h)`` tile and cropped at the centre, so a
random rotation never brings the warp border into the crop. ``lines`` adds the
recipe's small 3D tilt as a four-corner homography built from a focal-length
projection.

``ShadowCache`` reproduces the published cache growth: a draw picks
``p_num = rng.integers(1, 100000)``; when it exceeds the cache length the trainer
generates a new plane, appends it and uses that, otherwise it reuses
``cache[p_num - 1]``. The cache therefore starts empty and grows by one pattern
per miss, so repeated epochs converge on the published ~100k-plane pool.
"""

import math

import cv2
import numpy as np
from perlin_numpy import generate_fractal_noise_2d

# ``rng.integers(1, SHADOW_PMAX)`` is the published ``randint(1, 100000)``:
# 1..99999, so the cache tops out just below 100k distinct planes.
SHADOW_PMAX = 100_000


def _minmax(a):
    """float32 plane -> ``[0,1]`` rescaled by its own range.

    The denominator is floored at 1e-6, so a degenerate plane (flat, or a single
    line) becomes zeros instead of NaN/inf.
    """
    a = np.asarray(a, np.float32)
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def _crop_center(pic, w, h):
    """The centre ``h x w`` window of a larger tile."""
    y0 = (int(pic.shape[0]) - int(h)) // 2
    x0 = (int(pic.shape[1]) - int(w)) // 2
    return pic[y0:y0 + int(h), x0:x0 + int(w)]


def _rotate(pic, angle):
    """Rotate about the tile centre by ``angle`` degrees (0-360 random draws)."""
    h, w = pic.shape[:2]
    m = cv2.getRotationMatrix2D((0.5 * w, 0.5 * h), float(angle), 1.0)
    return cv2.warpAffine(np.asarray(pic, np.float32), m, (w, h),
                          flags=cv2.INTER_LINEAR)


def _perspective(pic, deg_x, deg_y):
    """Small 3D tilt of the plane as a four-corner homography.

    The tile is laid on the plane ``z = f`` (f the focal length in pixels, one
    tile side), rotated about x then y, projected back with the perspective
    divide ``f * xy / z`` and used as the destination quad of the warp. A +-30
    degree tilt keeps the projected quad around the centre, so the ``w x h``
    crop taken afterwards stays inside the valid area.
    """
    h, w = pic.shape[:2]
    f = float(max(w, h))
    cx, cy = 0.5 * w, 0.5 * h
    ax, ay = math.radians(float(deg_x)), math.radians(float(deg_y))
    rx = np.array([[1.0, 0.0, 0.0],
                   [0.0, math.cos(ax), -math.sin(ax)],
                   [0.0, math.sin(ax), math.cos(ax)]], np.float64)
    ry = np.array([[math.cos(ay), 0.0, math.sin(ay)],
                   [0.0, 1.0, 0.0],
                   [-math.sin(ay), 0.0, math.cos(ay)]], np.float64)
    plane = np.array([[-cx, -cy, 0.0], [cx, -cy, 0.0],
                      [cx, cy, 0.0], [-cx, cy, 0.0]], np.float64)
    pts = plane @ (rx @ ry).T
    pts[:, 2] += f
    dst = f * pts[:, :2] / pts[:, 2:3] + np.array([cx, cy])
    src = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], np.float32)
    m = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    return cv2.warpPerspective(np.asarray(pic, np.float32), m, (w, h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def gradient(w, h, rng):
    """Linear ramp ``row / size`` on a ``2*max(w,h)`` tile, rotated, centre crop.

    The ramp is vertical before the rotation, so the drawn angle is the ramp's
    direction; rotating the tile rather than evaluating ``dot(p, n)`` keeps the
    pixel-level sampling identical to the reference (a linear function survives
    bilinear rotation exactly, which is why the crop is still an affine plane).
    """
    w, h = int(w), int(h)
    size = 2 * max(w, h)
    ramp = (np.arange(size, dtype=np.float32) / np.float32(size))
    pic = np.repeat(ramp[:, None], size, axis=1)
    pic = _rotate(pic, float(rng.uniform(0.0, 360.0)))
    return _minmax(_crop_center(pic, w, h))


def _bands(pic, rng):
    """One pass of the recipe's paint/skip banding, in place.

    Walk down the tile: paint ``paint`` rows with a fresh ``U(0,2)`` factor,
    skip ``skip`` rows, repeat. Both spans are drawn as
    ``integers(1, room // 2)``; the floor is 2 rather than the recipe's 1
    because a half-open range with ``low == high == 1`` raises in numpy, and the
    last few rows of the walk are the only place that can happen.
    """
    size = int(pic.shape[0])
    curr = 0
    while curr < size:
        room = size - curr
        paint = int(rng.integers(1, max(room // 2, 2)))
        room -= paint
        skip = int(rng.integers(1, max(room // 2, 2)))
        pic[curr:curr + paint] *= float(rng.uniform(0.0, 2.0))
        curr += paint + skip
    return pic


def lines(w, h, rng):
    """Three band passes, each rotated by a random 0-360 degrees and min-maxed.

    Re-rotating and renormalizing between passes is what makes the plane read as
    a plate of overlapping strips rather than one horizon; the tile is then
    tilted by a small 3D perspective (independent x/y draws in -30..30) and the
    centre crop is taken.
    """
    w, h = int(w), int(h)
    size = 2 * max(w, h)
    pic = np.ones((size, size), np.float32)
    for _ in range(3):
        _bands(pic, rng)
        pic = _rotate(pic, float(rng.uniform(0.0, 360.0)))
        pic = _minmax(pic)
    pic = _perspective(pic, int(rng.integers(-30, 31)),
                       int(rng.integers(-30, 31)))
    return _minmax(_crop_center(pic, w, h))


def _radial_falloff(w, h, cx, cy, radius):
    """Linear radial falloff ``max(1 - d / radius, 0)``, before any rescale."""
    ys, xs = np.mgrid[0:int(h), 0:int(w)].astype(np.float32)
    d = np.hypot(xs - np.float32(cx), ys - np.float32(cy))
    return np.maximum(1.0 - d / np.float32(max(float(radius), 1e-6)),
                      0.0).astype(np.float32)


def circular(w, h, rng):
    """A linear radial falloff from a random centre and radius, min-maxed.

    The radius is drawn in ``[diag // 4, diag)``, so the lit disc sometimes ends
    inside the crop (the plane reaches 0) and sometimes covers all of it (the
    min-max then stretches the remaining sliver). The falloff is *linear*,
    ``1 - d / r``, not a squared cone.
    """
    w, h = int(w), int(h)
    diag = int(np.hypot(w, h))
    cx = float(rng.integers(0, max(w, 2)))
    cy = float(rng.integers(0, max(h, 2)))
    radius = float(rng.integers(max(diag // 4, 1), max(diag, 2)))
    return _minmax(_radial_falloff(w, h, cx, cy, radius))


def perlin(w, h, rng, octaves=4):
    """The reference perlin plane: ``generate_fractal_noise_2d``, min-max to [0,1].

    The library only accepts a tile whose sides are multiples of
    ``2**(octaves-1)``, so the tile is the lcm of the crop side with that
    factor; the period counts follow from the tile's shared gcd, which keeps the
    noise isotropic (one period count per gcd unit on both axes). The tile is
    cropped back to ``[h, w]`` because the callers' planes are exactly crop
    sized. No binning: the reference runs the library default ``bins=0``, so the
    plane is continuous fractal noise.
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

    Each optional component is drawn with probability 0.5. After the multiplies
    the plane is min-max normalized to ``[0,1]`` and rescaled to ``[gmin,
    gmax]``, where the two bounds are independent ``uniform(0,2)`` draws
    (sorted, so ``gmin <= gmax``). Components are evaluated lazily: a skipped
    component must not consume the plane's stream.
    """
    w, h = int(w), int(h)
    s = gradient(w, h, rng)
    if rng.random() > 0.5:
        s = s * lines(w, h, rng)
    if rng.random() > 0.5:
        s = s * perlin(w, h, rng)
    if rng.random() > 0.5:
        s = s * circular(w, h, rng)
    s = _minmax(s)
    gmin, gmax = sorted((float(rng.uniform(0.0, 2.0)),
                         float(rng.uniform(0.0, 2.0))))
    return (s * (gmax - gmin) + gmin).astype(np.float32)


class ShadowCache:
    """The published growing shadow cache.

    One draw picks ``p_num = integers(1, SHADOW_PMAX)``. If it exceeds the cache
    length, a new plane is generated, appended and returned (the cache grows by
    exactly one per miss); otherwise ``patterns[p_num - 1]`` is reused. The
    draw is therefore *lazy*: only the applied half of the crops ever touches
    the cache, which the dataset drives by deciding the 0.5 first.

    ``hits``/``misses`` are bookkeeping only, for tests and diagnostics. The
    instance is per dataset object, so each DataLoader worker grows its own
    cache, as the reference's per-process generator would.
    """

    def __init__(self, size):
        self.size = int(size)
        self.patterns = []
        self.hits = 0
        self.misses = 0

    def __len__(self):
        return len(self.patterns)

    def __getitem__(self, index):
        return self.patterns[index]

    def get(self, rng):
        """One augmented draw: return the cached or newly generated plane."""
        p_num = int(rng.integers(1, SHADOW_PMAX))
        if p_num > len(self.patterns):
            pattern = shadow_pattern(self.size, self.size, rng)
            self.patterns.append(pattern)
            self.misses += 1
            return pattern
        self.hits += 1
        return self.patterns[p_num - 1]


def augment_shadow(img, rng, shadows=None):
    """Multiply a float crop by a shadow plane half the time, clipped to [0,1].

    ``img`` is already min-max normalized, which is the whole point of the
    order: a background of 0 stays 0 under any factor, so the shadow only
    re-lights the content. ``shadows`` is what supplies the plane: a
    ``ShadowCache`` (the published growing cache), a pool ``[P,H,W]`` the draw
    picks from, or one plane ``[H,W]``; ``None`` draws a fresh plane. The 0.5
    decision comes first, so a skipped draw never touches the cache.
    """
    x = np.asarray(img, np.float32)
    if float(rng.random()) >= 0.5:
        return x.copy()
    if isinstance(shadows, ShadowCache):
        pattern = shadows.get(rng)
    elif shadows is None:
        h, w = x.shape[:2]
        pattern = shadow_pattern(w, h, rng)
    else:
        pool = np.asarray(shadows, np.float32)
        if pool.ndim == 2:
            pattern = pool
        else:
            pattern = pool[int(rng.integers(0, len(pool)))]
    p = np.asarray(pattern, np.float32)
    if x.ndim == 3:
        p = p[..., None]
    return np.clip(x * p, 0.0, 1.0).astype(np.float32)
