"""Crop cache dataset, photometric/geometric augmentation and heatmap targets.

Channel order is BGR end to end: ``images.npy`` stores exactly what
``cv2.imread(..., cv2.IMREAD_COLOR)`` returned, normalization never reorders
channels, and the tensor is handed to the model as ``[3,H,W]`` with channel 0 =
blue. Corner channel *k* always refers to dataset corner *c_k*; no augmentation
reorders them.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from cr64.constants import EXPAND, SIGMA_DIV, SIZE


def crop_window(box, expand=EXPAND, width=None, height=None):
    """Expand ``(x1,y1,x2,y2)`` by ``expand`` of each side and clamp to the image.

    Same arithmetic as the reference crop pipeline: half a pixel of rounding is
    added before the integer truncation, and the far edge is clamped to
    ``width-1``/``height-1`` (inclusive), so the window stays inside the image.
    """
    x1, y1, x2, y2 = box
    X1 = int(max(x1 - (expand * (x2 - x1) + 0.5), 0))
    Y1 = int(max(y1 - (expand * (y2 - y1) + 0.5), 0))
    X2 = int(min(x2 + (expand * (x2 - x1) + 0.5), (width - 1) if width else 1e9))
    Y2 = int(min(y2 + (expand * (y2 - y1) + 0.5), (height - 1) if height else 1e9))
    return X1, Y1, X2, Y2


def normalize_crop(img, mode="minmax"):
    """uint8 BGR crop -> float32 ``[H,W,3]`` in [0,1]; never swaps channels.

    ``minmax`` rescales by the crop's own range (the default). The denominator is
    floored at 1e-6 instead of nudged by it, so a non-constant crop hits exactly
    1.0 and a constant crop gives zeros rather than NaN/inf. ``255`` is the A/B
    option and leaves the dynamic range untouched.
    """
    x = np.asarray(img).astype(np.float32)
    if mode == "minmax":
        lo, hi = float(x.min()), float(x.max())
        return (x - lo) / max(hi - lo, 1e-6)
    if mode == "255":
        return x / 255.0
    raise ValueError(f"unknown normalize mode: {mode!r}")


def encode_targets(corners_norm, size=SIZE, sigma_div=SIGMA_DIV):
    """Normalized corners ``[4,2]`` -> heatmaps, sub-cell offsets, cell indices.

    One channel per corner, in dataset order. ``off`` is ``px - floor(px)`` so the
    decoder reconstructs ``(cells + off) / size``; ``hm`` is a Gaussian of width
    ``mean_side_px / sigma_div`` (>= 1 px) with the exact peak snapped to 1.0 at
    the corner's cell, which also makes the argmax equal to ``cells``.
    """
    c = np.asarray(corners_norm, np.float32).reshape(4, 2)
    c = np.clip(c, 0.0, 1.0 - 1e-3)
    px = c * size
    cells = np.clip(np.floor(px).astype(np.int64), 0, size - 1)
    off = (px - cells).astype(np.float32)
    sides = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
    sigma = max(1.0, float(sides.mean()) * size / sigma_div)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    hm = np.zeros((4, size, size), np.float32)
    for k in range(4):
        cx, cy = float(px[k, 0]), float(px[k, 1])
        hm[k] = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma * sigma))
        hm[k, cells[k, 1], cells[k, 0]] = 1.0
    return hm, off, cells


def augment_sample(img, corners, rng):
    """Random affine jitter plus photometric noise; leaves corners untouched on reject.

    The geometric step is accepted only if all four corners stay inside
    [0.02, 0.98], so targets never reference padding. Photometric ops (gain/bias,
    blur, gaussian noise, jpeg) preserve BGR order and the corner order.
    """
    s = img.shape[0]
    scale = float(rng.uniform(0.85, 1.15))
    tx = float(rng.uniform(-0.1, 0.1) * s)
    ty = float(rng.uniform(-0.1, 0.1) * s)
    m = np.array([[scale, 0, tx], [0, scale, ty]], np.float32)
    warped = cv2.warpAffine(img, m, (s, s), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    moved = corners * scale + np.array([tx / s, ty / s], np.float32)
    if np.all(moved >= 0.02) and np.all(moved <= 0.98):
        img, corners = warped, moved
    if rng.random() < 0.7:
        alpha, beta = float(rng.uniform(0.7, 1.3)), float(rng.uniform(-25, 25))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng.random() < 0.2:
        noise = rng.normal(0, 8, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY,
                                             int(rng.integers(40, 95))])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, corners.astype(np.float32)


class RegLumaDataset(Dataset):
    """Memmap-backed 64x64 crop cache -> ``(x, hm, off, cells)`` tensors.

    Augmentation is drawn from an rng seeded by ``(seed, epoch, index)``, so an
    epoch replays identically under any worker order and ``set_epoch`` is all
    that is needed to refresh it between epochs.
    """

    def __init__(self, cache_dir, input_size=SIZE, norm="minmax", augment=False,
                 limit=None, seed=0, sigma_div=SIGMA_DIV):
        self.dir = Path(cache_dir)
        self.images = np.load(self.dir / "images.npy", mmap_mode="r")
        self.labels = np.load(self.dir / "labels.npy")
        if len(self.images) != len(self.labels):
            raise ValueError(
                f"cache mismatch: {len(self.images)} images vs {len(self.labels)} labels")
        self.input_size = int(input_size)
        self.norm = norm
        self.augment = augment
        self.seed = int(seed)
        self.epoch = 0
        self.sigma_div = float(sigma_div)
        if limit:
            self.images = self.images[:limit]
            self.labels = self.labels[:limit]

    def __len__(self):
        return len(self.labels)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, idx):
        img = np.asarray(self.images[idx]).copy()
        corners = np.asarray(self.labels[idx], np.float32).copy()
        if self.augment:
            rng = np.random.default_rng(
                (self.seed * 1000003 + self.epoch * 100003 + idx) % (2 ** 32))
            img, corners = augment_sample(img, corners, rng)
        if self.input_size != img.shape[0]:
            img = cv2.resize(img, (self.input_size, self.input_size),
                             interpolation=cv2.INTER_LINEAR)
        hm, off, cells = encode_targets(corners, self.input_size, self.sigma_div)
        x = normalize_crop(img, self.norm).transpose(2, 0, 1)
        return (torch.from_numpy(np.ascontiguousarray(x)).float(),
                torch.from_numpy(hm), torch.from_numpy(off),
                torch.from_numpy(cells))
