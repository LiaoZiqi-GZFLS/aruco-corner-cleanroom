"""Reg64 cache dataset with the published augmentation order.

Reads the shared ``cache/reg64/{train,valid}`` arrays (uint8 BGR ``[N,64,64,3]``
and float32 ``[N,4,2]`` normalized corners c1..c4). Each crop is min-max
normalized on its own, as in the published inference pipeline, and paired with
the single summed-Gaussian heatmap from ``dacore.targets``.

The train path replays the paper's trainer step for step:

1. min-max normalize the crop;
2. quarter-turn rotation plus independent horizontal / vertical flips, with the
   corners moved by the same maps so their order and identity never change;
3. multiply by a shadow plane with probability 0.5 (``dacore.shadows``) and clip
   to ``[0, 1]``, and *not* re-normalize afterwards.

Normalizing first is what makes the shadow meaningful: the background is 0
before the multiply, so only the marker content is re-lit, and a factor above 1
can brighten instead of being normalized away. ``augment_photometric`` (a
brightness/blur/noise stack) is kept for callers and tests but is deliberately
not part of this path - the cache already carries the dataset-level luma/blur
color augmentations. The shadow planes come from a pool built once from a
seeded rng; the per-item rng is seeded by ``(seed, epoch, index)``, so one epoch
replays identically and ``set_epoch`` is all a trainer needs to refresh the
stream. The validation path is min-max only.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from dacore.shadows import augment_shadow, shadow_pattern
from dacore.targets import corner_targets

SIZE = 64

# Shadow planes are pre-drawn once per dataset: the paper draws one per crop,
# and a few hundred distinct planes bracket that without the per-item cost of a
# fractal-noise build inside a worker.
SHADOW_POOL = 512

# cv2.rotate codes for k quarter-turns clockwise; the corner map below applies
# the identical rotation to (x, y): (x', y') = (1 - y, x).
_ROT_CODES = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180,
              cv2.ROTATE_90_COUNTERCLOCKWISE)


def minmax_crop(img):
    """uint8 crop -> float32 ``[H,W,3]`` in [0,1] rescaled by the crop range.

    The denominator is floored at 1e-6 so a constant crop becomes zeros instead
    of NaN/inf. Channel order is untouched (BGR end to end).
    """
    x = np.asarray(img).astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / max(hi - lo, 1e-6)


def augment_geometry(img, corners, rng):
    """Random quarter-turn + independent H/V flips, applied to image and corners.

    The corner mapping mirrors ``cv2.rotate`` / ``cv2.flip`` exactly, so a
    corner keeps sitting on its marker pixel and the c1..c4 order is preserved
    (the target is rebuilt from the moved corners, never permuted).
    """
    k = int(rng.integers(0, 4))
    if k:
        img = cv2.rotate(img, _ROT_CODES[k])
    c = np.asarray(corners, np.float32).reshape(4, 2).copy()
    for _ in range(k):
        c = np.stack([1.0 - c[:, 1], c[:, 0]], axis=1).astype(np.float32)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
        c[:, 0] = 1.0 - c[:, 0]
    if rng.random() < 0.5:
        img = cv2.flip(img, 0)
        c[:, 1] = 1.0 - c[:, 1]
    return img, c


def augment_photometric(img, rng):
    """Brightness/contrast, a light blur and additive noise; uint8 in, uint8 out.

    Kept for compatibility only: the paper's train path carries these at the
    dataset level and adds nothing but geometry plus a shadow, so
    ``DaCoreDataset`` no longer calls this.
    """
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.75, 1.25))
        beta = float(rng.uniform(-20, 20))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng.random() < 0.2:
        noise = rng.normal(0.0, 6.0, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


class DaCoreDataset(Dataset):
    """Memmap-backed 64x64 crop cache -> ``(x[3,S,S], target[1,S,S])`` tensors."""

    def __init__(self, cache_dir, size=SIZE, augment=False, seed=0, limit=None):
        self.dir = Path(cache_dir)
        self.images = np.load(self.dir / "images.npy", mmap_mode="r")
        self.labels = np.load(self.dir / "labels.npy")
        if len(self.images) != len(self.labels):
            raise ValueError(
                f"cache mismatch: {len(self.images)} images vs "
                f"{len(self.labels)} labels")
        self.size = int(size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = 0
        # Augmented datasets pre-draw their shadow planes from their own stream,
        # derived from the seed but disjoint from the per-item ``(seed, epoch,
        # index)`` stream, so the pool is identical in every worker and process.
        self.shadows = None
        if self.augment:
            pool_rng = np.random.default_rng(
                (self.seed * 2654435761 + 12345) % (2 ** 32))
            self.shadows = np.stack(
                [shadow_pattern(self.size, self.size, pool_rng)
                 for _ in range(SHADOW_POOL)]).astype(np.float32)
        if limit:
            self.images = self.images[:limit]
            self.labels = self.labels[:limit]

    def __len__(self):
        return len(self.labels)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, idx):
        img = np.asarray(self.images[idx]).copy()
        corners = np.asarray(self.labels[idx], np.float32).reshape(4, 2).copy()
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size),
                             interpolation=cv2.INTER_LINEAR)
        x = minmax_crop(img)
        if self.augment:
            rng = np.random.default_rng(
                (self.seed * 1000003 + self.epoch * 100003 + idx) % (2 ** 32))
            x, corners = augment_geometry(x, corners, rng)
            if self.shadows is not None:
                pattern = self.shadows[int(rng.integers(0, len(self.shadows)))]
                x = augment_shadow(x, rng, pattern)
            x = np.clip(x, 0.0, 1.0)
        y = corner_targets(corners, self.size)  # already a float32 tensor
        return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float(),
                y)
