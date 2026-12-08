"""Reg64 cache dataset with geometric and photometric augmentation.

Reads the shared ``cache/reg64/{train,valid}`` arrays (uint8 BGR ``[N,64,64,3]``
and float32 ``[N,4,2]`` normalized corners c1..c4). Each crop is min-max
normalized on its own, as in the published inference pipeline, and paired with
the single summed-Gaussian heatmap from ``dacore.targets``.

Geometric augmentation is a quarter-turn rotation plus independent horizontal /
vertical flips; the corners are transformed by the same maps, so their order and
identity never change. Photometric augmentation is brightness/contrast, a light
blur and gaussian noise. Both draw from an rng seeded by
``(seed, epoch, index)``, so one epoch replays identically and ``set_epoch`` is
all a trainer needs to refresh the stream between epochs.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from dacore.targets import corner_targets

SIZE = 64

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
    """Brightness/contrast, a light blur and additive noise; uint8 in, uint8 out."""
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
        if self.augment:
            rng = np.random.default_rng(
                (self.seed * 1000003 + self.epoch * 100003 + idx) % (2 ** 32))
            img, corners = augment_geometry(img, corners, rng)
            img = augment_photometric(img, rng)
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size),
                             interpolation=cv2.INTER_LINEAR)
        x = minmax_crop(img).transpose(2, 0, 1)
        y = corner_targets(corners, self.size)
        return (torch.from_numpy(np.ascontiguousarray(x)).float(),
                torch.from_numpy(np.ascontiguousarray(y)).float())
