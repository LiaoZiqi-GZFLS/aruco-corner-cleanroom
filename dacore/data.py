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
color augmentations. On the default path the shadow planes come from a pool
built once from a seeded rng; the per-item rng is seeded by
``(seed, epoch, index)``, so one epoch replays identically and ``set_epoch`` is
all a trainer needs to refresh the stream. The validation path is min-max only.

``ReferenceDrawDataset`` is the published *draw schedule* around the same
per-crop path: the trainer builds ``ceil(N / batch_size)`` batches per epoch and
indexes ``crops[i % ceil(N / batch_size)]``, so one epoch touches only the first
``ceil(N / batch_size)`` entries of a permutation drawn once at init and samples
each of them ``batch_size`` times. There is no per-epoch reshuffle; the per-draw
rng is keyed by ``(seed, epoch, draw)``. It also uses the published growing
``ShadowCache`` for its 0.5 shadow draws instead of the 512-plane pool, so the
plane supply matches the reference: one new plane per cache miss, reused by
index afterwards, growing across epochs (per worker).

Like the published ``hmap_gen``, it builds the heatmaps once in ``__init__`` for
the unique subset the schedule can reach and then applies the same
``np.rot90``/flips to the cached map next to the crop, so a draw never re-runs
the Gaussians. That is what keeps the 103,872-draw reference epoch feasible.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from dacore.shadows import ShadowCache, augment_shadow, shadow_pattern
from dacore.targets import corner_targets

SIZE = 64

# The default (epoch-shuffle) path pre-draws a fixed pool per dataset: the
# published growing cache is used by ``ReferenceDrawDataset`` instead.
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


def shadow_pool(size, seed, count=SHADOW_POOL):
    """``count`` shadow planes drawn from a stream derived from ``seed``.

    The stream is disjoint from any per-item ``(seed, epoch, draw)`` stream, so
    the pool is identical in every worker and process of a run.
    """
    rng = np.random.default_rng((int(seed) * 2654435761 + 12345) % (2 ** 32))
    return np.stack([shadow_pattern(size, size, rng)
                     for _ in range(int(count))]).astype(np.float32)


def item_rng(seed, epoch, draw):
    """The augmentation stream of one draw: ``(seed, epoch, draw)`` hashed.

    A tuple seed goes through numpy's ``SeedSequence``, so two different
    ``(epoch, draw)`` pairs cannot collide the way a linear mix of the three
    integers can (``100003 * 1`` equals a plain draw index of the same size).
    """
    return np.random.default_rng([int(seed), int(epoch), int(draw)])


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


def sample(img, corners, size, rng=None, shadows=None):
    """One cached crop -> ``(x[3,S,S], target[1,S,S])``.

    ``rng=None`` is the clean path: min-max only. Otherwise the order is
    min-max, geometry, then a 50% shadow multiply (``shadows`` is a
    ``ShadowCache`` or a fixed pool), clipped to ``[0,1]``; the target is
    rebuilt from the moved corners.
    """
    corners = np.asarray(corners, np.float32).reshape(4, 2).copy()
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    x = minmax_crop(img)
    if rng is not None:
        x, corners = augment_geometry(x, corners, rng)
        if shadows is not None:
            x = augment_shadow(x, rng, shadows)
        x = np.clip(x, 0.0, 1.0)
    y = corner_targets(corners, size)  # already a float32 tensor
    return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float(),
            y)


class DaCoreDataset(Dataset):
    """Memmap-backed 64x64 crop cache -> ``(x[3,S,S], target[1,S,S])`` tensors.

    One item per cached crop, visited once per epoch. The trainer decides the
    visiting order; ``set_epoch`` only refreshes the augmentation stream.
    """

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
        self.shadows = shadow_pool(self.size, self.seed) if self.augment else None
        if limit:
            self.images = self.images[:limit]
            self.labels = self.labels[:limit]

    def __len__(self):
        return len(self.labels)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, idx):
        img = np.asarray(self.images[idx]).copy()
        rng = item_rng(self.seed, self.epoch, idx) if self.augment else None
        return sample(img, self.labels[idx], self.size, rng, self.shadows)


class ReferenceDrawDataset(Dataset):
    """The published draw schedule: ``L = ceil(N/B)`` crops re-drawn ``B`` times.

    The reference generator reports ``ceil(N/B)`` batches and indexes
    ``crops[i % ceil(N/B)]``, so an epoch only ever sees the first ``L`` entries
    of a permutation drawn once at init, each sampled ``B`` times, and the order
    never changes between epochs. Item ``draw`` therefore reads cache row
    ``order[draw % L]``; its augmentation stream is keyed by
    ``(seed, epoch, draw)``, so the ``B`` copies of one crop are augmented
    independently. Shadow planes come from the growing ``ShadowCache``, which is
    stateful across epochs like the reference's: a replayed draw is only exact
    while its ``p_num`` still misses, and reuses a cached plane once the cache
    has grown past it. The same class drives valid in reference mode (augmented,
    same schedule, ``seed + 1``).

    Targets are precomputed once for the ``L`` reachable crops (``[L,1,S,S]``
    float32) and re-mapped with the crop, as ``hmap_gen`` does; a draw only
    rotates/flips the cached map, never rebuilds the Gaussians.
    """

    def __init__(self, cache_dir, batch_size, augment=True, seed=0, epoch=0,
                 size=SIZE, limit=None):
        self.dir = Path(cache_dir)
        self.images = np.load(self.dir / "images.npy", mmap_mode="r")
        self.labels = np.load(self.dir / "labels.npy")
        if len(self.images) != len(self.labels):
            raise ValueError(
                f"cache mismatch: {len(self.images)} images vs "
                f"{len(self.labels)} labels")
        # ``--limit`` truncates the pool before L, exactly as the reference sees
        # whatever dataset it was handed.
        if limit:
            self.images = self.images[:limit]
            self.labels = self.labels[:limit]
        self.size = int(size)
        self.batch_size = int(batch_size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.n = len(self.labels)
        self.length = math.ceil(self.n / self.batch_size)
        # Drawn once: the reference shuffles at init and never again, so the
        # epoch here changes augmentation only, never the crop order.
        self.order = np.random.default_rng(self.seed).permutation(self.n)
        self.unique = self.order[:self.length]
        # The published ``hmap_gen`` builds every heatmap once in ``__init__``
        # and then rotates/flips the cached map with the crop, instead of
        # re-running the Gaussians per draw. Only the ``L`` crops the schedule
        # can reach need a map: ~54 MB on train, ~13 MB on valid at batch 32.
        self.targets = np.empty((self.length, 1, self.size, self.size),
                                np.float32)
        for i, idx in enumerate(self.unique):
            self.targets[i] = corner_targets(self.labels[int(idx)],
                                             self.size).numpy()
        # The published growing cache: empty at init, one plane appended per
        # miss, reused by ``p_num - 1`` afterwards. Each worker grows its own.
        self.shadows = ShadowCache(self.size) if self.augment else None

    def __len__(self):
        return self.length * self.batch_size

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def cache_index(self, draw):
        """Cache row behind item ``draw``: the reference's ``i % L``."""
        return int(self.unique[int(draw) % self.length])

    def __getitem__(self, draw):
        """One draw: cached crop -> min-max, cached map -> same geometry.

        The image plane rotates about axes ``(0, 1)`` and the ``[C,S,S]`` map
        about ``(1, 2)``, which is the one physical rotation ``hmap_gen`` gives
        both; the horizontal flip maps the image's width axis to the map's last
        axis and the vertical flip to its second-last. The 50% shadow lands on
        the image only, after the geometry, and is clipped; the map is never
        re-normalized.
        """
        i = int(draw) % self.length
        img = np.array(self.images[int(self.unique[i])])
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size),
                             interpolation=cv2.INTER_LINEAR)
        x = minmax_crop(img)
        target = self.targets[i].copy()
        if self.augment:
            rng = item_rng(self.seed, self.epoch, draw)
            k = int(rng.integers(0, 4))
            if k:
                x = np.rot90(x, k, axes=(0, 1))
                target = np.rot90(target, k, axes=(1, 2))
            if rng.random() < 0.5:
                x = np.flip(x, axis=1)
                target = np.flip(target, axis=2)
            if rng.random() < 0.5:
                x = np.flip(x, axis=0)
                target = np.flip(target, axis=1)
            # ``shadows=None`` is the clean twin: no supply, no shadow draw.
            if self.shadows is not None:
                x = augment_shadow(x, rng, self.shadows)
            x = np.clip(x, 0.0, 1.0)
        # rot90/flip are views: copy into a contiguous buffer before handing the
        # tensors over, and keep the channel order (BGR) untouched.
        return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(target)))
