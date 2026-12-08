"""Corner heatmap targets and the weighted MSE from the published recipe.

One heatmap, not four channels: the four corners share a single 64x64 map, so
the corners are encoded as the sum of four isotropic Gaussians with covariance
``10*I`` (std ~3.16 px), placed at ``corner * 63`` - the paper's pixel-center
grid - and the sum is min-max normalized to ``[0,1]``.
"""

import numpy as np
import torch

GRID = 64
SIGMA2 = 10.0


def corner_targets(corners, size=GRID, sigma2=SIGMA2):
    """Normalized ``[4,2]`` corners -> min-max target ``float32[1,size,size]``.

    Each Gaussian is ``exp(-d^2 / (2*sigma2))`` on the integer pixel grid, with
    the corner at ``corner * (size-1)``, so a corner on a pixel center peaks at
    exactly 1.0. The four maps are summed and the sum is min-max normalized, so
    ``max == 1`` and ``min == 0`` for four distinct corners. The input must be
    exactly ``[4,2]``; anything else raises instead of being silently reshaped.
    """
    if isinstance(corners, torch.Tensor):
        corners = corners.detach().cpu().numpy()
    c = np.asarray(corners, np.float32)
    if c.shape != (4, 2):
        raise ValueError(f"corners must have shape (4, 2), got {c.shape}")
    size = int(size)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    acc = np.zeros((size, size), np.float32)
    for cx, cy in c * float(size - 1):
        acc += np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * float(sigma2)))
    lo, hi = float(acc.min()), float(acc.max())
    acc = (acc - lo) / max(hi - lo, 1e-12)
    return torch.from_numpy(acc[None])


def weighted_mse(target, pred):
    """``mean((target - pred)^2 * (9*target + 1))`` over every element.

    Weighting the corners 10x over the background is the published trick that
    keeps a mostly-empty heatmap from washing the regression out.
    """
    target = torch.as_tensor(target)
    pred = torch.as_tensor(pred)
    return torch.mean((target - pred) ** 2 * (9.0 * target + 1.0))
