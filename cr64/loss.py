"""Penalty-reduced focal loss on heatmaps plus peak-cell offset L1.

Both terms are plain tensor arithmetic, so training needs no extra dependency
and the two losses stay usable outside the train loop.
"""

import torch


def focal_loss(hm_logits, gt_hm):
    """Corner focal loss: positives are the exact Gaussian peaks.

    A pixel counts as positive only where the ground-truth heatmap reaches its
    per-channel maximum *and* exceeds 0.99, which is exactly the peak cell that
    ``encode_targets`` pins to 1.0. Normalizing by the positive count (floored at
    1) keeps the loss comparable across batches and lets an empty sample return
    0 instead of NaN.
    """
    prob = torch.sigmoid(hm_logits).clamp(1e-4, 1 - 1e-4)
    pos = ((gt_hm >= gt_hm.amax(dim=(-1, -2), keepdim=True)) & (gt_hm > 0.99))
    pos = pos.float()
    neg = 1.0 - pos
    pos_loss = -torch.log(prob) * torch.pow(1 - prob, 2) * pos
    neg_loss = (-torch.log(1 - prob) * torch.pow(prob, 2)
                * torch.pow(1 - gt_hm, 4) * neg)
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


def offset_loss(off_logits, gt_off, cells):
    """L1 on the sigmoid offsets at each corner's peak cell only.

    ``cells`` is ``[B,4,2]`` in ``(x, y)`` = ``(col, row)`` order, so channel pair
    ``(2k, 2k+1)`` of corner *k* is read at ``[row=cells[k,1], col=cells[k,0]]``.
    Averaging per corner then over the four corners matches the decoder, which
    rebuilds ``(cells + offset) / size`` per corner channel.
    """
    off = torch.sigmoid(off_logits)
    b = torch.arange(off.shape[0], device=off.device)
    total = off.new_zeros(())
    for k in range(4):
        r = cells[:, k, 1].long()
        c = cells[:, k, 0].long()
        pred = torch.stack([off[b, 2 * k, r, c], off[b, 2 * k + 1, r, c]], dim=1)
        total = total + (pred - gt_off[:, k]).abs().mean()
    return total / 4.0
