import math

import torch
import torch.nn as nn

from cr64.loss import focal_loss, offset_loss
from cr64.model import Cr64Net


def test_model_shapes_and_budget():
    net = Cr64Net().eval()
    with torch.no_grad():
        hm, off = net(torch.zeros(2, 3, 64, 64))
    assert hm.shape == (2, 4, 64, 64) and off.shape == (2, 8, 64, 64)
    n = sum(p.numel() for p in net.parameters())
    assert 150_000 < n < 400_000


def test_model_accepts_96():
    net = Cr64Net().eval()
    with torch.no_grad():
        hm, off = net(torch.zeros(1, 3, 96, 96))
    assert hm.shape == (1, 4, 96, 96) and off.shape == (1, 8, 96, 96)


def test_model_uses_only_onnx_friendly_layers():
    """No ConvTranspose (nor any other op outside Conv/BN/ReLU/Sequential)."""
    allowed = (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.Sequential, Cr64Net)
    for m in Cr64Net().modules():
        assert isinstance(m, allowed), type(m)


def test_losses_finite_and_better_on_truth():
    gt = torch.zeros(1, 4, 64, 64)
    gt[:, :, 20, 30] = 1.0
    truth = torch.log(gt / (1 - gt + 1e-9) + 1e-9)
    zeros = torch.zeros_like(gt)
    assert torch.isfinite(focal_loss(truth, gt))
    assert float(focal_loss(truth, gt)) < float(focal_loss(zeros, gt)) * 0.5

    # offset_loss reads the [B,8,S,S] logits, so the truth is built densely:
    # logit(0.5) = 0 at each corner cell, far below 0.5 everywhere else.
    cells = torch.tensor([[[30, 20]] * 4])
    gt_off = torch.full((1, 4, 2), 0.5)
    off_truth = torch.full((1, 8, 64, 64), -20.0)
    for k in range(4):
        off_truth[0, 2 * k:2 * k + 2, 20, 30] = 0.0
    assert float(offset_loss(off_truth, gt_off, cells)) < 1e-4


def test_offset_channel_k_matches_corner_k_and_xy_cell_order():
    # Corner k uses logits (2k, 2k+1) read at (row=cells[k,1], col=cells[k,0]),
    # with 2k holding x and 2k+1 holding y.
    cells = torch.tensor([[[30, 20], [10, 10], [5, 40], [60, 50]]])
    off_logits = torch.zeros(1, 8, 64, 64)
    off_logits[0, 4, 40, 5] = math.log(0.25 / 0.75)   # corner 2, x channel
    off_logits[0, 5, 40, 5] = math.log(0.75 / 0.25)   # corner 2, y channel
    gt_off = torch.full((1, 4, 2), 0.5)
    gt_off[0, 2] = torch.tensor([0.25, 0.75])
    assert float(offset_loss(off_logits, gt_off, cells)) < 1e-5
