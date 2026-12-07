import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from cr64.loss import focal_loss, offset_loss
from cr64.model import Cr64Net

E1_CKPT = Path(__file__).resolve().parents[1] / "runs/cr64_64/best.pth"


def test_model_shapes_and_budget():
    net = Cr64Net().eval()
    with torch.no_grad():
        hm, off = net(torch.zeros(2, 3, 64, 64))
    assert hm.shape == (2, 4, 64, 64) and off.shape == (2, 8, 64, 64)
    n = sum(p.numel() for p in net.parameters())
    assert 150_000 < n < 400_000


def test_width_half_shapes_and_budget():
    """Width 0.5 halves every channel: quarter the params, same heads."""
    net = Cr64Net(width=0.5).eval()
    with torch.no_grad():
        hm, off = net(torch.zeros(2, 3, 64, 64))
    assert hm.shape == (2, 4, 64, 64) and off.shape == (2, 8, 64, 64)
    n = sum(p.numel() for p in net.parameters())
    assert 40_000 < n < 150_000, n
    # fuse input is stage2 + refine, so 24 + 32 at width 0.5.
    assert net.fuse[0].in_channels == 56


# The pre-width E1 model, frozen: width=1.0 has to reproduce these keys and
# shapes exactly so runs/cr64_64/best.pth keeps loading.
PRE_CHANGE_SIGNATURE = (
    ("stem.0.weight", (24, 3, 3, 3)),
    ("stem.1.weight", (24,)),
    ("stem.1.bias", (24,)),
    ("stem.1.running_mean", (24,)),
    ("stem.1.running_var", (24,)),
    ("stem.1.num_batches_tracked", ()),
    ("stage2.0.weight", (48, 24, 3, 3)),
    ("stage2.1.weight", (48,)),
    ("stage2.1.bias", (48,)),
    ("stage2.1.running_mean", (48,)),
    ("stage2.1.running_var", (48,)),
    ("stage2.1.num_batches_tracked", ()),
    ("stage3.0.weight", (64, 48, 3, 3)),
    ("stage3.1.weight", (64,)),
    ("stage3.1.bias", (64,)),
    ("stage3.1.running_mean", (64,)),
    ("stage3.1.running_var", (64,)),
    ("stage3.1.num_batches_tracked", ()),
    ("refine.0.0.weight", (64, 64, 3, 3)),
    ("refine.0.1.weight", (64,)),
    ("refine.0.1.bias", (64,)),
    ("refine.0.1.running_mean", (64,)),
    ("refine.0.1.running_var", (64,)),
    ("refine.0.1.num_batches_tracked", ()),
    ("refine.1.0.weight", (64, 64, 3, 3)),
    ("refine.1.1.weight", (64,)),
    ("refine.1.1.bias", (64,)),
    ("refine.1.1.running_mean", (64,)),
    ("refine.1.1.running_var", (64,)),
    ("refine.1.1.num_batches_tracked", ()),
    ("up4.0.weight", (64, 64, 3, 3)),
    ("up4.1.weight", (64,)),
    ("up4.1.bias", (64,)),
    ("up4.1.running_mean", (64,)),
    ("up4.1.running_var", (64,)),
    ("up4.1.num_batches_tracked", ()),
    ("fuse.0.weight", (64, 112, 3, 3)),
    ("fuse.1.weight", (64,)),
    ("fuse.1.bias", (64,)),
    ("fuse.1.running_mean", (64,)),
    ("fuse.1.running_var", (64,)),
    ("fuse.1.num_batches_tracked", ()),
    ("up2.0.weight", (64, 64, 3, 3)),
    ("up2.1.weight", (64,)),
    ("up2.1.bias", (64,)),
    ("up2.1.running_mean", (64,)),
    ("up2.1.running_var", (64,)),
    ("up2.1.num_batches_tracked", ()),
    ("up1.0.weight", (64, 64, 3, 3)),
    ("up1.1.weight", (64,)),
    ("up1.1.bias", (64,)),
    ("up1.1.running_mean", (64,)),
    ("up1.1.running_var", (64,)),
    ("up1.1.num_batches_tracked", ()),
    ("head_hm.weight", (4, 64, 1, 1)),
    ("head_hm.bias", (4,)),
    ("head_off.weight", (8, 64, 1, 1)),
    ("head_off.bias", (8,)),
)


def test_width_default_matches_pre_change_signature():
    """The width parameter must be a no-op at 1.0: the E1 checkpoint loads."""
    sd = Cr64Net().state_dict()
    assert tuple((k, tuple(v.shape)) for k, v in sd.items()) == PRE_CHANGE_SIGNATURE
    assert len(sd) == 58


def test_width_default_loads_e1_checkpoint():
    """width=1.0 must strictly load the trained E1 checkpoint, key for key.

    Skipped when the run tree is absent (runs/ is not committed), so a fresh
    clone still exercises the frozen signature test above.
    """
    if not E1_CKPT.exists():
        pytest.skip(f"E1 checkpoint not present at {E1_CKPT}")
    ckpt = torch.load(E1_CKPT, map_location="cpu")
    net = Cr64Net(width=1.0)
    net.load_state_dict(ckpt)  # strict: same keys, same shapes, nothing missing
    assert tuple((k, tuple(v.shape)) for k, v in net.state_dict().items()) == \
        tuple((k, tuple(v.shape)) for k, v in ckpt.items())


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
