"""Fully convolutional 64/96 corner net: two 1x1 heads on a light FPN decoder.

Every spatial mismatch is fixed with bilinear ``Resize`` (``F.interpolate``), so
the exported graph needs only Conv/BatchNorm/ReLU/Resize/Concat/1x1 and avoids
ConvTranspose, which the OpenCV 4.13 ONNX importer handles poorly. Heatmap
channel *k* and offset channels ``(2k, 2k+1)`` stay corner *c_k*, matching
``cr64.data.encode_targets``.

``width`` scales every channel off the ``width=1.0`` base, so a narrower net is
a drop-in variant rather than a different topology: ``width=1.0`` reproduces the
original state dict key-for-key, which keeps ``runs/cr64_64/best.pth`` loadable,
and ``width=0.5`` cuts the arithmetic to roughly a quarter at the same head grid.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# width=1.0 channel counts, one per conv stage: stem, stage2, stage3, refine
# (both blocks), up4, fuse, up2, up1. The fuse input is derived (stage2 + up4).
BASE_CHANNELS = (24, 48, 64, 64, 64, 64, 64, 64)


def _cbr(cin, cout, k=3, s=1):
    """Conv -> BatchNorm -> ReLU block (no bias, BN carries the shift)."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def _channels(width):
    """Scale ``BASE_CHANNELS`` by ``width``, floored at 8 channels per stage."""
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    return tuple(max(8, int(round(base * width))) for base in BASE_CHANNELS)


class Cr64Net(nn.Module):
    """``[B,3,S,S]`` BGR crop (channel 0 = blue, as in ``cr64.data``) -> logits.

    Both heads sit at input resolution: ``hm_logits [B,4,S,S]`` and
    ``off_logits [B,8,S,S]`` for S = 64 (default) or 96. At ``width=1.0`` the
    net is ~289k parameters (150k-400k budget); ``width=0.5`` is ~73k.
    """

    def __init__(self, width=1.0):
        super().__init__()
        (c_stem, c_stage2, c_stage3, c_refine, c_up4,
         c_fuse, c_up2, c_up1) = _channels(width)
        self.width = float(width)
        self.stem = _cbr(3, c_stem, 3, 2)
        self.stage2 = _cbr(c_stem, c_stage2, 3, 2)
        self.stage3 = _cbr(c_stage2, c_stage3, 3, 2)
        self.refine = nn.Sequential(_cbr(c_stage3, c_refine),
                                    _cbr(c_refine, c_refine))
        self.up4 = _cbr(c_refine, c_up4)
        self.fuse = _cbr(c_stage2 + c_up4, c_fuse)
        self.up2 = _cbr(c_fuse, c_up2)
        self.up1 = _cbr(c_up2, c_up1)
        self.head_hm = nn.Conv2d(c_up1, 4, 1)
        self.head_off = nn.Conv2d(c_up1, 8, 1)

    def forward(self, x):
        f2 = self.stage2(self.stem(x))
        f3 = self.stage3(f2)
        f = self.refine(f3)
        f = self.up4(F.interpolate(f, scale_factor=2, mode="bilinear",
                                   align_corners=False))
        f = self.fuse(torch.cat([f, f2], dim=1))
        f = self.up2(F.interpolate(f, scale_factor=2, mode="bilinear",
                                   align_corners=False))
        f = self.up1(F.interpolate(f, scale_factor=2, mode="bilinear",
                                   align_corners=False))
        return self.head_hm(f), self.head_off(f)
