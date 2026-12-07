"""Fully convolutional 64/96 corner net: two 1x1 heads on a light FPN decoder.

Every spatial mismatch is fixed with bilinear ``Resize`` (``F.interpolate``), so
the exported graph needs only Conv/BatchNorm/ReLU/Resize/Concat/1x1 and avoids
ConvTranspose, which the OpenCV 4.13 ONNX importer handles poorly. Heatmap
channel *k* and offset channels ``(2k, 2k+1)`` stay corner *c_k*, matching
``cr64.data.encode_targets``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cbr(cin, cout, k=3, s=1):
    """Conv -> BatchNorm -> ReLU block (no bias, BN carries the shift)."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Cr64Net(nn.Module):
    """``[B,3,S,S]`` BGR crop (channel 0 = blue, as in ``cr64.data``) -> logits.

    Both heads sit at input resolution: ``hm_logits [B,4,S,S]`` and
    ``off_logits [B,8,S,S]`` for S = 64 (default) or 96. Total size is ~289k
    parameters, inside the 150k-400k budget.
    """

    def __init__(self):
        super().__init__()
        self.stem = _cbr(3, 24, 3, 2)
        self.stage2 = _cbr(24, 48, 3, 2)
        self.stage3 = _cbr(48, 64, 3, 2)
        self.refine = nn.Sequential(_cbr(64, 64), _cbr(64, 64))
        self.up4 = _cbr(64, 64)
        self.fuse = _cbr(112, 64)
        self.up2 = _cbr(64, 64)
        self.up1 = _cbr(64, 64)
        self.head_hm = nn.Conv2d(64, 4, 1)
        self.head_off = nn.Conv2d(64, 8, 1)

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
