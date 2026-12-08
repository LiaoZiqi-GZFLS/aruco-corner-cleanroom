"""U-Net heatmap regressor: 4 levels, 8/16/32/64 filters, 128 bottleneck.

Implemented from the published architecture facts only (two 3x3 conv + ReLU per
level, 2x2 max-pool down, 3x3 stride-2 transposed conv plus ReLU up, skip
concat, 1x64x64 sigmoid output) and deliberately without BatchNorm, which is the
paper's default. At the published widths the model lands at 540,281 parameters.
"""

import torch
import torch.nn as nn


def _block(cin, cout):
    """Two 3x3 same-padded convs with a ReLU after each (no normalization)."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


def _up(cin, cout):
    """3x3 stride-2 transposed conv plus the post-upsample ReLU.

    The reference ``unet_upsample`` declares its transposed convs with
    ``activation='relu'``, so the activation sits between the upsample and the
    skip concat. The pair is returned unpacked instead of wrapped in one module
    because a wrapper would rename the parameters away from the historical
    ``upN.weight`` / ``upN.bias`` keys, and a ReLU carries no parameters anyway.
    """
    return (nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1,
                               output_padding=1),
            nn.ReLU(inplace=True))


class DaCoreUNet(nn.Module):
    """``[B,3,64,64]`` BGR crop -> ``[B,1,64,64]`` sigmoid heatmap.

    Four encoder levels (8/16/32/64 filters) each ending in a 2x2 max-pool, a
    128-channel bottleneck, then four decoder levels that upsample with a 3x3
    stride-2 transposed conv, concatenate the matching skip and run two 3x3
    convs. The output is a single min-max-normalizable heatmap shared by all
    four corners, as in the paper.
    """

    def __init__(self, base=8):
        super().__init__()
        c1, c2, c3, c4, c5 = base, 2 * base, 4 * base, 8 * base, 16 * base
        self.enc1 = _block(3, c1)
        self.enc2 = _block(c1, c2)
        self.enc3 = _block(c2, c3)
        self.enc4 = _block(c3, c4)
        self.pool1 = nn.MaxPool2d(2)
        self.pool2 = nn.MaxPool2d(2)
        self.pool3 = nn.MaxPool2d(2)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = _block(c4, c5)
        self.up4, self.relu4 = _up(c5, c4)
        self.dec4 = _block(2 * c4, c4)
        self.up3, self.relu3 = _up(c4, c3)
        self.dec3 = _block(2 * c3, c3)
        self.up2, self.relu2 = _up(c3, c2)
        self.dec2 = _block(2 * c2, c2)
        self.up1, self.relu1 = _up(c2, c1)
        self.dec1 = _block(2 * c1, c1)
        self.head = nn.Conv2d(c1, 1, 3, padding=1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        s4 = self.enc4(self.pool3(s3))
        b = self.bottleneck(self.pool4(s4))
        d = self.dec4(torch.cat([self.relu4(self.up4(b)), s4], dim=1))
        d = self.dec3(torch.cat([self.relu3(self.up3(d)), s3], dim=1))
        d = self.dec2(torch.cat([self.relu2(self.up2(d)), s2], dim=1))
        d = self.dec1(torch.cat([self.relu1(self.up1(d)), s1], dim=1))
        return torch.sigmoid(self.head(d))
