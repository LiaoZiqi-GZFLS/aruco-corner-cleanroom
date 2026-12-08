"""Clean-room implementation of the published DeepArUco++ corner core.

The package re-implements the paper's corner stage from its published
architecture and hyperparameters: a 4-level U-Net regressing one 64x64 corner
heatmap, a summed-Gaussian target trained with a weighted MSE, and a blob-based
decoder with an area gate. It contains no code, weights or exports from
DeepArUco / DeepArUco++.
"""

__version__ = "0.1.0"
