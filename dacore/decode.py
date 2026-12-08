"""Heatmap post-processing: blob peaks, weighted centroids, ordering, mapping.

Independent implementation of the published decode: min-max normalize the
single-channel heatmap, invert it to ``255*(1-h)`` so the peaks are dark blobs,
run ``cv2.SimpleBlobDetector`` with the 60-90 px area gate, keep the four blobs
carrying the most heatmap mass and take each one's heatmap-weighted centroid
inside its blob circle. Fewer than four blobs rejects the crop. The four
centroids are ordered top-most then clockwise and can be mapped back to image
pixels with the pixel-center ``-0.5`` shift.

The blob detector is configured the way the published demo configures it: only
``blobColor = 0`` (dark) and the 60-90 px area band are set. Every other
``SimpleBlobDetector_Params`` field keeps the OpenCV default, so the detector
still gates on colour, circularity, convexity and inertia and still sweeps
thresholds 50..220 in steps of 10 with ``minRepeatability = 2`` and
``minDistBetweenBlobs = 10``. The area band therefore only bites at the upper
thresholds (the dark region grows as the threshold rises): a synthetic
sigma-3.16 Gaussian peak sits below 60 px at low thresholds and measures about
78 px inside the band, i.e. the published 75 px nominal area.
"""

import cv2
import numpy as np
import torch

# 75 px nominal area +-20%: the published blob area gate.
MIN_BLOB_AREA = 60.0
MAX_BLOB_AREA = 90.0
# Half-pixel correction between crop-normalized corners and pixel centers, the
# same convention cr64 uses (a point at crop u=0 is the center of pixel X1).
PIXEL_CENTER_SHIFT = -0.5


def _as_map(heatmap):
    """Any ``[1,S,S]`` / ``[S,S]`` / ``[S,S,1]`` array or tensor -> float32 2D."""
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.detach().cpu().numpy()
    a = np.squeeze(np.asarray(heatmap, np.float32))
    if a.ndim != 2:
        raise ValueError(f"expected a 2D heatmap, got shape {a.shape}")
    return a


def _normalized(a):
    """Min-max to [0,1]; ``None`` when the map is flat or non-finite."""
    if not np.isfinite(a).all():
        return None
    lo, hi = float(a.min()), float(a.max())
    if hi - lo <= 1e-9:
        return None
    return (a - lo) / (hi - lo)


def _blob_params():
    """Published blob settings: dark blobs, 60-90 px area, OpenCV otherwise.

    Only ``blobColor`` and the area band are set; circularity, convexity and
    inertia filters, the 50/220/10 threshold sweep, ``minRepeatability = 2`` and
    ``minDistBetweenBlobs = 10`` all stay at their OpenCV defaults, matching the
    published demo.
    """
    params = cv2.SimpleBlobDetector_Params()
    params.blobColor = 0
    params.minArea = MIN_BLOB_AREA
    params.maxArea = MAX_BLOB_AREA
    return params


def _detect_blobs(inverted):
    """Dark blobs in the inverted heatmap."""
    return cv2.SimpleBlobDetector_create(_blob_params()).detect(inverted)


def _blob_mask(xs, ys, keypoint):
    """Pixels inside the keypoint's blob circle; at least its center pixel."""
    r = max(float(keypoint.size) / 2.0, 0.5)
    m = (xs - float(keypoint.pt[0])) ** 2 + (ys - float(keypoint.pt[1])) ** 2 <= r * r
    if not m.any():
        col = int(np.clip(round(keypoint.pt[0]), 0, xs.shape[1] - 1))
        row = int(np.clip(round(keypoint.pt[1]), 0, ys.shape[0] - 1))
        m[row, col] = True
    return m


def order_corners(quad):
    """``[4,2]`` corners -> top-most corner first, then clockwise.

    Clockwise is measured in image coordinates (y down), so the order runs
    top-most, right-most, bottom-most, left-most for a square marker.
    """
    q = np.asarray(quad, np.float32).reshape(4, 2)
    center = q.mean(axis=0)
    angle = np.arctan2(q[:, 0] - center[0], -(q[:, 1] - center[1]))
    order = np.argsort(angle, kind="stable")
    top = int(np.lexsort((q[:, 0], q[:, 1]))[0])
    start = int(np.flatnonzero(order == top)[0])
    order = np.concatenate([order[start:], order[:start]])
    return q[order].astype(np.float32)


def heatmap_to_corners(heatmap):
    """``[1,S,S]`` heatmap -> ordered ``float32[4,2]`` crop-normalized corners.

    Normalizes, inverts, finds the dark blobs, ranks them by heatmap mass inside
    their circle and returns the four weighted centroids:
    ``sum(h*c) / (sum(h)*(W-1))`` and ``sum(h*r) / (sum(h)*(H-1))``. Returns
    ``None`` for a flat map or fewer than four blobs.
    """
    norm = _normalized(_as_map(heatmap))
    if norm is None:
        return None
    h, w = norm.shape
    inverted = np.clip(np.rint(255.0 * (1.0 - norm)), 0, 255).astype(np.uint8)
    keypoints = _detect_blobs(inverted)
    if len(keypoints) < 4:
        return None
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    blobs = [(_blob_mask(xs, ys, kp), kp) for kp in keypoints]
    masses = [float(norm[m].sum()) for m, _ in blobs]
    keep = sorted(range(len(blobs)), key=lambda i: masses[i], reverse=True)[:4]
    corners = np.zeros((4, 2), np.float32)
    for j, i in enumerate(keep):
        weighted = norm * blobs[i][0]
        total = float(weighted.sum())
        if total <= 0.0:
            return None
        corners[j, 0] = float((weighted * xs).sum()) / (total * (w - 1))
        corners[j, 1] = float((weighted * ys).sum()) / (total * (h - 1))
    return order_corners(corners)


def map_quad(rect, quad):
    """Crop-normalized ``[4,2]`` -> image pixel centers.

    ``rect`` is ``(x, y, w, h)`` in image pixels; the mapping adds the crop
    origin and the fixed ``-0.5`` px pixel-center shift, matching cr64.
    """
    x, y, w, h = rect
    q = np.asarray(quad, np.float32).reshape(4, 2)
    return np.stack([x + q[:, 0] * w + PIXEL_CENTER_SHIFT,
                     y + q[:, 1] * h + PIXEL_CENTER_SHIFT],
                    axis=1).astype(np.float32)
