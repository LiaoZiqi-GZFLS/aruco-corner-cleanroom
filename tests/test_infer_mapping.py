"""Crop-normalized -> image pixel-center mapping (the E14 half-pixel fix)."""

import numpy as np

from cr64.infer import PIXEL_CENTER_SHIFT, map_quad


def test_pixel_center_shift_is_minus_half():
    """The constant is the convention, not a tuning knob."""
    assert PIXEL_CENTER_SHIFT == -0.5


def test_map_quad_rect_corners_are_half_pixel_inside_the_crop_block():
    """The unit square maps to the pixel-center grid shifted by -0.5.

    This pins the convention (constant -0.5 on both axes), not which stage owns
    the half pixel: the crop resize inverse and the decoder's 0..63 destination
    grid are not separated here or in E14. Read as an example of the convention:
    the left border of a crop whose first pixel index is 100 maps to 99.5.
    """
    rect = (100, 50, 64, 32)
    q = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], np.float32)
    out = map_quad(rect, q)
    assert out.dtype == np.float32 and out.shape == (4, 2)
    assert np.allclose(out, [[99.5, 49.5], [163.5, 49.5],
                             [163.5, 81.5], [99.5, 81.5]])


def test_map_quad_interior_corner_and_image_origin():
    """A center-of-crop corner maps to the pixel-center coordinate, and a crop
    at the image origin keeps the shift (no clamping to 0)."""
    out = map_quad((10, 20, 20, 40), np.array([[0.5, 0.5]] * 4, np.float32))
    assert np.allclose(out, [[19.5, 39.5]] * 4)
    origin = map_quad((0, 0, 8, 8), np.zeros((4, 2), np.float32))
    assert np.allclose(origin, [[-0.5, -0.5]] * 4)


def test_map_quad_equals_the_previous_mapping_minus_half():
    """The fix is exactly a constant -0.5 px on both axes (no scale change)."""
    rng = np.random.default_rng(0)
    rect = (37, 11, 48, 24)
    q = rng.random((4, 2)).astype(np.float32)
    x, y, w, h = rect
    legacy = np.stack([x + q[:, 0] * w, y + q[:, 1] * h], axis=1)
    assert np.allclose(map_quad(rect, q), legacy - 0.5, atol=1e-5)
