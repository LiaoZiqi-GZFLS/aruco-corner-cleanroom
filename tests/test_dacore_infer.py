"""Writer tests for ``dacore.infer``: the corners TSV and its time sidecar.

No model and no image are read here: the writers take an image path plus
quads, so a fake path pins the exact layout ``cr64.evaluate`` parses back
(``image \\t det_ms \\t corner_ms \\t "x y" x4``) and the sidecar convention
(``<out>.time.tsv``, one row per processed image, including images whose boxes
all failed to decode).
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from cr64.data import crop_window
from cr64.evaluate import _read_corners, _read_times
from dacore.decode import heatmap_to_corners, map_quad
from dacore.infer import (format_corner_row, format_time_row, infer_image,
                          iter_records, time_sidecar_path, write_outputs)

QUAD = np.array([[10.25, 20.5], [70.75, 20.5], [70.75, 80.125], [10.25, 80.125]],
                np.float32)
S = 64
PEAKS = np.array([[9, 9], [54, 9], [54, 54], [9, 54]], np.float32) / (S - 1)


def _gaussians(corners, size=S, sigma2=10.0):
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    acc = np.zeros((size, size), np.float32)
    for cx, cy in np.asarray(corners, np.float32) * (size - 1):
        acc += np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma2))
    return acc


class _StubModel:
    """A fixed heatmap for every crop; records the batch sizes it was given."""

    def __init__(self, heatmap):
        self.t = torch.from_numpy(np.asarray(heatmap, np.float32)[None])
        self.batch_sizes = []

    def __call__(self, batch):
        self.batch_sizes.append(len(batch))
        return self.t.repeat(len(batch), 1, 1, 1)


def test_corner_row_has_the_evaluator_layout():
    row = format_corner_row("fake/root/img.jpg", 1.5, 2.25, QUAD)
    assert row.endswith("\n")
    cells = row.rstrip("\n").split("\t")
    assert len(cells) == 7
    assert cells[:3] == ["fake/root/img.jpg", "1.5", "2.25"]
    assert [float(v) for v in cells[3].split()] == pytest.approx([10.25, 20.5])


def test_time_sidecar_appends_suffix_and_keeps_one_row_per_image():
    assert time_sidecar_path("runs/x/fa.tsv") == Path("runs/x/fa.tsv.time.tsv")
    row = format_time_row("fake/root/img.jpg", 3.5)
    assert row == "fake/root/img.jpg\t3.5\n"


def test_write_outputs_round_trips_through_the_evaluator(tmp_path):
    """Two images: one decoded, one rejected, both timed; only one has rows."""
    out = tmp_path / "fa.tsv"
    quads = [QUAD, QUAD + 1.0]
    n = write_outputs(out, [
        ("fake/root/a.jpg", 11.0, 5.5, quads),
        ("fake/root/b.jpg", 12.0, 6.5, []),
    ])
    assert n == 2
    preds, det_ms, corner_ms = _read_corners(out)
    assert set(preds) == {"fake/root/a.jpg"}
    assert len(preds["fake/root/a.jpg"]) == 2
    np.testing.assert_allclose(preds["fake/root/a.jpg"][1], QUAD + 1.0, atol=1e-5)
    assert det_ms == {"fake/root/a.jpg": 11.0}
    assert corner_ms == {"fake/root/a.jpg": 5.5}
    # The rejected image still paid the forward, so the sidecar must time it.
    times = _read_times(time_sidecar_path(out))
    assert times == {"fake/root/a.jpg": 5.5, "fake/root/b.jpg": 6.5}
    # Parent directories are created on demand.
    assert (tmp_path / "fa.tsv.time.tsv").exists()


def test_write_outputs_creates_missing_parent_dirs(tmp_path):
    out = tmp_path / "runs" / "da_core" / "liu4k.tsv"
    write_outputs(out, [("fake/root/c.jpg", 0.0, 7.25, [])])
    assert out.exists() and time_sidecar_path(out).exists()
    assert _read_times(time_sidecar_path(out)) == {"fake/root/c.jpg": 7.25}


# ------------------------------------------------------------- image pipeline


def _image(h=200, w=300):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :] = (30, 60, 90)
    return img


def test_infer_image_batches_all_boxes_and_maps_quads_into_each_crop():
    """Stub U-Net -> every box is one crop, quads land in that box's rect."""
    model = _StubModel(_gaussians(PEAKS))
    boxes = [(50.0, 60.0, 90.0, 100.0), (150.0, 20.0, 180.0, 50.0)]
    quads, ms = infer_image(model, _image(), boxes, expand=0.2)
    assert model.batch_sizes == [2], "all boxes of one image share one forward"
    assert len(quads) == 2 and ms > 0.0
    decoded = heatmap_to_corners(_gaussians(PEAKS)[None])
    for box, got in zip(boxes, quads):
        x1, y1, x2, y2 = crop_window(box, 0.2, 300, 200)
        expected = map_quad((x1, y1, x2 - x1, y2 - y1), decoded)
        np.testing.assert_allclose(got, expected, atol=1e-5)


def test_infer_image_drops_boxes_that_decode_fewer_than_four_blobs():
    three = _StubModel(_gaussians(PEAKS[:3]))
    quads, ms = infer_image(three, _image(), [(50, 60, 90, 100)], expand=0.2)
    assert quads == [] and ms >= 0.0


def test_iter_records_times_images_that_decoded_nothing(tmp_path):
    """A rejected image is read and forwarded, so it still needs a sidecar row."""
    path = tmp_path / "img.jpg"
    assert cv2.imwrite(str(path), _image())
    dets = [{"image": "img.jpg", "det_ms": 4.5,
             "boxes": [[50.0, 60.0, 90.0, 100.0]]},
            {"image": "missing.jpg", "det_ms": 1.0, "boxes": [[0, 0, 9, 9]]}]
    recs = list(iter_records(dets, tmp_path, _StubModel(_gaussians(PEAKS[:3]))))
    assert len(recs) == 1  # the unreadable image was never processed
    image, det_ms, corner_ms, quads = recs[0]
    assert image == str(path) and det_ms == 4.5 and quads == []
    assert corner_ms >= 0.0
