import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from tools.download_data import verify_md5
from tools.prepare_cache import build_cache


def test_verify_md5(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"cr64")
    assert verify_md5(p, hashlib.md5(b"cr64").hexdigest())
    assert not verify_md5(p, "0" * 32)


def test_build_cache_roundtrip(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    fields = ["pic"] + [f"c{k}_{ax}" for k in range(1, 5) for ax in "xy"] + ["rot", "id"]
    rows = []
    rng = np.random.default_rng(0)
    for i in range(4):
        name = f"{i:02d}.jpg"
        cv2.imwrite(str(img_dir / name), rng.integers(0, 255, (64, 64, 3), np.uint8))
        corners = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
        rows.append([name] + [str(v) for pt in corners for v in pt] + ["0", "7"])
    csv_path = tmp_path / "labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)

    out = tmp_path / "cache"
    meta = build_cache(csv_path, img_dir, out)
    imgs = np.load(out / "images.npy", mmap_mode="r")
    labs = np.load(out / "labels.npy")
    assert imgs.shape == (4, 64, 64, 3) and imgs.dtype == np.uint8
    assert labs.shape == (4, 4, 2) and labs.dtype == np.float32
    np.testing.assert_allclose(labs[0], np.float32(corners), atol=1e-6)
    assert meta["count"] == 4
