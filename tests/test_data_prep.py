import csv
import hashlib
import io
import tarfile
from pathlib import Path

import cv2
import numpy as np

from tools.download_data import extract, extraction_complete, verify_md5
from tools.prepare_cache import build_cache


def _make_tar(path: Path, members: dict) -> Path:
    """Write a tiny .tar.gz from ``{member name: bytes}`` (no network, no fixtures)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def test_verify_md5(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"cr64")
    assert verify_md5(p, hashlib.md5(b"cr64").hexdigest())
    assert not verify_md5(p, "0" * 32)


def test_incomplete_extraction_is_not_treated_as_done(tmp_path, capsys):
    """A leftover (empty or partially filled) target dir must not satisfy the guard.

    An interrupted ``tar`` leaves ``data/<top>/`` present and possibly non-empty; the
    old directory-non-emptiness heuristic then skipped re-extraction and the damage
    surfaced only much later as a FileNotFoundError in build_cache.
    """
    members = {f"./reg/{i}.bin": f"payload-{i}".encode() for i in range(3)}
    archive = _make_tar(tmp_path / "reg.tar.gz", members)

    empty = tmp_path / "empty" / "data"
    (empty / "reg").mkdir(parents=True)
    partial = tmp_path / "partial" / "data"
    (partial / "reg").mkdir(parents=True)
    (partial / "reg" / "0.bin").write_bytes(b"half-written")

    for label, data in (("empty dir", empty), ("partial dir", partial)):
        assert not extraction_complete(archive, data), label
        extract(archive, data)
        assert "already extracted" not in capsys.readouterr().out, label
        for i in range(3):
            assert (data / "reg" / f"{i}.bin").read_bytes() == f"payload-{i}".encode(), label


def test_sentinel_marks_done_and_rerun_is_skipped(tmp_path, capsys):
    archive = _make_tar(tmp_path / "reg.tar.gz", {"./reg/a.bin": b"A"})
    data = tmp_path / "data"
    data.mkdir()

    extract(archive, data)
    assert "extracted" in capsys.readouterr().out
    assert extraction_complete(archive, data)

    # A real re-extraction would restore this file; leaving it proves the skip.
    (data / "reg" / "a.bin").write_bytes(b"stale")
    extract(archive, data)
    assert "already extracted" in capsys.readouterr().out
    assert (data / "reg" / "a.bin").read_bytes() == b"stale"


def test_sentinel_does_not_match_a_different_archive(tmp_path, capsys):
    """Same name, different content/size: the stale sentinel must be ignored."""
    data = tmp_path / "data"
    data.mkdir()
    first = _make_tar(tmp_path / "a" / "reg.tar.gz", {"./reg/x.bin": b"one"})
    extract(first, data)
    assert extraction_complete(first, data)

    other = _make_tar(tmp_path / "b" / "reg.tar.gz", {"./reg/x.bin": b"two-longer"})
    assert not extraction_complete(other, data)
    extract(other, data)
    assert "already extracted" not in capsys.readouterr().out
    assert (data / "reg" / "x.bin").read_bytes() == b"two-longer"


def test_build_cache_roundtrip(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    fields = ["pic"] + [f"c{k}_{ax}" for k in range(1, 5) for ax in "xy"] + ["rot", "id"]
    rows = []
    names = []
    for i in range(4):
        name = f"{i:02d}.jpg"
        names.append(name)
        # Deliberately non-grey, blue-dominant: a BGR<->RGB swap becomes detectable.
        img = np.zeros((64, 64, 3), np.uint8)
        img[:, :, 0] = 200 + i  # B
        img[:, :, 1] = 120  # G
        img[:, :, 2] = 20 + i  # R
        img[8:56, 8:56, 2] = 240
        cv2.imwrite(str(img_dir / name), img)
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

    # Pixel-exact BGR parity with the decoder the C++ side (T8/T9) will use.
    for i, name in enumerate(names):
        ref = cv2.imread(str(img_dir / name), cv2.IMREAD_COLOR)
        assert ref is not None
        assert np.array_equal(np.asarray(imgs[i]), ref), f"pixels differ at row {i}"
    blue, red = imgs[:, :, :, 0].mean(), imgs[:, :, :, 2].mean()
    assert blue > red + 50, f"channel order looks like RGB, not BGR (B={blue}, R={red})"
