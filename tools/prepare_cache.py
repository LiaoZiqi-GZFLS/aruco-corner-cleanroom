"""Convert a reg_luma_bc CSV + jpg folder into memmap arrays."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

SIZE = 64
ROOT = Path(__file__).resolve().parents[1]


def _portable(path: Path) -> str:
    """Repo-relative path when possible, so meta.json stays machine independent."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def build_cache(csv_path: Path, image_dir: Path, out_dir: Path) -> dict:
    """Write images.npy [N,SIZE,SIZE,3] uint8, labels.npy [N,4,2] float32, meta.json."""
    csv_path = Path(csv_path)
    image_dir = Path(image_dir)
    out_dir = Path(out_dir)
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty csv: {csv_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    imgs = np.lib.format.open_memmap(
        out_dir / "images.npy", mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3)
    )
    labs = np.lib.format.open_memmap(
        out_dir / "labels.npy", mode="w+", dtype=np.float32, shape=(n, 4, 2)
    )
    for i, row in enumerate(rows):
        path = image_dir / row["pic"]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        if img.shape != (SIZE, SIZE, 3):
            img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        imgs[i] = img
        labs[i] = [[float(row[f"c{k}_x"]), float(row[f"c{k}_y"])] for k in range(1, 5)]
        if (i + 1) % 20000 == 0:
            print(f"  {out_dir.name}: {i + 1}/{n}", flush=True)
    imgs.flush()
    labs.flush()
    meta = {"count": n, "csv": _portable(csv_path), "image_dir": _portable(image_dir)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    meta = build_cache(Path(args.csv), Path(args.images), Path(args.out))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
