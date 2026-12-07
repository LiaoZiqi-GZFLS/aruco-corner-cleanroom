# cr64 Clean-Room ArUco Corner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an independent, Apache-2.0 clean-room 64px-crop ArUco corner heatmap model that matches or beats DeepArUco's corner stage on the frozen `final_e2e` protocol (FA .904 / G+HO 1.000 / Liu4K .835) and is no slower.

**Architecture:** A ~250k-parameter fully-convolutional net takes 64x64 native crops, outputs 4-channel corner heatmaps at input resolution plus 8 sub-pixel offset maps. Decoding is independent: per-channel local peaks, mass gate, four-peaks-or-reject, geometry check. Training uses the CC-BY `reg_luma_bc` crops (103,850 train / 25,850 valid) with per-crop min-max normalization. Inference exports to NCHW ONNX and runs through OpenCV 5.1 `cv::dnn`.

**Tech Stack:** Python 3.13, PyTorch 2.11 (CUDA), OpenCV 4.13 (Python), ONNX 1.21 + ONNX Runtime 1.25, OpenCV 5.1 C++ (`cv::dnn`), Visual Studio 2026 CMake, pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-cr64-cleanroom-corner-design.md`

## Global Constraints

- Code is Apache-2.0. No AGPL code, weights, or post-processing may be copied into this repo; DeepArUco appears only as reported reference numbers.
- Training data: `reg_luma_bc` and FlyingArUco v2 only (both CC-BY-4.0). Never train or tune on FA, G+HO, Liu4K, FlyingArUco valid/test.
- Model selection uses only `reg_luma_bc/valid.csv`.
- Acceptance: FA hit >= .904, G+HO = 1.000, Liu4K >= .835; extra/img <= 0.6 / 0.99 / 2.08; corner_ms Python <= 8.6 / 7.1 / 14.9; corner_ms C++ <= 2.7 / 2.2 / 5.3.
- Default input 64, heatmap size equals input size; min-max normalization; four fixed channels (channel k = corner c_k); no ConvTranspose; ONNX opset 17, NCHW, dynamic batch.
- No absolute personal paths or emails in committed files. Datasets and run outputs are gitignored. `configs/datasets.yaml` is local-only.
- Repo root: `D:\code\OpenCV\aruco-corner-cleanroom`. Local interpreter: `PY=../opt_Aruco/.venv/Scripts/python.exe`. OpenCV C++: `-DOpenCV_DIR=C:/opencv_pkg5/opencv/build -G "Visual Studio 18 2026" -A x64`.

## File Structure

```
cr64/                  # model package
  constants.py         # sizes, dict list, expand
  data.py              # cache dataset, augmentation, target encoding
  model.py             # Cr64Net
  loss.py              # focal + offset
  decode.py            # independent decoder + geometry
  infer.py             # ONNX batch inference over image boxes
  train.py             # training entry
  export_onnx.py       # NCHW opset17 export + ORT parity
  evaluate.py          # hit@10 / extra / attribution metrics runner
tools/
  download_data.py     # Zenodo download + MD5 + extract
  prepare_cache.py     # CSV+jpg -> images.npy / labels.npy
  sanitize_assets.py   # final_e2e dets/GT -> repo assets (keys, no abs paths)
cpp/
  CMakeLists.txt
  cr64_probe.cpp       # OpenCV DNN batched corner probe
  cr64_parity.cpp      # ONNX vs PyTorch raw tensor parity
  decode_bench.cpp     # copied md64 decoder (project-owned)
configs/
  datasets.example.yaml
assets/
  ASSETS.md
  decoder/md64_dict.onnx
  dets/{fa,gplus_ho,liu4k}.json
  gt/{fa,gplus_ho,liu4k}.json
tests/
  test_package.py
  test_data_prep.py
  test_targets.py
  test_model_loss.py
  test_decode.py
  test_train_smoke.py
  test_export.py
  test_assets.py
  test_hit_metric.py
docs/
  superpowers/specs/2026-12-07-cr64-cleanroom-corner-design.md
  superpowers/plans/2026-12-07-cr64-cleanroom-corner.md
  experiments.md
weights/               # created after acceptance
```

## Pre-flight (run once, no commit)

- [ ] Confirm interpreter and libs:
  `../opt_Aruco/.venv/Scripts/python.exe -c "import torch,cv2,onnx,onnxruntime,numpy;print(torch.__version__,cv2.__version__,onnx.__version__,onnxruntime.__version__)"`
  Expected: `2.11.0+cu128 4.13.0 1.21.0 1.25.1`
- [ ] Confirm OpenCV 5.1 build exists: `ls C:/opencv_pkg5/opencv/build/OpenCVConfig.cmake`
- [ ] Confirm GitHub CLI account: `gh auth status`. If not authenticated, stop and ask the user before any remote action.

---

### Task 1: Repository scaffold, license, public remote

**Files:**
- Create: `.gitignore`, `README.md`, `LICENSE`, `NOTICE`, `requirements.txt`, `pyproject.toml`, `configs/datasets.example.yaml`, `cr64/__init__.py`, `tests/test_package.py`

**Interfaces:**
- Produces: importable package `cr64`; local config template; public remote `origin` (user approved public repo).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_package.py
def test_package_imports():
    import cr64
    assert cr64.__version__ == "0.1.0"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_package.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'cr64'`.

- [ ] **Step 3: Write minimal implementation**

`cr64/__init__.py`:
```python
__version__ = "0.1.0"
```

`pyproject.toml`:
```toml
[project]
name = "cr64"
version = "0.1.0"
requires-python = ">=3.12"

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

`.gitignore`:
```gitignore
.venv/
__pycache__/
*.pyc
data/
cache/
runs/
cpp/build/
configs/datasets.yaml
weights/
!assets/decoder/md64_dict.onnx
```

`requirements.txt`:
```text
numpy>=2.0
opencv-python==4.13.0.88
torch==2.11.0
onnx==1.21.0
onnxruntime==1.25.1
pytest>=8.0
pyyaml>=6.0
```

`configs/datasets.example.yaml`:
```yaml
# Copy to configs/datasets.yaml and set local dataset roots.
# Image keys in assets/dets are relative to these roots.
fa: /path/to/flyingarucov2
gplus_ho: /path/to/gplus_aruco
liu4k: /path/to/liu4k/liu4k_markers_1024
```

`NOTICE`:
```text
cr64 clean-room ArUco corner model
Copyright 2026 the cr64 authors

This repository is an independent implementation. It contains no code or
weights from DeepArUco / DeepArUco++.

Training data (CC-BY-4.0, attribution required):
- FlyingArUco v2 Dataset, Zenodo 10.5281/zenodo.14053985,
  Berral-Soler, Munoz-Salinas, Medina-Carnicer, Marin-Jimenez.
- reg_luma_bc, derived from the same Zenodo record, CC-BY-4.0.
```

`README.md`:
```markdown
# cr64: clean-room ArUco corner model

Independent Apache-2.0 corner stage for ArUco markers. Trained from scratch on
CC-BY-4.0 data; contains no AGPL code or weights.

- Input: 64x64 native crop, min-max normalized
- Output: 4-corner heatmap at 64x64 + sub-pixel offsets
- Decode: per-channel peaks, mass gate, four-peaks-or-reject, geometry check
- Target: match DeepArUco corner-stage E2E (FA .904 / G+HO 1.000 / Liu4K .835)
  at equal or lower latency.

See `docs/superpowers/specs/` for the design.
```

- [ ] **Step 4: Fetch the official license text**

Run: `curl -fsSL https://www.apache.org/licenses/LICENSE-2.0.txt -o LICENSE && grep -q "Apache License" LICENSE`
Expected: exit 0; `LICENSE` starts with `Apache License`.

- [ ] **Step 5: Run tests and commit**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest -q`
Expected: 1 passed.

```bash
git add .gitignore README.md LICENSE NOTICE requirements.txt pyproject.toml configs/datasets.example.yaml cr64/__init__.py tests/test_package.py
git commit -m "chore: scaffold clean-room repo with Apache-2.0 and data attribution"
```

- [ ] **Step 6: Create the public remote (user already approved)**

Run:
```bash
gh repo create aruco-corner-cleanroom --public --source . --remote origin --push
git remote -v
```
Expected: `origin` points at the new public repo; `main` pushed. If `gh` refuses or the name is taken, stop and report; do not force another name without asking.

---

### Task 2: Dataset download and cache builder

**Files:**
- Create: `tools/download_data.py`, `tools/prepare_cache.py`, `tests/test_data_prep.py`
- Modify: `.gitignore` (already ignores `data/` and `cache/`)

**Interfaces:**
- Produces: `tools.download_data.verify_md5(path: Path, expected: str) -> bool`; `tools.prepare_cache.build_cache(csv_path, image_dir, out_dir) -> dict` writing `images.npy` (uint8 `[N,64,64,3]`), `labels.npy` (float32 `[N,4,2]`), `meta.json`.
- Cache layout: `cache/reg64/train/{images.npy,labels.npy,meta.json}`, same for `valid`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_data_prep.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_data_prep.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'tools.download_data'`.

- [ ] **Step 3: Write the download script**

```python
# tools/download_data.py
"""Download CC-BY training archives from Zenodo and verify MD5."""
import argparse
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path

ZENODO = "https://zenodo.org/api/records/14053985/files/{name}/content"
FILES = {
    "reg_luma_bc.tar.gz": "bc414a3bf416327c55cfe6181b66f7fd",
    "flyingarucov2.tar.gz": "d8438f39385bfc989028d9c7d70ca0be",
}
ROOT = Path(__file__).resolve().parents[1]


def verify_md5(path: Path, expected: str) -> bool:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == expected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=["reg_luma_bc.tar.gz"])
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    args = ap.parse_args()
    data = Path(args.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    for name in args.files:
        dest = data / name
        if not dest.exists() or not verify_md5(dest, FILES[name]):
            print(f"downloading {name}", flush=True)
            subprocess.run(["curl", "-fL", "--retry", "3",
                            "-o", str(dest), ZENODO.format(name=name)], check=True)
        if not verify_md5(dest, FILES[name]):
            sys.exit(f"MD5 mismatch for {dest}")
        print(f"verified {dest}", flush=True)
        if name.endswith(".tar.gz"):
            with tarfile.open(dest) as tf:
                tf.extractall(data)
            print(f"extracted {name} -> {data}", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Write the cache builder**

```python
# tools/prepare_cache.py
"""Convert a reg_luma_bc CSV + jpg folder into memmap arrays."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

SIZE = 64
ROOT = Path(__file__).resolve().parents[1]


def build_cache(csv_path: Path, image_dir: Path, out_dir: Path) -> dict:
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    imgs = np.lib.format.open_memmap(out_dir / "images.npy", mode="w+",
                                     dtype=np.uint8, shape=(n, SIZE, SIZE, 3))
    labs = np.lib.format.open_memmap(out_dir / "labels.npy", mode="w+",
                                     dtype=np.float32, shape=(n, 4, 2))
    for i, row in enumerate(rows):
        img = cv2.imread(str(Path(image_dir) / row["pic"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(Path(image_dir) / row["pic"])
        if img.shape != (SIZE, SIZE, 3):
            img = cv2.resize(img, (SIZE, SIZE))
        imgs[i] = img
        labs[i] = [[float(row[f"c{k}_x"]), float(row[f"c{k}_y"])]
                   for k in range(1, 5)]
    imgs.flush()
    labs.flush()
    meta = {"count": n, "csv": str(csv_path), "image_dir": str(image_dir)}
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_data_prep.py -q`
Expected: 2 passed.

- [ ] **Step 6: Download and build the real caches**

Run:
```bash
../opt_Aruco/.venv/Scripts/python.exe tools/download_data.py --files reg_luma_bc.tar.gz
../opt_Aruco/.venv/Scripts/python.exe tools/prepare_cache.py --csv data/reg_luma_bc/reg_luma_bc/train.csv --images data/reg_luma_bc/reg_luma_bc --out cache/reg64/train
../opt_Aruco/.venv/Scripts/python.exe tools/prepare_cache.py --csv data/reg_luma_bc/reg_luma_bc/valid.csv --images data/reg_luma_bc/reg_luma_bc --out cache/reg64/valid
```
Expected: train meta count 103850, valid count 25850; `cache/reg64/*/images.npy` ~1.3GB / ~320MB.

- [ ] **Step 7: Commit**

```bash
git add tools/download_data.py tools/prepare_cache.py tests/test_data_prep.py
git commit -m "feat: add verified data download and memmap cache builder"
```

---

### Task 3: Dataset, augmentation, heatmap targets

**Files:**
- Create: `cr64/constants.py`, `cr64/data.py`, `tests/test_targets.py`

**Interfaces:**
- `cr64.constants`: `SIZE=64`, `EXPAND=0.2`, `SIGMA_DIV=6.0`, `DICT_NAMES` (17 names).
- `cr64.data.crop_window(box, expand, width, height) -> (x1,y1,x2,y2)` (integer float, DeepArUco-compatible).
- `cr64.data.encode_targets(corners_norm, size, sigma_div=SIGMA_DIV) -> (hm float32[4,S,S], off float32[4,2], cells int64[4,2])`.
- `cr64.data.normalize_crop(img_uint8, mode) -> float32[H,W,3]`.
- `cr64.data.RegLumaDataset(cache_dir, input_size=64, norm="minmax", augment=False, limit=None, seed=0, sigma_div=SIGMA_DIV)`; item returns `(x float32[3,S,S], hm float32[4,S,S], off float32[4,2], cells int64[4,2])`; method `set_epoch(epoch)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_targets.py
import numpy as np
import torch

from cr64.data import RegLumaDataset, encode_targets, normalize_crop


def test_encode_targets_shapes_and_peak():
    c = np.array([[0.2, 0.3], [0.8, 0.25], [0.82, 0.75], [0.18, 0.78]], np.float32)
    hm, off, cells = encode_targets(c, 64)
    assert hm.shape == (4, 64, 64) and off.shape == (4, 2) and cells.shape == (4, 2)
    for k in range(4):
        assert hm[k].max() == 1.0
        assert 0.0 <= off[k, 0] < 1.0 and 0.0 <= off[k, 1] < 1.0
        assert cells[k, 0] == int(np.floor(c[k, 0] * 64))
        assert cells[k, 1] == int(np.floor(c[k, 1] * 64))


def test_normalize_minmax_and_255():
    img = np.array([[[10, 20, 30], [20, 30, 40]]], np.uint8)
    a = normalize_crop(img, "minmax")
    b = normalize_crop(img, "255")
    assert a.min() == 0.0 and a.max() == 1.0
    np.testing.assert_allclose(b, img / 255.0, atol=1e-6)


def test_dataset_item_from_cache(tmp_path):
    n, s = 3, 64
    imgs = np.random.default_rng(0).integers(0, 255, (n, s, s, 3), np.uint8)
    labs = np.tile(np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
                            np.float32), (n, 1, 1))
    np.save(tmp_path / "images.npy", imgs)
    np.save(tmp_path / "labels.npy", labs)
    ds = RegLumaDataset(tmp_path, input_size=64, norm="minmax")
    x, hm, off, cells = ds[0]
    assert x.shape == (3, 64, 64) and hm.shape == (4, 64, 64)
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
    assert torch.isfinite(hm).all()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_targets.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'cr64.data'`.

- [ ] **Step 3: Write constants**

```python
# cr64/constants.py
SIZE = 64
EXPAND = 0.2
SIGMA_DIV = 6.0
DICT_NAMES = (
    "DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
    "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_5X5_1000",
    "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000",
    "DICT_7X7_50", "DICT_7X7_100", "DICT_7X7_250", "DICT_7X7_1000",
    "DICT_ARUCO_MIP_36H12",
)
```

- [ ] **Step 4: Write data module**

```python
# cr64/data.py
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from cr64.constants import EXPAND, SIGMA_DIV, SIZE


def crop_window(box, expand=EXPAND, width=None, height=None):
    x1, y1, x2, y2 = box
    X1 = int(max(x1 - (expand * (x2 - x1) + 0.5), 0))
    Y1 = int(max(y1 - (expand * (y2 - y1) + 0.5), 0))
    X2 = int(min(x2 + (expand * (x2 - x1) + 0.5), (width - 1) if width else 1e9))
    Y2 = int(min(y2 + (expand * (y2 - y1) + 0.5), (height - 1) if height else 1e9))
    return X1, Y1, X2, Y2


def normalize_crop(img, mode="minmax"):
    x = img.astype(np.float32)
    if mode == "minmax":
        lo, hi = float(x.min()), float(x.max())
        return (x - lo) / (hi - lo + 1e-6)
    if mode == "255":
        return x / 255.0
    raise ValueError(mode)


def encode_targets(corners_norm, size=SIZE, sigma_div=SIGMA_DIV):
    c = np.asarray(corners_norm, np.float32).reshape(4, 2)
    c = np.clip(c, 0.0, 1.0 - 1e-3)
    px = c * size
    cells = np.clip(np.floor(px).astype(np.int64), 0, size - 1)
    off = (px - cells).astype(np.float32)
    sides = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
    sigma = max(1.0, float(sides.mean()) * size / sigma_div)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    hm = np.zeros((4, size, size), np.float32)
    for k in range(4):
        cx, cy = float(px[k, 0]), float(px[k, 1])
        hm[k] = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma * sigma))
        hm[k, cells[k, 1], cells[k, 0]] = 1.0
    return hm, off, cells


def augment_sample(img, corners, rng):
    s = img.shape[0]
    scale = float(rng.uniform(0.85, 1.15))
    tx, ty = (float(rng.uniform(-0.1, 0.1) * s) for _ in range(2))
    m = np.array([[scale, 0, tx], [0, scale, ty]], np.float32)
    warped = cv2.warpAffine(img, m, (s, s), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    moved = corners * scale + np.array([tx / s, ty / s], np.float32)
    if np.all(moved >= 0.02) and np.all(moved <= 0.98):
        img, corners = warped, moved
    if rng.random() < 0.7:
        alpha, beta = float(rng.uniform(0.7, 1.3)), float(rng.uniform(-25, 25))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng.random() < 0.2:
        noise = rng.normal(0, 8, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY,
                                             int(rng.integers(40, 95))])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, corners.astype(np.float32)


class RegLumaDataset(Dataset):
    def __init__(self, cache_dir, input_size=SIZE, norm="minmax", augment=False,
                 limit=None, seed=0, sigma_div=SIGMA_DIV):
        self.dir = Path(cache_dir)
        self.images = np.load(self.dir / "images.npy", mmap_mode="r")
        self.labels = np.load(self.dir / "labels.npy")
        self.input_size = int(input_size)
        self.norm = norm
        self.augment = augment
        self.seed = int(seed)
        self.epoch = 0
        self.sigma_div = float(sigma_div)
        if limit:
            self.images = self.images[:limit]
            self.labels = self.labels[:limit]

    def __len__(self):
        return len(self.labels)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, idx):
        img = np.asarray(self.images[idx]).copy()
        corners = self.labels[idx].copy()
        if self.augment:
            rng = np.random.default_rng(
                (self.seed * 1000003 + self.epoch * 100003 + idx) % (2 ** 32))
            img, corners = augment_sample(img, corners, rng)
        if self.input_size != img.shape[0]:
            img = cv2.resize(img, (self.input_size, self.input_size),
                             interpolation=cv2.INTER_LINEAR)
        hm, off, cells = encode_targets(corners, self.input_size, self.sigma_div)
        x = normalize_crop(img, self.norm).transpose(2, 0, 1)
        return (torch.from_numpy(np.ascontiguousarray(x)).float(),
                torch.from_numpy(hm), torch.from_numpy(off),
                torch.from_numpy(cells))
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_targets.py -q`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add cr64/constants.py cr64/data.py tests/test_targets.py
git commit -m "feat: add cache dataset with heatmap targets and augmentation"
```

---

### Task 4: Model and losses

**Files:**
- Create: `cr64/model.py`, `cr64/loss.py`, `tests/test_model_loss.py`

**Interfaces:**
- `Cr64Net()(x float32[B,3,S,S]) -> (hm_logits float32[B,4,S,S], off_logits float32[B,8,S,S])`.
- `cr64.loss.focal_loss(hm_logits, gt_hm) -> tensor`; `cr64.loss.offset_loss(off_logits, gt_off, cells) -> tensor`; `total_loss = focal_loss + weight * offset_loss`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_model_loss.py
import torch

from cr64.loss import focal_loss, offset_loss
from cr64.model import Cr64Net


def test_model_shapes_and_budget():
    net = Cr64Net().eval()
    with torch.no_grad():
        hm, off = net(torch.zeros(2, 3, 64, 64))
    assert hm.shape == (2, 4, 64, 64) and off.shape == (2, 8, 64, 64)
    n = sum(p.numel() for p in net.parameters())
    assert 150_000 < n < 400_000


def test_model_accepts_96():
    net = Cr64Net().eval()
    with torch.no_grad():
        hm, off = net(torch.zeros(1, 3, 96, 96))
    assert hm.shape == (1, 4, 96, 96) and off.shape == (1, 8, 96, 96)


def test_losses_finite_and_better_on_truth():
    gt = torch.zeros(1, 4, 64, 64)
    gt[:, :, 20, 30] = 1.0
    truth = torch.log(gt / (1 - gt + 1e-9) + 1e-9)
    zeros = torch.zeros_like(gt)
    assert torch.isfinite(focal_loss(truth, gt))
    assert float(focal_loss(truth, gt)) < float(focal_loss(zeros, gt)) * 0.5

    cells = torch.tensor([[[30, 20]] * 4])
    gt_off = torch.full((1, 4, 2), 0.5)
    off_truth = torch.log(torch.full_like(gt_off, 0.5) /
                          (1 - torch.full_like(gt_off, 0.5)))
    assert float(offset_loss(off_truth, gt_off, cells)) < 1e-4
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_model_loss.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'cr64.model'`.

- [ ] **Step 3: Write the model**

```python
# cr64/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


def _cbr(cin, cout, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Cr64Net(nn.Module):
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
```

- [ ] **Step 4: Write the losses**

```python
# cr64/loss.py
import torch


def focal_loss(hm_logits, gt_hm):
    prob = torch.sigmoid(hm_logits).clamp(1e-4, 1 - 1e-4)
    pos = ((gt_hm >= gt_hm.amax(dim=(-1, -2), keepdim=True)) & (gt_hm > 0.99))
    pos = pos.float()
    neg = 1.0 - pos
    pos_loss = -torch.log(prob) * torch.pow(1 - prob, 2) * pos
    neg_loss = (-torch.log(1 - prob) * torch.pow(prob, 2)
                * torch.pow(1 - gt_hm, 4) * neg)
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


def offset_loss(off_logits, gt_off, cells):
    off = torch.sigmoid(off_logits)
    b = torch.arange(off.shape[0], device=off.device)
    total = off.new_zeros(())
    for k in range(4):
        r = cells[:, k, 1].long()
        c = cells[:, k, 0].long()
        pred = torch.stack([off[b, 2 * k, r, c], off[b, 2 * k + 1, r, c]], dim=1)
        total = total + (pred - gt_off[:, k]).abs().mean()
    return total / 4.0
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_model_loss.py -q`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add cr64/model.py cr64/loss.py tests/test_model_loss.py
git commit -m "feat: add Cr64Net and heatmap/offset losses"
```

---

### Task 5: Independent decoder and geometry gate

**Files:**
- Create: `cr64/decode.py`, `tests/test_decode.py`

**Interfaces:**
- `sigmoid(x)`; `decode_argmax(hm_logits, off_logits) -> float32[4,2]` (never rejects; used for val error).
- `decode_heatmaps(hm_logits, off_logits, *, score_thr=0.2, mass_range=(1.0, 80.0)) -> float32[4,2] | None`.
- `quad_ok(q) -> bool` (convex, side ratio <= 4, normalized area in [0.05, 0.98]).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_decode.py
import numpy as np

from cr64.data import encode_targets
from cr64.decode import decode_argmax, decode_heatmaps


def _logit(p, eps=1e-9):
    return float(np.log(p / (1 - p) + eps))


def _input_from_corners(c, size=64, sigma_div=6.0):
    hm, off, cells = encode_targets(c, size, sigma_div)
    hm_logits = np.where(hm > 0.999, 20.0, np.log(hm / (1 - hm + 1e-9) + 1e-9))
    off_logits = np.zeros((8, size, size), np.float32)
    for k in range(4):
        r, cix = cells[k, 1], cells[k, 0]
        off_logits[2 * k, r, cix] = _logit(off[k, 0])
        off_logits[2 * k + 1, r, cix] = _logit(off[k, 1])
    return hm_logits.astype(np.float32), off_logits


def test_roundtrip_argmax_and_gated():
    c = np.array([[0.2, 0.3], [0.8, 0.25], [0.82, 0.75], [0.18, 0.78]], np.float32)
    hm, off = _input_from_corners(c)
    np.testing.assert_allclose(decode_argmax(hm, off), c, atol=1.5 / 64)
    gated = decode_heatmaps(hm, off, score_thr=0.2)
    assert gated is not None
    np.testing.assert_allclose(gated, c, atol=1.5 / 64)


def test_missing_channel_returns_none():
    c = np.array([[0.2, 0.3], [0.8, 0.25], [0.82, 0.75], [0.18, 0.78]], np.float32)
    hm, off = _input_from_corners(c)
    hm[3] = -20.0
    assert decode_heatmaps(hm, off) is None


def test_bowtie_rejected():
    c = np.array([[0.2, 0.2], [0.8, 0.8], [0.2, 0.8], [0.8, 0.2]], np.float32)
    hm, off = _input_from_corners(c)
    assert decode_heatmaps(hm, off) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_decode.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'cr64.decode'`.

- [ ] **Step 3: Write the decoder**

```python
# cr64/decode.py
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _local_maxima(hm, radius=2):
    pad = np.pad(hm, radius, mode="constant", constant_values=-1.0)
    win = np.lib.stride_tricks.sliding_window_view(
        pad, (2 * radius + 1, 2 * radius + 1))
    return hm >= win.max(axis=(-1, -2))


def _mass(hm, r, c, radius=2):
    r0, r1 = max(r - radius, 0), min(r + radius + 1, hm.shape[0])
    c0, c1 = max(c - radius, 0), min(c + radius + 1, hm.shape[1])
    return float(hm[r0:r1, c0:c1].sum())


def _area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def quad_ok(q):
    q = np.asarray(q, np.float32).reshape(4, 2)
    if not np.isfinite(q).all():
        return False
    cross = []
    for i in range(4):
        a = q[(i + 1) % 4] - q[i]
        b = q[(i + 2) % 4] - q[(i + 1) % 4]
        cross.append(a[0] * b[1] - a[1] * b[0])
    if not (all(v > 0 for v in cross) or all(v < 0 for v in cross)):
        return False
    sides = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if sides.min() < 1e-3 or sides.max() / sides.min() > 4.0:
        return False
    return 0.05 <= _area(q) <= 0.98


def decode_argmax(hm_logits, off_logits):
    hm = sigmoid(np.asarray(hm_logits))
    off = sigmoid(np.asarray(off_logits))
    s = hm.shape[-1]
    out = np.zeros((4, 2), np.float32)
    for k in range(4):
        r, c = divmod(int(np.argmax(hm[k])), s)
        out[k] = ((c + off[2 * k, r, c]) / s, (r + off[2 * k + 1, r, c]) / s)
    return out


def decode_heatmaps(hm_logits, off_logits, *, score_thr=0.2,
                    mass_range=(1.0, 80.0)):
    hm = sigmoid(np.asarray(hm_logits))
    off = sigmoid(np.asarray(off_logits))
    s = hm.shape[-1]
    peaks = []
    for k in range(4):
        maxima = _local_maxima(hm[k]) & (hm[k] >= score_thr)
        rs, cs = np.nonzero(maxima)
        best = None
        for r, c in zip(rs, cs):
            m = _mass(hm[k], r, c)
            if mass_range[0] <= m <= mass_range[1]:
                score = float(hm[k, r, c]) * m
                if best is None or score > best[0]:
                    best = (score, r, c)
        if best is None:
            return None
        _, r, c = best
        peaks.append(((c + off[2 * k, r, c]) / s, (r + off[2 * k + 1, r, c]) / s))
    q = np.asarray(peaks, np.float32)
    return q if quad_ok(q) else None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_decode.py -q`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add cr64/decode.py tests/test_decode.py
git commit -m "feat: add independent heatmap decoder with peak mass and geometry gate"
```

---

### Task 6: Training loop with val model selection

**Files:**
- Create: `cr64/train.py`, `tests/test_train_smoke.py`

**Interfaces:**
- CLI: `python -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid --input-size 64 --norm minmax --epochs 30 --batch-size 64 --lr 1e-3 --workers 4 --out runs/cr64_64`.
- Writes `best.pth`, `last.pth`, `log.jsonl`.
- Val selection metric: median normalized corner L2 error from `decode_argmax`.

- [ ] **Step 1: Write the failing smoke test**

```python
# tests/test_train_smoke.py
import subprocess
import sys
from pathlib import Path

import numpy as np


def _tiny_cache(root: Path, n=8, seed=0):
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    np.save(root / "images.npy", rng.integers(0, 255, (n, 64, 64, 3), np.uint8))
    base = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], np.float32)
    np.save(root / "labels.npy", np.tile(base, (n, 1, 1)))


def test_train_smoke(tmp_path):
    tr, va = tmp_path / "tr", tmp_path / "va"
    _tiny_cache(tr)
    _tiny_cache(va, seed=1)
    out = tmp_path / "run"
    cmd = [sys.executable, "-m", "cr64.train",
           "--train-cache", str(tr), "--valid-cache", str(va),
           "--epochs", "1", "--batch-size", "4", "--workers", "0",
           "--limit", "8", "--out", str(out)]
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1])
    assert (out / "best.pth").exists() and (out / "log.jsonl").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_train_smoke.py -q`
Expected: FAIL with `No module named cr64.train`.

- [ ] **Step 3: Write the trainer**

```python
# cr64/train.py
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cr64.data import RegLumaDataset
from cr64.decode import decode_argmax
from cr64.loss import focal_loss, offset_loss
from cr64.model import Cr64Net


def corner_errors(pred, target):
    return float(np.linalg.norm(pred - target, axis=1).mean())


def evaluate_dataset(model, ds, device, batch_size=256):
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=0)
    model.eval()
    errs, start = [], 0
    with torch.no_grad():
        for x, _hm, _off, _cells in loader:
            logits_hm, logits_off = model(x.to(device))
            hm = logits_hm.cpu().numpy()
            off = logits_off.cpu().numpy()
            for j in range(len(hm)):
                pred = decode_argmax(hm[j], off[j])
                errs.append(corner_errors(pred, ds.labels[start + j]))
            start += len(hm)
    return float(np.median(errs)) if errs else float("inf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", default="cache/reg64/train")
    ap.add_argument("--valid-cache", default="cache/reg64/valid")
    ap.add_argument("--input-size", type=int, default=64)
    ap.add_argument("--norm", default="minmax", choices=["minmax", "255"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--offset-weight", type=float, default=2.0)
    ap.add_argument("--sigma-div", type=float, default=6.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs/cr64_64")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = RegLumaDataset(args.train_cache, args.input_size, args.norm,
                              augment=True, limit=args.limit or None,
                              sigma_div=args.sigma_div)
    valid_ds = RegLumaDataset(args.valid_cache, args.input_size, args.norm,
                              augment=False, limit=args.limit or None,
                              sigma_div=args.sigma_div)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=True)

    model = Cr64Net().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    log_path = out / "log.jsonl"
    best = math.inf
    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        total, steps = 0.0, 0
        for x, hm, off, cells in train_loader:
            x, hm, off, cells = (x.to(device), hm.to(device),
                                 off.to(device), cells.to(device))
            logits_hm, logits_off = model(x)
            loss = focal_loss(logits_hm, hm) + args.offset_weight * offset_loss(
                logits_off, off, cells)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            steps += 1
        sched.step()
        val_err = evaluate_dataset(model, valid_ds, device)
        rec = {"epoch": epoch + 1, "train_loss": total / max(steps, 1),
               "val_corner_norm": val_err,
               "time": time.strftime("%H:%M:%S")}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        torch.save(model.state_dict(), out / "last.pth")
        if val_err < best:
            best = val_err
            torch.save(model.state_dict(), out / "best.pth")
    print(f"done best={best:.5f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run smoke test to verify it passes**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_train_smoke.py -q`
Expected: 1 passed (slow, <2 min on CPU).

- [ ] **Step 5: Commit**

```bash
git add cr64/train.py tests/test_train_smoke.py
git commit -m "feat: add training loop with valid-only model selection"
```

---

### Task 7: ONNX export and parity

**Files:**
- Create: `cr64/export_onnx.py`, `tests/test_export.py`

**Interfaces:**
- CLI: `python -m cr64.export_onnx --ckpt runs/cr64_64/best.pth --out weights/cr64_64.onnx --input-size 64`.
- Exports NCHW opset 17 dynamic batch, input `input`, outputs `hm`, `off` (logits). ORT max-abs parity < 1e-4.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_export.py
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from cr64.model import Cr64Net


def test_export_parity(tmp_path):
    ckpt = tmp_path / "m.pth"
    torch.save(Cr64Net().state_dict(), ckpt)
    onnx_path = tmp_path / "m.onnx"
    cmd = [sys.executable, "-m", "cr64.export_onnx",
           "--ckpt", str(ckpt), "--out", str(onnx_path), "--input-size", "64"]
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1])
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(0, 1, (2, 3, 64, 64)).astype(np.float32)
    o = sess.run(None, {"input": x})
    net = Cr64Net().eval()
    net.load_state_dict(torch.load(ckpt))
    with torch.no_grad():
        hm, off = net(torch.from_numpy(x))
    assert np.abs(o[0] - hm.numpy()).max() < 1e-4
    assert np.abs(o[1] - off.numpy()).max() < 1e-4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_export.py -q`
Expected: FAIL with `No module named cr64.export_onnx`.

- [ ] **Step 3: Write the exporter**

```python
# cr64/export_onnx.py
import argparse
from pathlib import Path

import numpy as np
import torch

from cr64.model import Cr64Net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--input-size", type=int, default=64)
    args = ap.parse_args()

    model = Cr64Net()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, args.input_size, args.input_size)
    torch.onnx.export(
        model, dummy, str(out), input_names=["input"],
        output_names=["hm", "off"], opset_version=17, dynamo=False,
        dynamic_axes={"input": {0: "batch"}, "hm": {0: "batch"},
                      "off": {0: "batch"}})
    print(f"exported {out} ({out.stat().st_size / 1024:.0f} KB)")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(0, 1, (1, 3, args.input_size,
                                               args.input_size)).astype(np.float32)
    with torch.no_grad():
        hm, off = model(torch.from_numpy(x))
    o = sess.run(None, {"input": x})
    print(f"parity hm={np.abs(o[0] - hm.numpy()).max():.2e} "
          f"off={np.abs(o[1] - off.numpy()).max():.2e}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_export.py -q`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add cr64/export_onnx.py tests/test_export.py
git commit -m "feat: add NCHW opset17 ONNX export with ORT parity"
```

---

### Task 8: C++ build, vendored decoder, DNN parity

**Files:**
- Create: `cpp/CMakeLists.txt`, `cpp/cr64_parity.cpp`
- Copy: `cpp/decode_bench.cpp` from `../opt_Aruco/work_dirs/cpp_decode/decode_bench.cpp` (project-owned, 12KB; verify no AGPL headers)

**Interfaces:**
- Build produces `cpp/build/Release/{cr64_parity.exe,decode_bench.exe}`.
- `cr64_parity` compares `cv::dnn` output against raw PyTorch tensors written by Python.

- [ ] **Step 1: Copy the decoder source and verify provenance**

Run:
```bash
cp ../opt_Aruco/work_dirs/cpp_decode/decode_bench.cpp cpp/decode_bench.cpp
head -3 cpp/decode_bench.cpp
grep -in "deeparuco\|agpl\|copyright" cpp/decode_bench.cpp || true
```
Expected: header says "C++ hybrid decoder"; no DeepArUco/AGPL strings. If any appear, stop.

- [ ] **Step 2: Write CMakeLists and parity tool**

```cmake
# cpp/CMakeLists.txt
cmake_minimum_required(VERSION 3.20)
project(cr64_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(OpenCV REQUIRED)
foreach(t cr64_parity decode_bench)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE ${OpenCV_LIBS})
endforeach()
```

```cpp
// cpp/cr64_parity.cpp
#include <opencv2/dnn.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static std::vector<float> readBin(const std::string& path, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "cannot open " << path << "\n"; std::exit(2); }
    f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
    return v;
}

static double maxDiff(const cv::Mat& a, const std::vector<float>& b) {
    CV_Assert(a.isContinuous());
    const float* p = a.ptr<float>();
    double m = 0;
    for (size_t i = 0; i < b.size(); ++i) m = std::max(m, (double)std::abs(p[i] - b[i]));
    return m;
}

int main(int argc, char** argv) {
    std::string onnx, input, hm, off;
    int size = 64;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--onnx") onnx = argv[++i];
        else if (a == "--input") input = argv[++i];
        else if (a == "--hm") hm = argv[++i];
        else if (a == "--off") off = argv[++i];
        else if (a == "--size") size = std::stoi(argv[++i]);
    }
    if (onnx.empty() || input.empty() || hm.empty() || off.empty()) return 2;
    auto x = readBin(input, size_t(3) * size * size);
    auto refHm = readBin(hm, size_t(4) * size * size);
    auto refOff = readBin(off, size_t(8) * size * size);
    int dims[] = {1, 3, size, size};
    cv::Mat blob(4, dims, CV_32F, x.data());
    cv::dnn::Net net = cv::dnn::readNetFromONNX(onnx);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    net.setInput(blob);
    std::vector<cv::Mat> outs;
    net.forward(outs, std::vector<cv::String>{"hm", "off"});
    if (outs.size() != 2) { std::cerr << "expected 2 outputs\n"; return 3; }
    double dh = maxDiff(outs[0], refHm), dof = maxDiff(outs[1], refOff);
    std::cout << "parity hm=" << dh << " off=" << dof << "\n";
    return (dh < 1e-3 && dof < 1e-3) ? 0 : 1;
}
```

- [ ] **Step 3: Generate reference tensors and ONNX**

Run:
```bash
PY=../opt_Aruco/.venv/Scripts/python.exe
mkdir -p cpp/build/ref
$PY - <<'EOF'
import numpy as np, torch
from cr64.model import Cr64Net
torch.manual_seed(0)
m = Cr64Net().eval()
x = np.random.default_rng(0).uniform(0, 1, (1, 3, 64, 64)).astype(np.float32)
with torch.no_grad():
    hm, off = m(torch.from_numpy(x))
x.tofile("cpp/build/ref/input.bin")
hm.numpy().tofile("cpp/build/ref/hm.bin")
off.numpy().tofile("cpp/build/ref/off.bin")
torch.save(m.state_dict(), "cpp/build/ref/model.pth")
EOF
$PY -m cr64.export_onnx --ckpt cpp/build/ref/model.pth --out cpp/build/ref/model.onnx --input-size 64
```

- [ ] **Step 4: Build and run parity**

Run:
```bash
cmake -S cpp -B cpp/build -G "Visual Studio 18 2026" -A x64 -DOpenCV_DIR=C:/opencv_pkg5/opencv/build
cmake --build cpp/build --config Release
PATH="/c/opencv_pkg5/opencv/build/x64/vc16/bin:$PATH" cpp/build/Release/cr64_parity.exe --onnx cpp/build/ref/model.onnx --input cpp/build/ref/input.bin --hm cpp/build/ref/hm.bin --off cpp/build/ref/off.bin --size 64
```
Expected: `parity hm=<1e-3 off=<1e-3`, exit 0. If the importer rejects an op, replace it with a supported one and re-export; do not proceed otherwise.

- [ ] **Step 5: Commit**

```bash
git add cpp/CMakeLists.txt cpp/cr64_parity.cpp cpp/decode_bench.cpp
git commit -m "feat: vendor md64 decoder and add cv::dnn parity harness"
```

---

### Task 9: Batched C++ corner probe

**Files:**
- Create: `cpp/cr64_probe.cpp`

**Interfaces:**
- CLI: `cr64_probe --in dets.tsv --out corners.tsv --onnx model.onnx --crop 64 --expand 0.2 --score-thr 0.2 --mass-min 1 --mass-max 80`.
- Input TSV rows: `image \t det_ms \t "x1 y1 x2 y2"`.
- Output TSV rows: `image \t det_ms \t corner_ms \t "x y" \t "x y" \t "x y" \t "x y"` (only boxes with four valid corners).

- [ ] **Step 1: Write the probe**

```cpp
// cpp/cr64_probe.cpp
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct Row { std::string image; double det_ms = 0; cv::Rect2f box; };

static std::vector<std::string> splitTab(const std::string& line) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= line.size()) {
        size_t b = line.find('\t', a);
        if (b == std::string::npos) b = line.size();
        out.push_back(line.substr(a, b - a));
        a = b + 1;
    }
    return out;
}

static cv::Rect cropRect(const cv::Rect2f& b, double expand, int w, int h) {
    int x1 = int(std::max(b.x - (expand * b.width + 0.5), 0.0));
    int y1 = int(std::max(b.y - (expand * b.height + 0.5), 0.0));
    int x2 = int(std::min(b.x + b.width + expand * b.width + 0.5, double(w - 1)));
    int y2 = int(std::min(b.y + b.height + expand * b.height + 0.5, double(h - 1)));
    return cv::Rect(cv::Point(x1, y1), cv::Point(x2, y2));
}

static void minmax(cv::Mat& f) {
    double lo = 0, hi = 0;
    cv::minMaxLoc(f, &lo, &hi);
    f = (f - lo) / (hi - lo + 1e-6);
}

static float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static bool geomOk(const std::array<cv::Point2f, 4>& q) {
    float cross[4];
    for (int i = 0; i < 4; ++i) {
        cv::Point2f a = q[(i + 1) % 4] - q[i];
        cv::Point2f b = q[(i + 2) % 4] - q[(i + 1) % 4];
        cross[i] = a.x * b.y - a.y * b.x;
    }
    bool pos = cross[0] > 0 && cross[1] > 0 && cross[2] > 0 && cross[3] > 0;
    bool neg = cross[0] < 0 && cross[1] < 0 && cross[2] < 0 && cross[3] < 0;
    if (!pos && !neg) return false;
    float mn = 1e9f, mx = 0;
    for (int i = 0; i < 4; ++i) {
        float d = cv::norm(q[(i + 1) % 4] - q[i]);
        mn = std::min(mn, d); mx = std::max(mx, d);
    }
    if (mn < 1e-3f || mx / mn > 4.0f) return false;
    float area = 0;
    for (int i = 0; i < 4; ++i)
        area += q[i].x * q[(i + 1) % 4].y - q[(i + 1) % 4].x * q[i].y;
    area = std::abs(area) * 0.5f;
    return area >= 0.05f && area <= 0.98f;
}

static bool decodeOne(const cv::Mat& hm, const cv::Mat& off, int n, int s,
                      float scoreThr, float massMin, float massMax,
                      std::array<cv::Point2f, 4>& out) {
    for (int k = 0; k < 4; ++k) {
        float best = -1; int br = -1, bc = -1;
        for (int r = 0; r < s; ++r) {
            const float* hk = hm.ptr<float>(n, k, r);
            for (int c = 0; c < s; ++c) {
                float v = sig(hk[c]);
                if (v < scoreThr) continue;
                bool isMax = true;
                for (int dr = -2; dr <= 2 && isMax; ++dr)
                    for (int dc = -2; dc <= 2 && isMax; ++dc) {
                        int rr = r + dr, cc = c + dc;
                        if (rr < 0 || cc < 0 || rr >= s || cc >= s) continue;
                        if (sig(hm.ptr<float>(n, k, rr)[cc]) > v) isMax = false;
                    }
                if (!isMax) continue;
                float mass = 0;
                for (int dr = -2; dr <= 2; ++dr)
                    for (int dc = -2; dc <= 2; ++dc) {
                        int rr = r + dr, cc = c + dc;
                        if (rr < 0 || cc < 0 || rr >= s || cc >= s) continue;
                        mass += sig(hm.ptr<float>(n, k, rr)[cc]);
                    }
                if (mass < massMin || mass > massMax) continue;
                float score = v * mass;
                if (score > best) { best = score; br = r; bc = c; }
            }
        }
        if (br < 0) return false;
        float ox = sig(off.ptr<float>(n, 2 * k, br)[bc]);
        float oy = sig(off.ptr<float>(n, 2 * k + 1, br)[bc]);
        out[k] = cv::Point2f((bc + ox) / s, (br + oy) / s);
    }
    return geomOk(out);
}

int main(int argc, char** argv) {
    std::string inPath, outPath, onnx;
    int crop = 64;
    double expand = 0.2;
    float scoreThr = 0.2f, massMin = 1.0f, massMax = 80.0f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in") inPath = argv[++i];
        else if (a == "--out") outPath = argv[++i];
        else if (a == "--onnx") onnx = argv[++i];
        else if (a == "--crop") crop = std::stoi(argv[++i]);
        else if (a == "--expand") expand = std::stod(argv[++i]);
        else if (a == "--score-thr") scoreThr = std::stof(argv[++i]);
        else if (a == "--mass-min") massMin = std::stof(argv[++i]);
        else if (a == "--mass-max") massMax = std::stof(argv[++i]);
    }
    if (inPath.empty() || outPath.empty() || onnx.empty()) {
        std::cerr << "usage: cr64_probe --in dets.tsv --out corners.tsv --onnx m.onnx\n";
        return 2;
    }

    std::ifstream in(inPath);
    std::vector<Row> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto p = splitTab(line);
        if (p.size() < 3) continue;
        std::stringstream ss(p[2]);
        Row r; r.image = p[0]; r.det_ms = std::stod(p[1]);
        ss >> r.box.x >> r.box.y >> r.box.width >> r.box.height;
        r.box.width -= r.box.x; r.box.height -= r.box.y;
        rows.push_back(r);
    }

    cv::dnn::Net net = cv::dnn::readNetFromONNX(onnx);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    std::ofstream out(outPath);
    std::vector<double> times;
    size_t i = 0;
    while (i < rows.size()) {
        size_t j = i;
        while (j < rows.size() && rows[j].image == rows[i].image) ++j;
        cv::Mat img = cv::imread(rows[i].image, cv::IMREAD_COLOR);
        if (img.empty()) { i = j; continue; }
        auto t0 = std::chrono::steady_clock::now();
        std::vector<cv::Mat> crops;
        std::vector<cv::Rect> rects;
        for (size_t k = i; k < j; ++k) {
            cv::Rect rc = cropRect(rows[k].box, expand, img.cols, img.rows);
            if (rc.width < 4 || rc.height < 4) continue;
            cv::Mat c;
            cv::resize(img(rc), c, cv::Size(crop, crop));
            c.convertTo(c, CV_32F);
            minmax(c);
            crops.push_back(c);
            rects.push_back(rc);
        }
        if (!crops.empty()) {
            cv::Mat blob;
            cv::dnn::blobFromImages(crops, blob, 1.0, cv::Size(crop, crop),
                                    cv::Scalar(), false, false, CV_32F);
            net.setInput(blob);
            std::vector<cv::Mat> outs;
            net.forward(outs, std::vector<cv::String>{"hm", "off"});
            std::vector<std::pair<size_t, std::array<cv::Point2f, 4>>> found;
            for (size_t k = 0; k < crops.size(); ++k) {
                std::array<cv::Point2f, 4> q;
                if (decodeOne(outs[0], outs[1], int(k), crop, scoreThr,
                              massMin, massMax, q))
                    found.push_back({k, q});
            }
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            for (auto& f : found) {
                out << rows[i].image << '\t' << rows[i].det_ms << '\t' << ms;
                for (int c = 0; c < 4; ++c) {
                    float x = rects[f.first].x + f.second[c].x * rects[f.first].width;
                    float y = rects[f.first].y + f.second[c].y * rects[f.first].height;
                    out << '\t' << x << ' ' << y;
                }
                out << '\n';
            }
        }
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        times.push_back(ms);
        i = j;
    }
    std::sort(times.begin(), times.end());
    double p50 = times.empty() ? 0 : times[times.size() / 2];
    std::cout << "imgs=" << times.size() << " corner_p50=" << p50 << "ms\n";
    return 0;
}
```

- [ ] **Step 2: Add the probe target, build, and smoke-run**

Add to `cpp/CMakeLists.txt`:
```cmake
add_executable(cr64_probe cr64_probe.cpp)
target_link_libraries(cr64_probe PRIVATE ${OpenCV_LIBS})
```

Run:
```bash
cmake -S cpp -B cpp/build -G "Visual Studio 18 2026" -A x64 -DOpenCV_DIR=C:/opencv_pkg5/opencv/build
cmake --build cpp/build --config Release --target cr64_probe
../opt_Aruco/.venv/Scripts/python.exe - <<'EOF'
import json
d = json.load(open("../opt_Aruco/work_dirs/final_e2e/fa/dets.json"))[:3]
with open("cpp/build/ref/dets.tsv", "w", encoding="utf-8") as f:
    for r in d:
        for b in r["boxes"]:
            f.write(f"{r['image']}\t{r['det_ms']}\t{b[0]} {b[1]} {b[2]} {b[3]}\n")
EOF
PATH="/c/opencv_pkg5/opencv/build/x64/vc16/bin:$PATH" cpp/build/Release/cr64_probe.exe --in cpp/build/ref/dets.tsv --out cpp/build/ref/corners.tsv --onnx cpp/build/ref/model.onnx --score-thr 0 --mass-min 0 --mass-max 1e9
wc -l cpp/build/ref/corners.tsv
```
Expected: exit 0; either zero or some rows, each with 4 finite `x y` pairs. (Random weights may fail geometry; this only checks the plumbing.)

- [ ] **Step 3: Commit**

```bash
git add cpp/cr64_probe.cpp
git commit -m "feat: add batched cv::dnn corner probe"
```

---

### Task 10: Evaluation assets, Python inference, hit metric

**Files:**
- Create: `tools/sanitize_assets.py`, `cr64/infer.py`, `cr64/evaluate.py`, `tests/test_assets.py`, `tests/test_hit_metric.py`
- Create assets: `assets/dets/{fa,gplus_ho,liu4k}.json`, `assets/gt/{fa,gplus_ho,liu4k}.json`, `assets/decoder/md64_dict.onnx`, `assets/ASSETS.md`

**Interfaces:**
- `cr64.infer.CornerRunner(onnx_path, input_size=64, norm="minmax")`; `.run(image_bgr, boxes, expand=0.2, score_thr=0.2, mass_range=(1,80)) -> (list[np.ndarray(4,2)], corner_ms)`.
- `cr64.evaluate.run_set(set_name, onnx, out_dir, backend="python"|"cpp", tolerance=10.0) -> dict` with `n_gt, hit, extra_per_img, det_ms, corner_ms, dec_ms, total_ms, n_gt_all`.
- `cr64.evaluate.quad_dist(a, b) -> float` (rotation- and reversal-invariant mean corner distance). `hit` counts GT only on images with at least one decoded marker, matching `opt_Aruco`'s `eval_cpp`; `n_gt_all` is reported separately.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_assets.py
from tools.sanitize_assets import ann_name, dataset_key


def test_dataset_keys():
    assert dataset_key("fa", "D:/x/data/raw/flyingarucov2/000000000089.jpg") == "000000000089.jpg"
    assert dataset_key("liu4k", "D:/x/data/raw/liu4k/liu4k_markers_1024/441.jpg") == "441.jpg"
    assert dataset_key("gplus_ho", "D:/x/data/raw/gplus_aruco/seq_00/00/0001.jpg") == "seq_00/00/0001.jpg"


def test_ann_names():
    assert ann_name("fa", "000000000089.jpg") == "000000000089.json"
    assert ann_name("gplus_ho", "seq_00/00/0001.jpg") == "00_0001.json"
```

```python
# tests/test_hit_metric.py
import numpy as np

from cr64.evaluate import quad_dist, score


def _q(x, y, s=10):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)


def test_quad_dist_rotation_invariance():
    a = _q(0, 0)
    assert quad_dist(a, np.roll(a, 2, axis=0)) < 1e-6
    assert quad_dist(a, np.roll(a, 1, axis=0)) < 1e-6


def test_score_hit_and_extra():
    gt = {"img.jpg": [{"marker_id": 7, "corners": _q(0, 0)}]}
    preds = {"img.jpg": [(7, _q(0, 0)), (9, _q(100, 100))]}
    m = score(preds, gt, tol=10.0)
    assert m["n_gt"] == 1 and m["hit"] == 1 and m["extra_per_img"] == 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_assets.py tests/test_hit_metric.py -q`
Expected: FAIL with missing modules.

- [ ] **Step 3: Write the asset sanitizer**

```python
# tools/sanitize_assets.py
"""Freeze final_e2e dets/GT into path-free repo assets."""
import argparse
import json
import re
import shutil
from pathlib import Path

from cr64.constants import DICT_NAMES

SETS = ("fa", "gplus_ho", "liu4k")
ROOT = Path(__file__).resolve().parents[1]


def dataset_key(set_name, image_path):
    p = Path(str(image_path).replace("\\", "/"))
    if set_name == "gplus_ho":
        m = re.search(r"(seq_\d+/\d+/\d+\.jpg)$", str(p))
        return m.group(1) if m else p.name
    return p.name


def ann_name(set_name, key):
    if set_name == "gplus_ho":
        m = re.match(r"seq_(\d+)/\d+/(\d+)\.jpg$", key)
        return f"{m.group(1)}_{m.group(2)}.json"
    return Path(key).stem + ".json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-e2e", default="../opt_Aruco/work_dirs/final_e2e")
    ap.add_argument("--ann-fa", default="../opt_Aruco/data/raw/flyingarucov2_ann")
    ap.add_argument("--ann-gplus", default="../opt_Aruco/data/labelv2_gplus_ho/ann")
    ap.add_argument("--ann-liu", default="../opt_Aruco/data/raw/liu4k_ann")
    ap.add_argument("--decoder", default="../opt_Aruco/work_dirs/multidict_decoder/md64_dict.onnx")
    ap.add_argument("--detector", default="../opt_Aruco/release/yunet_aruco_n_v62_mixreal3.onnx")
    ap.add_argument("--out", default=str(ROOT / "assets"))
    args = ap.parse_args()
    anns = {"fa": Path(args.ann_fa), "gplus_ho": Path(args.ann_gplus),
            "liu4k": Path(args.ann_liu)}
    out = Path(args.out)
    (out / "dets").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    (out / "decoder").mkdir(parents=True, exist_ok=True)
    (out / "detector").mkdir(parents=True, exist_ok=True)
    for set_name in SETS:
        dets = json.loads((Path(args.final_e2e) / set_name / "dets.json")
                          .read_text(encoding="utf-8"))
        det_out, gt_out = [], {}
        for rec in dets:
            key = dataset_key(set_name, rec["image"])
            boxes = [list(map(float, b)) for b in rec["boxes"]]
            det_out.append({"image": key, "h": rec["h"], "w": rec["w"],
                            "det_ms": rec["det_ms"], "boxes": boxes})
            ann = json.loads((anns[set_name] / ann_name(set_name, key))
                             .read_text(encoding="utf-8"))
            gt_out[key] = [
                {"dict_name": b["dict_name"], "marker_id": int(b["marker_id"]),
                 "corners": b["corners"]}
                for b in ann["boxes"]
                if b.get("dict_name") in DICT_NAMES and b.get("corners")]
        (out / "dets" / f"{set_name}.json").write_text(
            json.dumps(det_out), encoding="utf-8")
        (out / "gt" / f"{set_name}.json").write_text(
            json.dumps(gt_out), encoding="utf-8")
        print(set_name, "imgs", len(det_out),
              "gt", sum(len(v) for v in gt_out.values()))
    shutil.copyfile(args.decoder, out / "decoder" / "md64_dict.onnx")
    shutil.copyfile(args.detector, out / "detector" / "yunet_aruco_v62_mixreal3.onnx")
    (out / "ASSETS.md").write_text(
        "# Evaluation assets\n\n"
        "- `dets/*.json`: frozen detector boxes from `opt_Aruco/final_e2e`; "
        "images identified by dataset-relative keys.\n"
        "- `gt/*.json`: ground-truth corners filtered to the 17 md64 dictionaries.\n"
        "- `decoder/md64_dict.onnx`: project-owned md64 decoder weights.\n"
        "- `detector/yunet_aruco_v62_mixreal3.onnx`: project-owned detector, "
        "included for provenance; evaluation uses the frozen dets and does not "
        "rerun detection.\n\n"
        "Datasets are CC-BY-4.0 and are not redistributed here. "
        "Set roots in `configs/datasets.yaml`.\n", encoding="utf-8")
    print("assets written to", out)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Write Python inference and evaluator**

```python
# cr64/infer.py
import time

import cv2
import numpy as np

from cr64.data import crop_window, normalize_crop
from cr64.decode import decode_heatmaps
from cr64.constants import SIZE


class CornerRunner:
    def __init__(self, onnx_path, input_size=SIZE, norm="minmax"):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path),
                                         providers=["CPUExecutionProvider"])
        self.input_size = int(input_size)
        self.norm = norm

    def run(self, image, boxes, expand=0.2, score_thr=0.2,
            mass_range=(1.0, 80.0)):
        t0 = time.perf_counter()
        crops, rects = [], []
        h, w = image.shape[:2]
        for box in boxes:
            x1, y1, x2, y2 = crop_window(box, expand, w, h)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crop = cv2.resize(image[int(y1):int(y2), int(x1):int(x2)],
                              (self.input_size, self.input_size),
                              interpolation=cv2.INTER_LINEAR)
            crops.append(normalize_crop(crop, self.norm).transpose(2, 0, 1))
            rects.append((x1, y1, x2 - x1, y2 - y1))
        out = []
        if crops:
            blob = np.stack(crops).astype(np.float32)
            hm, off = self.sess.run(None, {"input": blob})
            for i, (x, y, ww, hh) in enumerate(rects):
                q = decode_heatmaps(hm[i], off[i], score_thr=score_thr,
                                    mass_range=mass_range)
                if q is None:
                    continue
                out.append(np.stack([x + q[:, 0] * ww, y + q[:, 1] * hh],
                                    axis=1).astype(np.float32))
        return out, (time.perf_counter() - t0) * 1000.0
```

```python
# cr64/evaluate.py
import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from cr64.infer import CornerRunner

ROOT = Path(__file__).resolve().parents[1]
ENV = {"fa": "CR64_FA_ROOT", "gplus_ho": "CR64_GPLUS_ROOT",
       "liu4k": "CR64_LIU_ROOT"}


def dataset_root(set_name, config="configs/datasets.yaml"):
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    root = os.environ.get(ENV[set_name]) or cfg.get(set_name)
    if not root:
        raise SystemExit(f"set {ENV[set_name]} or configs/datasets.yaml")
    return Path(root)


def quad_dist(a, b):
    a = np.asarray(a, np.float32).reshape(4, 2)
    b = np.asarray(b, np.float32).reshape(4, 2)
    best = 1e9
    for f in (b, b[::-1]):
        for k in range(4):
            best = min(best, float(np.linalg.norm(
                a - np.roll(f, k, axis=0), axis=1).mean()))
    return best


def score(preds, gt, tol=10.0):
    n_gt = hit = extra = 0
    for key, items in preds.items():
        gb = gt.get(key, [])
        n_gt += len(gb)
        matched = set()
        for mid, quad in items:
            near = [(i, quad_dist(quad, g["corners"])) for i, g in enumerate(gb)
                    if g["marker_id"] == mid]
            free = [(i, d) for i, d in near if d <= tol and i not in matched]
            if free:
                matched.add(min(free, key=lambda t: t[1])[0])
            else:
                extra += 1
        hit += len(matched)
    n_img = max(len(preds), 1)
    return {"n_gt": n_gt, "hit": hit / max(n_gt, 1),
            "extra_per_img": extra / n_img}
```

Add `run_set` and CLI in the same file (Step 5 below) to keep Step 4 concise.

- [ ] **Step 5: Add run_set and CLI**

```python
def _load(set_name):
    dets = json.loads((ROOT / "assets/dets" / f"{set_name}.json")
                      .read_text(encoding="utf-8"))
    gt = json.loads((ROOT / "assets/gt" / f"{set_name}.json")
                    .read_text(encoding="utf-8"))
    return dets, gt


def run_set(set_name, onnx, out_dir, backend="python", tolerance=10.0,
            score_thr=0.2, mass_min=1.0, mass_max=80.0, input_size=64,
            norm="minmax"):
    import cv2
    dets, gt = _load(set_name)
    root = dataset_root(set_name)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, preds = [], {}
    det_ms, corner_ms = {}, {}
    runner = CornerRunner(onnx, input_size=input_size, norm=norm) if backend == "python" else None
    dets_tsv = out / "dets.tsv"
    with open(dets_tsv, "w", encoding="utf-8") as f:
        for rec in dets:
            path = str(root / rec["image"])
            for b in rec["boxes"]:
                f.write(f"{path}\t{rec['det_ms']}\t{b[0]} {b[1]} {b[2]} {b[3]}\n")
    if backend == "python":
        for rec in dets:
            path = str(root / rec["image"])
            img = cv2.imread(path)
            if img is None:
                continue
            quads, ms = runner.run(img, [b[:4] for b in rec["boxes"]],
                                   score_thr=score_thr,
                                   mass_range=(mass_min, mass_max))
            det_ms[path] = rec["det_ms"]
            corner_ms[path] = ms
            preds.setdefault(path, [])
            for q in quads:
                preds[path].append(q)
        corners_tsv = out / "corners.tsv"
        with open(corners_tsv, "w", encoding="utf-8") as f:
            for path, quads in preds.items():
                for q in quads:
                    f.write(f"{path}\t{det_ms[path]}\t{corner_ms[path]}")
                    for x, y in q:
                        f.write(f"\t{x} {y}")
                    f.write("\n")
    else:
        corners_tsv = out / "corners.tsv"
        exe = ROOT / "cpp/build/Release/cr64_probe.exe"
        probe_time = out / "corner_time.tsv"
        subprocess.run([str(exe), "--in", str(dets_tsv), "--out",
                        str(corners_tsv), "--onnx", str(onnx),
                        "--crop", str(input_size),
                        "--score-thr", str(score_thr),
                        "--mass-min", str(mass_min),
                        "--mass-max", str(mass_max),
                        "--time", str(probe_time)], check=True)
        for line in corners_tsv.read_text(encoding="utf-8").splitlines():
            p = line.split("\t")
            if len(p) < 7:
                continue
            q = np.array([[float(v) for v in pt.split()] for pt in p[3:7]],
                         np.float32)
            preds.setdefault(p[0], []).append(q)
        for rec in dets:
            det_ms[str(root / rec["image"])] = rec["det_ms"]
        for line in probe_time.read_text(encoding="utf-8").splitlines():
            p = line.split("\t")
            if len(p) >= 2:
                corner_ms[p[0]] = float(p[1])

    pred_tsv = out / "pred.tsv"
    time_tsv = out / "decode_time.tsv"
    env = os.environ.copy()
    env["PATH"] = "C:/opencv_pkg5/opencv/build/x64/vc16/bin" + os.pathsep + env["PATH"]
    subprocess.run([str(ROOT / "cpp/build/Release/decode_bench.exe"),
                    "--in", str(corners_tsv), "--pred", str(pred_tsv),
                    "--time", str(time_tsv), "--onnx",
                    str(ROOT / "assets/decoder/md64_dict.onnx"),
                    "--hthr", "0.15"], check=True, env=env)
    key_of = {str(root / k): k for k in gt}
    decoded = {}
    for line in pred_tsv.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) < 8:
            continue
        key = key_of.get(p[0])
        if key is None:
            continue
        decoded.setdefault(key, []).append(
            (int(p[1]), np.array([[float(v) for v in pt.split()]
                                  for pt in p[4:8]], np.float32)))
    m = score(decoded, gt, tolerance)
    dec_map = {}
    for line in time_tsv.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 2:
            dec_map[parts[0]] = float(parts[1])
    times = list(dec_map.values())
    keys = list(corner_ms)
    m.update({
        "n_gt_all": sum(len(v) for v in gt.values()),
        "corner_valid_rate": sum(1 for qs in preds.values() if qs) / max(len(dets), 1),
        "det_ms": statistics.median(det_ms.values()) if det_ms else 0,
        "corner_ms": statistics.median(corner_ms.values()) if corner_ms else 0,
        "dec_ms": statistics.median(times) if times else 0,
        "total_ms": statistics.median(
            [det_ms.get(k, 0) + corner_ms.get(k, 0) + dec_map.get(k, 0)
             for k in keys]) if keys else 0,
        "set": set_name, "backend": backend,
    })
    (out / "results.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["fa", "gplus_ho", "liu4k"])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--backend", default="python", choices=["python", "cpp"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=10.0)
    ap.add_argument("--score-thr", type=float, default=0.2)
    ap.add_argument("--mass-min", type=float, default=1.0)
    ap.add_argument("--mass-max", type=float, default=80.0)
    ap.add_argument("--input-size", type=int, default=64)
    ap.add_argument("--norm", default="minmax", choices=["minmax", "255"])
    args = ap.parse_args()
    m = run_set(args.set, args.onnx, args.out, args.backend, args.tol,
                args.score_thr, args.mass_min, args.mass_max, args.input_size,
                args.norm)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Build assets and run tests**

Run:
```bash
../opt_Aruco/.venv/Scripts/python.exe tools/sanitize_assets.py
../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_assets.py tests/test_hit_metric.py -q
```
Expected: assets written; GT counts `fa 502 / gplus_ho 200 / liu4k 950`; 4 tests passed. If counts differ, stop and investigate the frozen dets before proceeding.

- [ ] **Step 7: Commit**

```bash
git add tools/sanitize_assets.py cr64/infer.py cr64/evaluate.py tests/test_assets.py tests/test_hit_metric.py assets
git commit -m "feat: freeze path-free eval assets and add hit@10 evaluator"
```

---

### Task 11: E1 training, export, three-set evaluation

**Files:**
- Create: `docs/experiments.md`
- Outputs (gitignored): `runs/cr64_64/`, `weights/cr64_64.onnx`, `runs/e1/*/results.json`

**Interfaces:**
- Consumes Tasks 3–10. Produces the first acceptance table.

- [ ] **Step 1: Prepare local dataset roots**

Run:
```bash
cp configs/datasets.example.yaml configs/datasets.yaml
# edit configs/datasets.yaml to point at the local roots used by the frozen dets
../opt_Aruco/.venv/Scripts/python.exe -c "from cr64.evaluate import dataset_root; print(dataset_root('fa'), dataset_root('gplus_ho'), dataset_root('liu4k'))"
```
Expected: three existing directories.

- [ ] **Step 2: Train the 64px baseline**

Run (background, log to `runs/e1_train.log`):
```bash
../opt_Aruco/.venv/Scripts/python.exe -m cr64.train \
  --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
  --input-size 64 --norm minmax --epochs 30 --batch-size 64 --lr 1e-3 \
  --workers 4 --out runs/cr64_64 > runs/e1_train.log 2>&1
```
Expected: `log.jsonl` shows val_corner_norm decreasing; `runs/cr64_64/best.pth` exists. If val plateaus by epoch 15, stop early and use best.

- [ ] **Step 3: Export and evaluate**

Run:
```bash
../opt_Aruco/.venv/Scripts/python.exe -m cr64.export_onnx --ckpt runs/cr64_64/best.pth --out weights/cr64_64.onnx --input-size 64
for s in fa gplus_ho liu4k; do
  ../opt_Aruco/.venv/Scripts/python.exe -m cr64.evaluate --set $s --onnx weights/cr64_64.onnx --out runs/e1/$s
done
```
Expected: three `results.json` files. Record hit, extra, corner_ms, total_ms.

- [ ] **Step 4: Write the E1 report and gate**

Append to `docs/experiments.md` (generated from the result files):
```bash
{
  echo "## E1: 64px baseline ($(date +%F))"
  echo
  echo "| set | hit | extra/img | corner_ms | total_ms |"
  echo "|---|---:|---:|---:|---:|"
  ../opt_Aruco/.venv/Scripts/python.exe - <<'EOF'
import json
for s in ["fa", "gplus_ho", "liu4k"]:
    m = json.load(open(f"runs/e1/{s}/results.json"))
    print(f"| {s} | {m['hit']:.3f} | {m['extra_per_img']:.2f} | "
          f"{m['corner_ms']:.1f} | {m['total_ms']:.1f} |")
EOF
  echo
  echo "Reference: .904 / 1.000 / .835; corner_ms 8.6 / 7.1 / 14.9."
} >> docs/experiments.md
```
Gate: pass only if all hits >= reference and extra <= 0.6/0.99/2.08.

- [ ] **Step 5: Commit the report and code**

```bash
git add docs/experiments.md
git commit -m "docs: record E1 64px baseline results"
```

---

### Task 12: C++ accuracy and latency validation

**Files:**
- Modify: none (uses Task 9 probe and Task 10 evaluator)

**Interfaces:**
- Produces three `runs/cpp/*/results.json` and a comparison table.

- [ ] **Step 1: Run the C++ backend on all three sets**

Run:
```bash
for s in fa gplus_ho liu4k; do
  ../opt_Aruco/.venv/Scripts/python.exe -m cr64.evaluate --set $s --onnx weights/cr64_64.onnx --backend cpp --out runs/cpp/$s
done
```
Expected: hit within 0.005 of Python results; corner_ms p50 reported.

- [ ] **Step 2: Compare against reference latency**

Run:
```bash
../opt_Aruco/.venv/Scripts/python.exe - <<'EOF'
import json
ref = {"fa": 2.7, "gplus_ho": 2.2, "liu4k": 5.3}
for s, r in ref.items():
    m = json.load(open(f"runs/cpp/{s}/results.json"))
    print(s, "corner_ms", round(m["corner_ms"], 2), "ref", r,
          "PASS" if m["corner_ms"] <= r else "FAIL")
EOF
```
Expected: PASS on all three. If FAIL, first confirm timing excludes imread and batches all boxes per image; then profile preprocess vs forward vs decode and optimize the largest bucket. Do not quantize.

- [ ] **Step 3: Record results**

Append a `## C++ latency` table to `docs/experiments.md` with both backends and the reference. Commit:
```bash
git add docs/experiments.md
git commit -m "docs: record C++ corner latency against reference"
```

---

### Task 13: Ablations (E2-E6), only when E1 misses or to widen margin

**Files:**
- Modify: `cr64/train.py` (add `--no-aug`), `tests/test_decode.py` (add threshold test)
- Outputs (gitignored): `runs/cr64_96/`, `runs/e2..e6/`

**Interfaces:**
- Consumes E1 weights and evaluator. Each experiment ends with a comparison table row.

- [ ] **Step 1: Add the missing flag and test**

`cr64/train.py` argparse:
```python
ap.add_argument("--no-aug", action="store_true")
```
Dataset creation:
```python
augment=not args.no_aug,
```
Seeds follow the same `torch.manual_seed(0)` and `np.random.seed(0)`.

Append to `tests/test_decode.py`:
```python
def test_score_threshold_rejects():
    c = np.array([[0.2, 0.3], [0.8, 0.25], [0.82, 0.75], [0.18, 0.78]], np.float32)
    hm, off = _input_from_corners(c)
    assert decode_heatmaps(hm, off, score_thr=2.0) is None
```

Run: `../opt_Aruco/.venv/Scripts/python.exe -m pytest tests/test_decode.py -q`
Expected: 4 passed. Commit:
```bash
git add cr64/train.py tests/test_decode.py
git commit -m "feat: add no-aug switch and threshold rejection test"
```

- [ ] **Step 2: E2 input size 96**

Run:
```bash
PY=../opt_Aruco/.venv/Scripts/python.exe
$PY -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
  --input-size 96 --norm minmax --epochs 30 --batch-size 64 --lr 1e-3 \
  --workers 4 --out runs/cr64_96
$PY -m cr64.export_onnx --ckpt runs/cr64_96/best.pth --out weights/cr64_96.onnx --input-size 96
for s in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $s --onnx weights/cr64_96.onnx --input-size 96 --out runs/e2/$s
done
```
Accept only if: gain >= 0.005 on at least two sets, no set loses > 0.005, and C++ `--input-size 96 --backend cpp` still meets the latency reference.

- [ ] **Step 3: E3 normalization /255**

Run:
```bash
$PY -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
  --input-size 64 --norm 255 --epochs 30 --batch-size 64 --lr 1e-3 \
  --workers 4 --out runs/cr64_255
$PY -m cr64.export_onnx --ckpt runs/cr64_255/best.pth --out weights/cr64_255.onnx --input-size 64
for s in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $s --onnx weights/cr64_255.onnx --norm 255 --out runs/e3/$s
done
```
Note: evaluation must use `--norm 255` too: `--norm 255` is already a CLI flag on `cr64.evaluate` and is passed to `CornerRunner`. Accept only if it beats E1 on two sets with no loss elsewhere.

- [ ] **Step 4: E4 decode thresholds (no retraining)**

Run:
```bash
for thr in 0.15 0.20 0.30; do
  for s in fa gplus_ho liu4k; do
    $PY -m cr64.evaluate --set $s --onnx weights/cr64_64.onnx \
      --score-thr $thr --mass-min 1 --mass-max 80 --out runs/e4/${s}_thr${thr}
  done
done
for mm in "0.5 40" "1 60" "2 80"; do
  set -- $mm
  for s in fa gplus_ho liu4k; do
    $PY -m cr64.evaluate --set $s --onnx weights/cr64_64.onnx \
      --mass-min $1 --mass-max $2 --out runs/e4/${s}_mass$1_$2
  done
done
```
Accept a setting only if it gains >= 0.005 hit on at least one set and loses <= 0.005 on the others, with extra not rising.

- [ ] **Step 5: E5 augmentation on/off**

Run:
```bash
$PY -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
  --input-size 64 --norm minmax --epochs 30 --no-aug --out runs/cr64_noaug
$PY -m cr64.export_onnx --ckpt runs/cr64_noaug/best.pth --out weights/cr64_noaug.onnx --input-size 64
for s in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $s --onnx weights/cr64_noaug.onnx --out runs/e5/$s
done
```
Accept only if E1 showed a train/valid gap and no-aug improves two sets without hurting the third. Interpretation note: under `minmax`, linear gain/bias augmentation cancels except at clipping bounds, so E5's photometric conclusion must come from the `norm=255` arm (E3), never from the min-max arm.

- [ ] **Step 6: E6 sigma / offset weight (short schedule)**

Run each variant for 10 epochs (same seed), compare on `valid` first, then evaluate the best one on all sets:
```bash
for sd in 4 6 8; do
  $PY -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
    --input-size 64 --epochs 10 --sigma-div $sd --out runs/e6/sigma$sd
done
for ow in 1 2 4; do
  $PY -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
    --input-size 64 --epochs 10 --offset-weight $ow --out runs/e6/offset$ow
done
```
Accept only if the winner beats E1 after a full 30-epoch retrain.

- [ ] **Step 7: Record all ablation rows and commit**

Generate the table from `runs/e*/**/results.json`, append to `docs/experiments.md`, and commit:
```bash
git add docs/experiments.md cr64/train.py tests/test_decode.py
git commit -m "docs: record E2-E6 ablations"
```

---

### Task 14: Final acceptance, weights, docs, push

**Files:**
- Modify: `README.md`, `.gitignore`, `NOTICE`, `docs/experiments.md`
- Add: `weights/cr64_64.onnx`, `runs/cr64_64/best.pth` copied to `weights/cr64_64.pth`

- [ ] **Step 1: Verify the acceptance gate from fresh result files**

Run:
```bash
../opt_Aruco/.venv/Scripts/python.exe - <<'EOF'
import json
ref = {"fa": (.904, .6), "gplus_ho": (1.000, .99), "liu4k": (.835, 2.08)}
ok = True
for s, (hit_ref, extra_ref) in ref.items():
    m = json.load(open(f"runs/e1/{s}/results.json"))
    c = json.load(open(f"runs/cpp/{s}/results.json"))
    good = (m["hit"] >= hit_ref and m["extra_per_img"] <= extra_ref
            and c["corner_ms"] <= {"fa": 2.7, "gplus_ho": 2.2, "liu4k": 5.3}[s])
    ok &= good
    print(s, "hit", round(m["hit"], 3), "extra", round(m["extra_per_img"], 2),
          "corner_ms", round(c["corner_ms"], 2), "PASS" if good else "FAIL")
print("ACCEPT" if ok else "NOT ACCEPTED")
EOF
```
Expected: `ACCEPT`. If `NOT ACCEPTED`, do not claim success; continue Task 13 or report the gap with attribution numbers.

- [ ] **Step 2: Publish weights and write the final README**

Run:
```bash
mkdir -p weights
cp runs/cr64_64/best.pth weights/cr64_64.pth
```
Edit `.gitignore` to remove the `weights/` ignore line. Update `README.md` with:
- acceptance table (hit, extra, corner_ms Python/C++, reference row);
- reproduction commands (download, cache, train, export, evaluate);
- license/attribution section pointing at `NOTICE` and `assets/ASSETS.md`;
- explicit statement that DeepArUco code/weights are not included.

- [ ] **Step 3: Run the public-release hygiene scan**

Run:
```bash
grep -RIn "D:/code\|C:/Users\|LiaoZiqi\|[A-Za-z0-9._%+-]@[A-Za-z0-9.-]*\." \
  --include=*.py --include=*.md --include=*.yaml --include=*.cpp --include=*.json \
  . | grep -v "docs/superpowers" || true
git grep -n "deeparuco" -- . ':!docs/superpowers' || true
```
Expected: no personal absolute paths, no personal email, no AGPL code references outside docs that describe the reference baseline. Fix any hits before pushing.

- [ ] **Step 4: Final test suite and commit**

Run:
```bash
../opt_Aruco/.venv/Scripts/python.exe -m pytest -q
git add README.md .gitignore NOTICE docs/experiments.md weights
git commit -m "release: cr64 weights, acceptance table, and attribution"
```

- [ ] **Step 5: Push**

Run:
```bash
git push origin main
```
Expected: push succeeds. If the remote does not exist, run the Task 1 Step 6 command and push again.

---

## Self-Review

**Spec coverage**

| Spec section | Plan tasks |
|---|---|
| §3 acceptance table | Tasks 10-12, 14 |
| §4 license / clean-room | Tasks 1, 8, 14 |
| §5 data / splits / augmentation | Tasks 2-3 |
| §6 model / losses | Task 4 |
| §7 decoder | Task 5 |
| §8 speed / ONNX / cv::dnn | Tasks 7-9, 12 |
| §9 evaluation / E1-E6 | Tasks 10-13 |
| §10 repository structure | Tasks 1-14 |
| §11 risks / gates | Tasks 11-14 |
| §12 milestones | Tasks 1-14 |

**Placeholder scan:** no `TBD`, `TODO`, or `...` remain in executable steps; result tables are generated from `results.json`.

**Type consistency:**
- `RegLumaDataset` returns `(x, hm, off, cells)` everywhere; `sigma_div` is a constructor argument and is passed by `train.py`.
- `decode_argmax` / `decode_heatmaps` return normalized `[4,2]` or `None`, matching `infer.py` and `train.py`.
- `CornerRunner.run` returns `(list[np.ndarray], ms)`; `run_set` consumes exactly that.
- `score(preds, gt)` expects `preds[key] = [(marker_id, quad), ...]`; the evaluator and tests agree.
- ONNX names are `input`, `hm`, `off` in export, Python inference, C++ parity, and C++ probe.
- C++ probe output field order `image, det_ms, corner_ms, 4x "x y"` matches `run_set` parsing and `decode_bench` input.

**Known deliberate scope cuts:** E2-E6 run only when E1 misses or when extra margin is wanted; the 128px small-marker branch remains a future phase per spec.
