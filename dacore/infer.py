"""Frozen-detection inference for ``DaCoreUNet``: dets JSON -> corners TSV.

One image is read once; every detection box is cropped with the same
``expand`` arithmetic as the cr64 pipeline (clamped to the image), resized to
64x64, min-max normalized per crop, and all boxes of the image go through a
single batched forward. Each heatmap is decoded by ``dacore.decode`` (blob
top-4, a box with fewer than four blobs is dropped) and the surviving quads are
mapped to image pixels with the ``-0.5`` pixel-center convention.

The output is the TSV ``cr64.evaluate --corners-tsv`` reads
(``image \\t det_ms \\t corner_ms \\t "x y" x4`` with resolved image paths) plus
the ``<out>.time.tsv`` sidecar, which times *every* processed image - including
images whose boxes all failed to decode, since those still paid the forward.
This stage only produces corners; decoding ids is the separate md64 decoder.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from cr64.data import crop_window
from cr64.evaluate import dataset_root
from dacore.data import minmax_crop
from dacore.decode import heatmap_to_corners, map_quad
from dacore.model import DaCoreUNet

ROOT = Path(__file__).resolve().parents[1]
SIZE = 64


def time_sidecar_path(out):
    """``runs/x/fa.tsv`` -> ``runs/x/fa.tsv.time.tsv`` (the cpp sidecar style)."""
    return Path(f"{out}.time.tsv")


def format_corner_row(image, det_ms, corner_ms, quad):
    """One corners-TSV row: path, det_ms, corner_ms, then four ``x y`` cells."""
    q = np.asarray(quad, np.float32).reshape(4, 2)
    pts = "".join(f"\t{float(x)} {float(y)}" for x, y in q)
    return f"{image}\t{det_ms}\t{corner_ms}{pts}\n"


def format_time_row(image, corner_ms):
    """One sidecar row: ``image \\t corner_ms``."""
    return f"{image}\t{corner_ms}\n"


def write_outputs(out, records):
    """Write ``(image, det_ms, corner_ms, [quad])`` records; return the quad count.

    ``out`` gets one row per quad and the sidecar one row per record, so an
    image that decoded nothing is still timed. Parent directories are created.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_quads = 0
    with open(out, "w", encoding="utf-8") as f, \
            open(time_sidecar_path(out), "w", encoding="utf-8") as tf:
        for image, det_ms, corner_ms, quads in records:
            tf.write(format_time_row(image, corner_ms))
            for q in quads:
                f.write(format_corner_row(image, det_ms, corner_ms, q))
                n_quads += 1
    return n_quads


def load_model(ckpt, device):
    """Checkpoint (a plain ``state_dict``) -> eval-mode ``DaCoreUNet``."""
    model = DaCoreUNet().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return model


def infer_image(model, image, boxes, expand=0.2, size=SIZE, device="cpu"):
    """One image: ``[(x1,y1,x2,y2)]`` -> ``(list[quad], corner_ms)``.

    Timing covers crop, resize, normalize, the batched forward and the decode,
    so it is comparable with ``corner_ms`` from the cr64 corner stages.
    """
    t0 = time.perf_counter()
    h, w = image.shape[:2]
    crops, rects = [], []
    for box in boxes:
        x1, y1, x2, y2 = crop_window(box[:4], expand, w, h)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        crop = cv2.resize(image[int(y1):int(y2), int(x1):int(x2)],
                          (size, size), interpolation=cv2.INTER_LINEAR)
        crops.append(minmax_crop(crop).transpose(2, 0, 1))
        rects.append((x1, y1, x2 - x1, y2 - y1))
    quads = []
    if crops:
        batch = torch.from_numpy(np.stack(crops)).float().to(device)
        with torch.no_grad():
            heatmaps = model(batch).cpu().numpy()
        for i, rect in enumerate(rects):
            q = heatmap_to_corners(heatmaps[i])
            if q is not None:
                quads.append(map_quad(rect, q))
    return quads, (time.perf_counter() - t0) * 1000.0


def iter_records(dets, root, model, expand=0.2, size=SIZE, device="cpu"):
    """Yield ``(resolved_path, det_ms, corner_ms, quads)`` for each readable image.

    Unreadable images are skipped entirely (nothing was processed); every image
    whose pixels loaded is yielded, even when no box decoded.
    """
    for rec in dets:
        path = str(Path(root) / rec["image"])
        img = cv2.imread(path)
        if img is None:
            continue
        quads, ms = infer_image(model, img, [b[:4] for b in rec["boxes"]],
                                expand=expand, size=size, device=device)
        yield path, rec["det_ms"], ms, quads


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["fa", "gplus_ho", "liu4k"])
    ap.add_argument("--ckpt", default="runs/da_core/best.pth")
    ap.add_argument("--out", default=None,
                    help="output TSV (default runs/da_core/<set>.tsv)")
    ap.add_argument("--expand", type=float, default=0.2)
    args = ap.parse_args()

    out = Path(args.out) if args.out else Path("runs/da_core") / f"{args.set}.tsv"
    dets = json.loads((ROOT / "assets/dets" / f"{args.set}.json")
                      .read_text(encoding="utf-8"))
    root = dataset_root(args.set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    # One throwaway forward: the first convolution pays the kernel-init cost
    # (seconds on this box), which would otherwise land on image 1's corner_ms.
    # Batch 8 matches the usual boxes-per-image, so its shape is primed too.
    with torch.no_grad():
        model(torch.zeros(8, 3, SIZE, SIZE, device=device))

    t0 = time.perf_counter()
    n_img = 0

    def counted():
        nonlocal n_img
        for rec in iter_records(dets, root, model, expand=args.expand,
                                device=device):
            n_img += 1
            if n_img % 50 == 0:
                print(f"{n_img}/{len(dets)} images", file=sys.stderr, flush=True)
            yield rec

    n_quads = write_outputs(out, counted())
    print(f"{args.set}: {n_img}/{len(dets)} images, {n_quads} quads, "
          f"{time.perf_counter() - t0:.1f}s -> {out} "
          f"(+{time_sidecar_path(out).name})", flush=True)


if __name__ == "__main__":
    main()
