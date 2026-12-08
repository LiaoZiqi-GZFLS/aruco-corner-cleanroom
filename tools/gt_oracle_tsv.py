"""GT-quad oracle corners TSV: one row per ground-truth marker, no corner model.

The rows are in the ``image \\t det_ms \\t corner_ms \\t "x y" x4`` layout that
``cr64.evaluate`` and ``cpp/decode_bench.cpp`` consume, with the GT corners in
place of a predicted quad, so the shared decoder can be scored on corners that
are exact by construction. That isolates the decoder: whatever the oracle still
misses is either an unreachable code or an id the codebook cannot express, not
corner placement.

``det_ms`` is copied from the frozen dets record of the same image (one row per
GT marker repeats it, and ``decode_bench`` only reads the first row of an
image). ``corner_ms`` is 0 because no corner model runs, so the oracle's
``total_ms`` is "detection + decode only". Images that have GT but no dets
record are skipped, because the det protocol scores GT only on images the
detector processed.

The quads are shifted by ``PIXEL_CENTER_SHIFT`` (``-0.5`` px). The GT annotations
are recorded in the crop-to-image convention the corner stage used before E14
(+0.5 px relative to pixel centers); the decoder and the corner stage now share
the pixel-center convention (``cr64.infer.map_quad``, ``cpp/cr64_probe.cpp``), so
the diagnostic oracle has to be expressed in that same convention to stay a
like-for-like ceiling. Pass ``--shift 0`` to reproduce the pre-E14 oracle TSV.

Usage::

    python tools/gt_oracle_tsv.py --set fa --out runs/oracle/fa.tsv
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cr64.evaluate import dataset_root  # noqa: E402
from cr64.infer import PIXEL_CENTER_SHIFT  # noqa: E402

SETS = ("fa", "gplus_ho", "liu4k")
# GT quads and the decoder now differ by half a pixel: GT is recorded on the
# pre-E14 crop mapping, the decoder consumes pixel-center coordinates (the
# constant cr64.infer.map_quad applies). The oracle is a decoder diagnostic, so
# it uses the decoder's convention.


def rows(set_name, assets=ROOT / "assets", root=None, shift=PIXEL_CENTER_SHIFT):
    """``(rows, n_skipped)`` for one set; rows are ``(image, det_ms, corners)``.

    ``root`` is the local dataset root the image keys resolve under; it defaults
    to ``cr64.evaluate.dataset_root`` (``configs/datasets.yaml`` / env override).
    ``assets`` is injectable so the parser can be tested without the frozen data.
    ``shift`` is added to every corner coordinate (default the pixel-center
    ``-0.5`` px; ``0`` reproduces the pre-E14 TSV).
    """
    assets = Path(assets)
    root = Path(root) if root is not None else dataset_root(set_name)
    dets = json.loads((assets / "dets" / f"{set_name}.json")
                      .read_text(encoding="utf-8"))
    gt = json.loads((assets / "gt" / f"{set_name}.json")
                    .read_text(encoding="utf-8"))
    det_ms = {rec["image"]: rec["det_ms"] for rec in dets}
    out, skipped = [], 0
    for key, markers in gt.items():
        if key not in det_ms:
            skipped += 1
            continue
        path = str(root / key)
        for marker in markers:
            corners = marker["corners"]
            if len(corners) != 4:
                continue
            out.append((path, det_ms[key],
                        [[x + shift, y + shift] for x, y in corners]))
    return out, skipped


def write_tsv(rows_, out_path):
    """Rows -> TSV; returns the number of rows written."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for path, det_ms, corners in rows_:
            f.write(f"{path}\t{det_ms}\t0")
            for x, y in corners:
                f.write(f"\t{x} {y}")
            f.write("\n")
    return len(rows_)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--shift", type=float, default=PIXEL_CENTER_SHIFT,
                    help="corner shift in px (default -0.5, pixel centers; "
                         "0 reproduces the pre-E14 TSV)")
    args = ap.parse_args()
    rows_, skipped = rows(args.set, shift=args.shift)
    n = write_tsv(rows_, args.out)
    if skipped:
        print(f"{args.set}: skipped {skipped} GT images with no dets record",
              file=sys.stderr)
    print(f"{args.set}: {n} GT markers -> {args.out}")


if __name__ == "__main__":
    main()
