"""Per-size decoder routing: small quads sweep (or loosen), large stay single.

Why this exists: ``tools/diag_small_markers.py`` / ``docs/small_marker_diag.md``
showed that da_core's FA misses are decided by the shared md64 id decoder, not
by the corner stage. On 10-20 px markers a few tenths of a pixel of quad error
is a whole 6x6 code cell, so the single-scale ``logp`` 0.5 decode refuses quads
that the reference corner stage decodes. The global fix - sweeping the quad
scale on *every* marker - recovers the small ones but charges the large ones:
extras/image rise on all three sets and G+ loses a hit, because a 5-scale sweep
also multiplies the chances that a large, already-decodable quad picks up a
neighbouring code.

This tool measures the obvious alternative: route by physical quad size. Rows
whose mean side is below ``T`` are decoded with the small rule (a scale sweep,
or the same single scale at a lower ``logp`` threshold); rows at or above ``T``
are decoded single-scale at ``logp`` 0.5. The accepted rows are merged back into
the input corner order and scored with the ``cr64.evaluate.score`` rule, so the
numbers are directly comparable with the published single-scale and global
5-scale runs. Both arms (da_core and the reference corner stage) go through the
same rule, which is the only way to tell a routing gain from a decoder change
that simply lifts both arms.

Method:

1. Read a corner TSV (``image \\t det_ms \\t corner_ms \\t "x y" x4``) and
   keep the row order, so the merge below is reproducible and a split run is
   scored in the same pred order a global run would have produced.
2. Mean side = mean of the four edge lengths of the quad in image pixels.
   Rows with side < T are "small", the rest "large"; each half is written to its
   own TSV (same columns, so ``decode_bench`` reads it unchanged).
3. Decode the small half with ``--small-scales`` / ``--small-logp-thr`` and the
   large half at a single scale with ``--large-logp-thr``. ``--small-side 0``
   disables the split (every row takes the large rule, i.e. the single-scale
   control); ``--all-small`` sends every row to the small rule (the global
   sweep control). Both controls keep the identical scorer.
4. Merge the accepted pred rows back into input row order (the decoder echoes
   the input quad, so a row is mapped back by image + quad), then score with
   ``cr64.evaluate.score``: id + mean corner distance <= ``--tol``, greedy,
   extras per image that produced at least one decoded marker.
5. Also bucket the hits by GT side and the extras by pred side at ``T``, so a
   routing run shows whether the gain/loss sits where the rule applies. The
   bucketed loop is asserted against ``cr64.evaluate.score`` on every run, so
   the totals reported here are exactly that function's numbers.

Outputs: per run ``<out>/{small.tsv,large.tsv,pred_small.tsv,pred_large.tsv,
pred.tsv,result.json}``; aggregate ``runs/per_size/results.csv`` plus
``runs/per_size/report.md`` rewritten from it. ``runs/`` is gitignored, so no
corner TSV or preds are published. Usage::

    python tools/per_size_decode.py --set fa --arm da_s0 \\
        --corners runs/da_core_ref_eval/logp_fa.tsv --tag s0_T20_5s05 \\
        --small-side 20 --small-scales 0.9,0.95,1.0,1.05,1.1
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cr64.evaluate import (  # noqa: E402
    _cpp_env, dataset_root, quad_dist, score)

DECODER = ROOT / "cpp/build/Release/decode_bench.exe"
ONNX = ROOT / "assets/decoder/md64_dict.onnx"
SCALES_5 = "0.9,0.95,1.0,1.05,1.1"
REPORT_DIR = ROOT / "runs/per_size"
CSV_FIELDS = [
    "tag", "set", "arm", "small_side", "all_small", "small_scales",
    "small_logp_thr", "small_score_mode", "large_logp_thr", "topk",
    "consensus", "tol", "n_rows", "n_small", "n_large", "n_small_acc",
    "n_large_acc", "n_pred", "n_gt", "hit", "extra_per_img", "n_img",
    "n_gt_small", "hit_small", "n_gt_large", "hit_large", "extra_small",
    "extra_large", "unmapped_pred_rows",
]


# --------------------------------------------------------------------------
# corners


def mean_side(quad):
    """Mean of the four quad edge lengths, in the image pixel frame."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    return float(np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).mean())


def read_corners(path):
    """Corner TSV -> rows in file order with parsed quad and its mean side.

    ``det_ms``/``corner_ms`` stay strings: they are forwarded verbatim to the
    split TSVs and no timing is reported here, so re-formatting them would only
    risk drift. Short rows are skipped, matching ``decode_bench``.
    """
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) < 7:
            continue
        quad = np.array([[float(v) for v in pt.split()] for pt in p[3:7]],
                        np.float64)
        rows.append({"image": p[0], "det_ms": p[1], "corner_ms": p[2],
                     "quad": quad, "side": mean_side(quad)})
    return rows


def write_corners(path, rows):
    """``[(image, det_ms, corner_ms, quad)]`` -> a ``decode_bench`` corner TSV.

    ``repr`` round-trips the parsed corner floats exactly, so the split TSVs
    carry the same geometry as the input file.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            pts = "".join(f"\t{float(x)!r} {float(y)!r}" for x, y in r["quad"])
            f.write(f"{r['image']}\t{r['det_ms']}\t{r['corner_ms']}{pts}\n")


def norm_path(p):
    """Separator/case-insensitive path key, so a TSV path meets a GT key."""
    return os.path.normcase(os.path.normpath(str(p)))


# The decoder echoes the input quad at 6 significant digits, i.e. within 0.005 px
# on a 4-digit image coordinate; 0.02 px is therefore a lossless match radius
# and far below the distance between two genuinely distinct quads of one image.
ECHO_TOL = 0.02


# --------------------------------------------------------------------------
# decode


def run_decoder(corners, pred, time_tsv, scales, score_mode, logp_thr, topk,
                consensus, cache_dir=None):
    """One ``decode_bench`` pass at the given rule; output is a pred TSV.

    ``cache_dir`` memoises the pred TSV on a hash of (corner file contents,
    decoder rule): the grid decodes the same T=20 large half six times with
    different small rules, and the decoder is deterministic, so re-running it
    would only cost minutes. The corner file is hashed by content, so an
    edited TSV can never hit a stale entry.
    """
    key = None
    if cache_dir is not None:
        h = hashlib.sha1(Path(corners).read_bytes())
        h.update(repr((str(ONNX), str(scales), str(score_mode),
                       float(logp_thr), int(topk), str(consensus)))
                 .encode("utf-8"))
        key = h.hexdigest()[:16]
        hit = Path(cache_dir) / f"{key}.tsv"
        if hit.exists():
            pred.write_text(hit.read_text(encoding="utf-8"), encoding="utf-8")
            return
    subprocess.run([str(DECODER), "--in", str(corners), "--pred", str(pred),
                    "--time", str(time_tsv), "--onnx", str(ONNX),
                    "--hthr", "0.15", "--topk", str(int(topk)),
                    "--quad-scales", str(scales),
                    "--consensus", str(consensus),
                    "--score-mode", str(score_mode),
                    "--logp-thr", str(float(logp_thr)),
                    "--size-prior", "0"],
                   check=True, env=_cpp_env(), capture_output=True)
    if key is not None:
        Path(cache_dir, f"{key}.tsv").parent.mkdir(parents=True, exist_ok=True)
        Path(cache_dir, f"{key}.tsv").write_text(
            Path(pred).read_text(encoding="utf-8"), encoding="utf-8")


def read_preds(pred_path, index, rows, order_base):
    """Pred TSV -> ``[(input row index, image, marker id, quad)]``.

    ``index`` maps an image to the input row indices of that half that are still
    unclaimed, so an accepted row is put back into the order the corner stage
    produced regardless of the split. A pred row is matched to its input row by
    quad within ``ECHO_TOL`` (the decoder echoes the quad at 6 sig figs). A row
    that cannot be matched - a decoder that rewrote the quad - is kept at
    ``order_base`` and counted, so a merge that was not exact is visible in the
    result instead of silently reordering the greedy scoring.
    """
    out, unmapped = [], 0
    for line in Path(pred_path).read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) < 8:
            continue
        quad = np.array([[float(v) for v in pt.split()] for pt in p[4:8]],
                        np.float64)
        idx, at, best = None, -1, ECHO_TOL
        cand = index.get(p[0], [])
        for pos, j in enumerate(cand):
            d = float(np.abs(rows[j]["quad"] - quad).max())
            if d < best:
                idx, best, at = j, d, pos
        if idx is not None:
            cand.pop(at)
        else:
            unmapped += 1
            idx = order_base + unmapped
        out.append((idx, p[0], int(p[1]), quad))
    return out, unmapped


# --------------------------------------------------------------------------
# scoring


def score_buckets(preds, gt, tol, thr):
    """``cr64.evaluate.score`` matching, plus hits/extras split at side ``thr``.

    The greedy same-id / within-``tol`` / claim-once loop is the one in
    ``cr64.evaluate.score``; hits are bucketed by the *GT* side and extras by
    the *pred* side, because that is what a routing rule acts on. ``main``
    asserts the totals against ``score`` so this never drifts from the published
    protocol.
    """
    n_gt = hit = extra = 0
    n_gt_s = hit_s = extra_s = n_gt_l = hit_l = extra_l = 0
    for key, items in preds.items():
        gb = gt.get(key, [])
        n_gt += len(gb)
        matched = set()
        for mid, quad in items:
            near = [(i, quad_dist(quad, g["corners"])) for i, g in enumerate(gb)
                    if g["marker_id"] == mid]
            free = [(i, d) for i, d in near if d <= tol and i not in matched]
            if free:
                i = min(free, key=lambda t: t[1])[0]
                matched.add(i)
                if mean_side(gb[i]["corners"]) < thr:
                    n_gt_s += 1
                    hit_s += 1
                else:
                    n_gt_l += 1
                    hit_l += 1
            else:
                extra += 1
                if mean_side(quad) < thr:
                    extra_s += 1
                else:
                    extra_l += 1
        hit += len(matched)
        for i, g in enumerate(gb):
            if i in matched:
                continue
            if mean_side(g["corners"]) < thr:
                n_gt_s += 1
            else:
                n_gt_l += 1
    return {"n_gt": n_gt, "hit": hit, "extra": extra,
            "n_gt_small": n_gt_s, "hit_small": hit_s,
            "n_gt_large": n_gt_l, "hit_large": hit_l,
            "extra_small": extra_s, "extra_large": extra_l}


# --------------------------------------------------------------------------
# driver


def split_ids(rows, thr, all_small):
    """``(small, large)`` input row indices for the routing rule.

    ``thr <= 0`` means no split (all large, the single-scale control) and
    ``all_small`` means no split the other way (all small, the global control).
    """
    if all_small:
        return list(range(len(rows))), []
    if thr <= 0:
        return [], list(range(len(rows)))
    small = [j for j, r in enumerate(rows) if r["side"] < thr]
    large = [j for j, r in enumerate(rows) if r["side"] >= thr]
    return small, large


def index_rows(rows, ids):
    """``{image: [row index, ...]}`` for the rows of one half, in file order."""
    idx = {}
    for j in ids:
        idx.setdefault(rows[j]["image"], []).append(j)
    return idx


def run(args):
    root = dataset_root(args.set)
    gt = json.loads((ROOT / "assets/gt" / f"{args.set}.json")
                    .read_text(encoding="utf-8"))
    key_of = {norm_path(root / k): k for k in gt}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = read_corners(args.corners)
    if not rows:
        raise SystemExit(f"no corner rows in {args.corners}; is it a corner TSV?")
    thr = float(args.small_side)
    small_ids, large_ids = split_ids(rows, thr, args.all_small)
    bucket_thr = thr if thr > 0 else 20.0

    ent = []
    n_small_acc = n_large_acc = 0
    unmapped = 0
    if small_ids:
        write_corners(out / "small.tsv", [rows[j] for j in small_ids])
        run_decoder(out / "small.tsv", out / "pred_small.tsv",
                    out / "time_small.tsv", args.small_scales,
                    args.small_score_mode, args.small_logp_thr, args.topk,
                    args.consensus, REPORT_DIR / "cache")
        got, unm = read_preds(out / "pred_small.tsv",
                              index_rows(rows, small_ids), rows, len(rows))
        ent += got
        n_small_acc = len(got)
        unmapped += unm
    if large_ids:
        write_corners(out / "large.tsv", [rows[j] for j in large_ids])
        run_decoder(out / "large.tsv", out / "pred_large.tsv",
                    out / "time_large.tsv", "1.0", "logp",
                    args.large_logp_thr, args.topk, args.consensus,
                    REPORT_DIR / "cache")
        got, unm = read_preds(out / "pred_large.tsv",
                              index_rows(rows, large_ids), rows, len(rows))
        ent += got
        n_large_acc = len(got)
        unmapped += unm

    ent.sort(key=lambda t: t[0])
    if unmapped:
        print(f"warning: {unmapped} pred row(s) could not be mapped back to a "
              f"corner row; they are scored last in their image", file=sys.stderr)
    with open(out / "pred.tsv", "w", encoding="utf-8") as f:
        for _, image, mid, quad in ent:
            f.write(f"{image}\t{mid}\t0\t0")
            for x, y in quad:
                f.write(f"\t{float(x)!r} {float(y)!r}")
            f.write("\n")

    preds, unmatched_imgs = {}, []
    for _, image, mid, quad in ent:
        key = key_of.get(norm_path(image))
        if key is None:
            if image not in unmatched_imgs:
                unmatched_imgs.append(image)
            continue
        preds.setdefault(key, []).append((mid, quad.astype(np.float32)))
    if not set(preds).intersection(gt):
        raise SystemExit(
            f"no decoded row resolves into the {args.set} GT; was the corner "
            f"TSV built under the configured dataset root?")

    m = score(preds, gt, args.tol)
    b = score_buckets(preds, gt, args.tol, bucket_thr)
    n_img = max(len(preds), 1)
    # The buckets are a re-statement of score()'s greedy loop; if they ever
    # disagree the per-size detail below is meaningless, so fail loudly instead
    # of printing two different totals for one run.
    if (b["n_gt"] != m["n_gt"]
            or abs(b["hit"] / max(b["n_gt"], 1) - m["hit"]) > 1e-12
            or abs(b["extra"] / n_img - m["extra_per_img"]) > 1e-12):
        raise SystemExit("bucketed scoring diverged from cr64.evaluate.score")

    res = {
        "tag": args.tag, "set": args.set, "arm": args.arm,
        "corners": args.corners,
        "small_side": thr, "all_small": bool(args.all_small),
        "bucket_side": bucket_thr,
        "small_scales": str(args.small_scales),
        "small_logp_thr": float(args.small_logp_thr),
        "small_score_mode": str(args.small_score_mode),
        "large_logp_thr": float(args.large_logp_thr),
        "topk": int(args.topk), "consensus": str(args.consensus),
        "tol": float(args.tol),
        "n_rows": len(rows), "n_small": len(small_ids),
        "n_large": len(large_ids),
        "n_small_acc": n_small_acc, "n_large_acc": n_large_acc,
        "n_pred": len(ent), "unmapped_pred_rows": unmapped,
        "n_gt": m["n_gt"], "hit": m["hit"],
        "extra_per_img": m["extra_per_img"], "n_img": n_img,
        "n_gt_small": b["n_gt_small"], "hit_small": b["hit_small"],
        "n_gt_large": b["n_gt_large"], "hit_large": b["hit_large"],
        "extra_small": b["extra_small"], "extra_large": b["extra_large"],
    }
    (out / "result.json").write_text(json.dumps(res, indent=2),
                                    encoding="utf-8")
    if len(unmatched_imgs):
        print(f"warning: {len(unmatched_imgs)} pred image path(s) not in the GT",
              file=sys.stderr)
    return res


def collect(res):
    """Append/update ``runs/per_size/results.csv`` and rewrite its report."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "results.csv"
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("tag") != res["tag"]]
    rows.append({k: ("" if res.get(k) is None else str(res.get(k)))
                 for k in CSV_FIELDS})
    rows.sort(key=lambda r: (r["set"], r["arm"], r["tag"]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (REPORT_DIR / "report.md").write_text(render_md(rows), encoding="utf-8")


def fnum(text, digits=4):
    try:
        return f"{float(text):.{digits}f}"
    except (TypeError, ValueError):
        return str(text)


def render_md(rows):
    """Aggregate table of every collected run, one block per set."""
    L = []
    add = L.append
    add("# Per-size decoder routing: collected runs")
    add("")
    add("Generated by `tools/per_size_decode.py` from the local corner TSVs; "
        "`corners` paths are omitted here and kept in `results.csv`. `hit` and "
        "`extra/img` are `cr64.evaluate.score` (id + mean corner distance <= "
        "tol, greedy); `hit small/large` bucket the GT by mean side and "
        "`extra small/large` bucket the extras by pred side at the split "
        "threshold (20 px for the no-split controls).")
    add("")
    for set_name in sorted({r["set"] for r in rows}):
        add(f"## {set_name}")
        add("")
        add("| tag | arm | T | small rule | large logp | rows s/l | acc s/l | "
            "hit | extra/img | hit small | hit large | extra s/l |")
        add("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            if r["set"] != set_name:
                continue
            route = ("all-small" if r["all_small"] == "True" else
                     ("single" if float(r["small_side"] or 0) <= 0 else
                      r["small_side"]))
            rule = f"{r['small_scales']} @ {fnum(r['small_logp_thr'], 2)}"
            add(f"| {r['tag']} | {r['arm']} | {route} | {rule} | "
                f"{fnum(r['large_logp_thr'], 2)} | "
                f"{r['n_small']}/{r['n_large']} | "
                f"{r['n_small_acc']}/{r['n_large_acc']} | {fnum(r['hit'])} | "
                f"{fnum(r['extra_per_img'], 3)} | "
                f"{r['hit_small']}/{r['n_gt_small']} | "
                f"{r['hit_large']}/{r['n_gt_large']} | "
                f"{r['extra_small']}/{r['extra_large']} |")
        add("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["fa", "gplus_ho", "liu4k"])
    ap.add_argument("--corners", required=True,
                    help="corner TSV to route and decode")
    ap.add_argument("--out", default=None,
                    help="run directory (default runs/per_size/runs/<tag>)")
    ap.add_argument("--tag", required=True, help="label for this run")
    ap.add_argument("--arm", default="", help="arm label, e.g. da_s0 / ref")
    ap.add_argument("--small-side", type=float, default=20.0,
                    help="mean quad side split in px; <=0 disables the split")
    ap.add_argument("--small-scales", default=SCALES_5,
                    help="scale sweep for the small half (default "
                         "0.9,0.95,1.0,1.05,1.1)")
    ap.add_argument("--small-logp-thr", type=float, default=0.5,
                    help="logp acceptance threshold for the small half "
                         "(default 0.5)")
    ap.add_argument("--small-score-mode", default="logp",
                    choices=["logp", "hamming"],
                    help="candidate ranking for the small half (default logp)")
    ap.add_argument("--large-logp-thr", type=float, default=0.5,
                    help="logp acceptance threshold for the large half at a "
                         "single scale (default 0.5)")
    ap.add_argument("--all-small", action="store_true",
                    help="send every row to the small rule (global control)")
    ap.add_argument("--topk", type=int, default=3, choices=[1, 2, 3, 4])
    ap.add_argument("--consensus", default="best", choices=["best", "vote"])
    ap.add_argument("--tol", type=float, default=10.0)
    ap.add_argument("--no-collect", action="store_true",
                    help="do not touch runs/per_size/results.csv")
    args = ap.parse_args()
    if args.out is None:
        args.out = str(REPORT_DIR / "runs" / args.tag)
    res = run(args)
    if not args.no_collect:
        collect(res)
    print(json.dumps({k: res[k] for k in
                      ("tag", "set", "n_small", "n_large", "n_small_acc",
                       "n_large_acc", "n_gt", "hit", "extra_per_img",
                       "hit_small", "n_gt_small", "hit_large", "n_gt_large")},
                     indent=None))


if __name__ == "__main__":
    main()
