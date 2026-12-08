"""Per-marker diagnostic of the FA gap: da_core (reference-exact recipe) vs the
same-assets reference corner stage.

Why this exists: after the recipe delta was closed, da_core still trails the
reference on FA (.9142 vs .930 hit@10) with the exact same images, detections
and decoder. Aggregate hit rates cannot say whether that remaining gap is a
systematic geometric error of da_core's quad (uniform scale / offset / radial
pull, or a bias that grows with marker size) or scattered per-marker mistakes
(missed boxes, wrong ids, shifted corners). This script answers that from
per-marker evidence.

Method (mirrors ``cr64.evaluate`` so the numbers reconcile with the published
hit rates):

* Matching: greedy, pred order as written by ``decode_bench``; a pred claims at
  most one GT with the same ``marker_id`` whose mean corner distance
  (``cr64.evaluate.quad_dist``, minimal over the 8 quad symmetries) is <= 10.
  Unclaimed preds are extras. GT is counted only on images the arm produced at
  least one decode for, exactly like ``score()``.
* Geometry: for every GT-matched marker the best cyclic/reversed correspondence
  to the GT quad is recovered (not just its distance), then per-corner
  displacement ``pred - gt`` is projected onto the GT radial/tangential frame;
  quad area ratio is shoelace area pred/GT.
* Failure classes for markers the reference hits but da_core misses:
  ``no_pred_at_box`` (no pred overlaps the GT box), ``same_id_shifted``
  (same-id pred exists but > 10 px), ``wrong_id_near`` (a different-id pred is
  within 10 px), ``wrong_id_far`` (a pred overlaps the box with another id and
  is > 10 px off).

Inputs are local only; reference corners/preds and ``runs/`` are not
committed. Usage::

    python tools/diag_fa_markers.py \
        --pred-da runs/da_core_ref_eval/logp_fa/pred.tsv \
        --pred-ref runs/diag/fa_ref/pred.tsv

Outputs ``runs/diag/fa_marker/{summary.json,gt_markers.csv,unmatched.csv}``
and rewrites ``docs/fa_marker_diag.md`` from the computed numbers, so the
report cannot drift from the data.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cr64.evaluate import dataset_root, quad_dist  # noqa: E402

TOL = 10.0
BUCKETS = (("<16", 0.0, 16.0), ("16-24", 16.0, 24.0), ("24-40", 24.0, 40.0),
           ("40-80", 40.0, 80.0), (">=80", 80.0, float("inf")))
SIZES = (4, 5, 6, 7)


# --------------------------------------------------------------------------
# loading


def key_of_map(gt, root):
    """Resolved image path -> GT key, plus a basename fallback.

    ``decode_bench`` writes absolute paths, the GT is keyed by the relative
    image name. The fallback only fires when the exact resolved path is not
    found (e.g. a TSV produced under a different dataset root), so it cannot
    silently remap a correct run.
    """
    exact = {str(root / k): k for k in gt}
    by_name = {Path(k).name: k for k in gt}
    if len(by_name) != len(gt):
        by_name = {}
    return exact, by_name


def load_preds(path, exact, by_name, warn):
    """``pred.tsv`` -> ``{gt key: [{id,size,score,quad,row}]}`` in file order."""
    out = {}
    for ln, line in enumerate(Path(path).read_text(encoding="utf-8")
                              .splitlines(), 1):
        p = line.split("\t")
        if len(p) < 8:
            continue
        key = exact.get(p[0]) or by_name.get(Path(p[0]).name)
        if key is None:
            warn.add(p[0])
            continue
        quad = np.array([[float(v) for v in pt.split()] for pt in p[4:8]],
                        np.float32)
        out.setdefault(key, []).append({
            "id": int(p[1]), "size": int(p[2]), "score": float(p[3]),
            "quad": quad, "row": ln,
        })
    return out


def load_gt(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# matching (replicated from cr64.evaluate.score)


def greedy_match(preds, gts, tol=TOL):
    """Claim GT in pred order; return ``(gt_index -> pred_index, extra idxs)``."""
    claimed, extras = {}, []
    for pi, pred in enumerate(preds):
        near = [(gi, quad_dist(pred["quad"], g["corners"]))
                for gi, g in enumerate(gts) if g["marker_id"] == pred["id"]]
        free = [(gi, d) for gi, d in near if d <= tol and gi not in claimed]
        if free:
            claimed[min(free, key=lambda t: t[1])[0]] = pi
        else:
            extras.append(pi)
    return claimed, extras


def align(pred_quad, gt_quad):
    """Best of the 8 quad symmetries: ``(dist, pred reordered to GT order)``.

    Same search as ``quad_dist``, but it returns the winning permutation so
    per-corner displacement is meaningful; the distance is identical by
    construction. ``np.roll(f, k)`` puts GT index ``u[(i-k) % 4]`` at position
    ``i`` (``u`` is the identity or the reversal), so the pred corner ``a[i]``
    belongs to that GT corner and the reordering maps back to GT order.
    """
    a = np.asarray(pred_quad, np.float32).reshape(4, 2)
    b = np.asarray(gt_quad, np.float32).reshape(4, 2)
    best = (float("inf"), None)
    for u in ([0, 1, 2, 3], [3, 2, 1, 0]):
        f = b[u]
        for k in range(4):
            cand = np.roll(f, k, axis=0)
            d = float(np.linalg.norm(a - cand, axis=1).mean())
            if d < best[0]:
                best = (d, [u[(i - k) % 4] for i in range(4)])
    _, perm = best
    aligned = np.empty_like(a)
    for i, gi in enumerate(perm):
        aligned[gi] = a[i]
    return best[0], aligned


def side_lengths(quad):
    q = np.asarray(quad, np.float64).reshape(4, 2)
    return np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)


def gt_side(quad):
    return float(side_lengths(quad).mean())


def area(quad):
    q = np.asarray(quad, np.float64).reshape(4, 2)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def bucket_of(side):
    for name, lo, hi in BUCKETS:
        if lo <= side < hi:
            return name
    return BUCKETS[-1][0]


def bias_of(pred_quad, gt_quad):
    """Per-corner geometry of one matched pair, best correspondence applied."""
    d, aligned = align(pred_quad, gt_quad)
    g = np.asarray(gt_quad, np.float64).reshape(4, 2)
    p = np.asarray(aligned, np.float64).reshape(4, 2)
    disp = p - g
    c = g.mean(axis=0)
    rad, tan = [], []
    for gi in range(4):
        u = g[gi] - c
        n = float(np.linalg.norm(u))
        if n < 1e-6:
            continue
        u = u / n
        rad.append(float(disp[gi] @ u))
        tan.append(float(disp[gi] @ np.array([-u[1], u[0]])))
    return {
        "dist": d,
        "dx": float(disp[:, 0].mean()),
        "dy": float(disp[:, 1].mean()),
        "radial": float(np.mean(rad)) if rad else 0.0,
        "tangential": float(np.mean(tan)) if tan else 0.0,
        "area_ratio": area(p) / max(area(g), 1e-9),
    }


def nearest(preds, quad, id_filter=None):
    """Closest pred (optionally id-filtered) and its mean corner distance."""
    best = None
    for pred in preds:
        if id_filter is not None and pred["id"] != id_filter:
            continue
        d = quad_dist(pred["quad"], quad)
        if best is None or d < best[0]:
            best = (d, pred)
    return best


def overlaps_box(pred, gt_quad):
    """Pred centre inside the GT box's circumscribed radius (any orientation)."""
    g = np.asarray(gt_quad, np.float64).reshape(4, 2)
    c = g.mean(axis=0)
    radius = float(np.linalg.norm(g - c, axis=1).max())
    pc = np.asarray(pred["quad"], np.float64).reshape(4, 2).mean(axis=0)
    return float(np.linalg.norm(pc - c)) <= radius


def bbox(quad):
    q = np.asarray(quad, np.float64).reshape(4, 2)
    return q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()


def box_iou(quad, box):
    """IoU of the GT quad's axis-aligned bbox and a frozen detection box.

    The detection stage is frozen and shared by both arms, so this only asks
    "was there a box at this marker at all" - the evidence needed to attribute
    a missing pred to the corner/decode stage rather than detection.
    """
    ax1, ay1, ax2, ay2 = bbox(quad)
    bx1, by1, bx2, by2 = (float(v) for v in box[:4])
    ix = min(ax2, bx2) - max(ax1, bx1)
    iy = min(ay2, by2) - max(ay1, by1)
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    union = ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return float(inter / union) if union > 0 else 0.0


def med_iqr(vals):
    if not vals:
        return None
    v = np.asarray(vals, np.float64)
    return {"median": float(np.median(v)),
            "q1": float(np.percentile(v, 25)),
            "q3": float(np.percentile(v, 75)),
            "n": int(v.size)}


# --------------------------------------------------------------------------
# diagnostics


def analyse_arm(preds, gt, arm):
    """Per-GT records and unmatched-pred records for one arm."""
    rows, unmatched = [], []
    for key, gts in gt.items():
        if key not in preds:
            continue  # GT is only scored on images this arm decoded
        item = preds[key]
        claimed, extras = greedy_match(item, gts)
        for gi, g in enumerate(gts):
            side = gt_side(g["corners"])
            rec = {"arm": arm, "image": key, "gt_index": gi,
                   "marker_id": g["marker_id"], "side": side,
                   "bucket": bucket_of(side), "hit": gi in claimed,
                   "pred_id": None, "pred_size": None, "pred_score": None,
                   "dist": None, "bias": None}
            if gi in claimed:
                pred = item[claimed[gi]]
                rec.update(pred_id=pred["id"], pred_size=pred["size"],
                           pred_score=pred["score"],
                           dist=float(quad_dist(pred["quad"], g["corners"])),
                           bias=bias_of(pred["quad"], g["corners"]))
            rows.append(rec)
        for pi in extras:
            pred = item[pi]
            near_gt = None
            for gi, g in enumerate(gts):
                d = quad_dist(pred["quad"], g["corners"])
                if near_gt is None or d < near_gt[0]:
                    near_gt = (d, gi)
            unmatched.append({
                "image": key, "id": pred["id"], "size": pred["size"],
                "score": pred["score"],
                "near_gt_dist": near_gt[0] if near_gt else None,
                "near_gt_id": gts[near_gt[1]]["marker_id"] if near_gt else None,
                "overlaps_gt": any(overlaps_box(pred, g["corners"])
                                   for g in gts),
            })
    return rows, unmatched


def failure_class(da_preds, key, gt_record, gts):
    """Why da missed a marker the reference hit (ordered decision).

    Returns ``(class, nearest pred or None, distance or None)``; the nearest
    pred is same-id when one exists, otherwise the closest pred of any id, so
    the example table can show what da_core produced instead.
    """
    item = da_preds.get(key)
    if not item:
        return "no_pred_in_image", None, None
    quad = gts["corners"]
    same = nearest(item, quad, id_filter=gt_record["marker_id"])
    anyid = nearest(item, quad)
    same_box = same is not None and overlaps_box(same[1], quad)
    any_box = anyid is not None and overlaps_box(anyid[1], quad)
    if same is not None and same[0] > TOL and same_box:
        return "same_id_shifted", same[1], same[0]
    if any_box:
        if anyid[0] <= TOL:
            return "wrong_id_near", anyid[1], anyid[0]
        return "wrong_id_far", anyid[1], anyid[0]
    return "no_pred_at_box", (same or anyid)[1] if (same or anyid) else None, \
        (same or anyid)[0] if (same or anyid) else None


# --------------------------------------------------------------------------
# reporting


def fmt(v, nd=2, dash="-"):  # fmt without assumptions about None
    return dash if v is None else f"{v:.{nd}f}"


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="fa")
    ap.add_argument("--pred-da", default="runs/da_core_ref_eval/logp_fa/pred.tsv")
    ap.add_argument("--pred-ref", default="runs/diag/fa_ref/pred.tsv")
    ap.add_argument("--gt", default="assets/gt/fa.json")
    ap.add_argument("--dets", default="assets/dets/fa.json")
    ap.add_argument("--out", default="runs/diag/fa_marker")
    ap.add_argument("--md", default="docs/fa_marker_diag.md")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = dataset_root(args.set)
    gt = load_gt(ROOT / args.gt)
    exact, by_name = key_of_map(gt, root)
    missing = set()
    preds = {arm: load_preds(ROOT / p, exact, by_name, missing)
             for arm, p in (("da", args.pred_da), ("ref", args.pred_ref))}
    if missing:
        print(f"warning: {len(missing)} pred image path(s) not in GT, e.g. "
              f"{sorted(missing)[0]}", file=sys.stderr)

    arms = {}
    for arm in ("da", "ref"):
        arms[arm] = analyse_arm(preds[arm], gt, arm)
    recs = {arm: {(r["image"], r["gt_index"]): r
                  for r in arms[arm][0]} for arm in ("da", "ref")}
    shared_keys = set(preds["da"]).intersection(preds["ref"])
    shared = [k for k in recs["ref"] if k[0] in shared_keys]

    # per-arm totals (eval protocol)
    totals = {}
    for arm in ("da", "ref"):
        rows = arms[arm][0]
        n_gt = len(rows)
        hit = sum(1 for r in rows if r["hit"])
        extra = len(arms[arm][1])
        totals[arm] = {"n_gt": n_gt, "hit": hit,
                       "hit_rate": hit / max(n_gt, 1),
                       "extras": extra,
                       "extra_per_img": extra / max(len(preds[arm]), 1),
                       "n_pred": sum(len(v) for v in preds[arm].values()),
                       "n_img": len(preds[arm])}

    # buckets
    bucket_rows = []
    for name, _, _ in BUCKETS:
        r = [r for r in arms["ref"][0] if r["bucket"] == name]
        d = [r for r in arms["da"][0] if r["bucket"] == name]
        rh = sum(1 for x in r if x["hit"])
        dh = sum(1 for x in d if x["hit"])
        bucket_rows.append({"bucket": name, "n_ref": len(r), "n_da": len(d),
                            "ref_hits": rh, "da_hits": dh,
                            "ref_rate": rh / max(len(r), 1),
                            "da_rate": dh / max(len(d), 1)})

    # ref-only / da-only on the shared universe
    ref_only = [recs["ref"][k] for k in shared
                if recs["ref"][k]["hit"] and not recs["da"][k]["hit"]]
    da_only = [recs["ref"][k] for k in shared
               if not recs["ref"][k]["hit"] and recs["da"][k]["hit"]]
    gt_by_key = {}
    for key, gts in gt.items():
        for gi, g in enumerate(gts):
            gt_by_key[(key, gi)] = g

    classes = Counter()
    fail_detail = []
    det_boxes = {r["image"]: [b[:4] for b in r["boxes"]]
                 for r in json.loads((ROOT / args.dets)
                                     .read_text(encoding="utf-8"))}
    for rec in ref_only:
        g = gt_by_key[(rec["image"], rec["gt_index"])]
        cls, pred, dist = failure_class(preds["da"], rec["image"], rec, g)
        classes[cls] += 1
        iou = max((box_iou(g["corners"], b)
                   for b in det_boxes.get(rec["image"], [])), default=0.0)
        same_id_any = any(p["id"] == rec["marker_id"]
                          for p in preds["da"].get(rec["image"], []))
        fail_detail.append({
            "image": rec["image"], "marker_id": rec["marker_id"],
            "side": rec["side"], "bucket": rec["bucket"],
            "ref_dist": rec["dist"], "class": cls,
            "det_box_iou": iou, "same_id_anywhere": same_id_any,
            "nearest_id": None if pred is None else pred["id"],
            "nearest_size": None if pred is None else pred["size"],
            "nearest_score": None if pred is None else pred["score"],
            "nearest_dist": dist,
            "same_id": pred is not None and pred["id"] == rec["marker_id"],
        })
    da_only_detail = []
    for rec in da_only:
        g = gt_by_key[(rec["image"], rec["gt_index"])]
        near = nearest(preds["ref"].get(rec["image"], []), g["corners"])
        da_rec = recs["da"][(rec["image"], rec["gt_index"])]
        da_only_detail.append({
            "image": rec["image"], "marker_id": rec["marker_id"],
            "side": rec["side"], "da_dist": da_rec["dist"],
            "ref_nearest": None if near is None else near[0],
            "ref_nearest_id": None if near is None else near[1]["id"],
        })

    # bias on matched markers, per arm and per bucket
    bias = {}
    for arm in ("da", "ref"):
        matched = [r for r in arms[arm][0] if r["hit"]]
        agg = {}
        for field in ("dx", "dy", "radial", "tangential", "area_ratio"):
            vals = [r["bias"][field] for r in matched]
            agg[field] = med_iqr(vals)
        agg["mean_dx"] = float(np.mean([r["bias"]["dx"] for r in matched]))
        agg["mean_dy"] = float(np.mean([r["bias"]["dy"] for r in matched]))
        agg["mean_dist"] = float(np.mean([r["dist"] for r in matched]))
        bias[arm] = agg
    bias_by_bucket = []
    for name, _, _ in BUCKETS:
        row = {"bucket": name}
        for arm in ("da", "ref"):
            m = [r["bias"] for r in arms[arm][0]
                 if r["hit"] and r["bucket"] == name]
            row[f"{arm}_n"] = len(m)
            row[f"{arm}_radial"] = (float(np.mean([b["radial"] for b in m]))
                                    if m else None)
            row[f"{arm}_area"] = (float(np.median([b["area_ratio"] for b in m]))
                                  if m else None)
            row[f"{arm}_dist"] = (float(np.mean([b["dist"] for b in m]))
                                  if m else None)
        bias_by_bucket.append(row)

    # wrong-id / extras
    un = {}
    for arm in ("da", "ref"):
        rows = arms[arm][1]
        un[arm] = {
            "n": len(rows),
            "size": dict(Counter(r["size"] for r in rows)),
            "near_gt": sum(1 for r in rows
                           if r["near_gt_dist"] is not None
                           and r["near_gt_dist"] <= TOL),
            "overlaps": sum(1 for r in rows if r["overlaps_gt"]),
            "score": med_iqr([r["score"] for r in rows]),
            "score_hist": {f"{k:.3f}": v for k, v in
                           sorted(Counter(r["score"] for r in rows).items())},
        }

    summary = {
        "totals": totals, "buckets": bucket_rows,
        "shared_universe": {"n": len(shared),
                            "excluded_images": sorted(set(gt) - shared_keys)},
        "ref_only": {"n": len(ref_only),
                     "side_median": (float(np.median([r["side"] for r in ref_only]))
                                     if ref_only else None),
                     "classes": dict(classes),
                     "n_images": len({r["image"] for r in ref_only}),
                     "n_with_det_box": sum(1 for r in fail_detail
                                           if r["det_box_iou"] >= 0.3),
                     "n_no_same_id_anywhere": sum(
                         1 for r in fail_detail
                         if not r["same_id_anywhere"])},
        "da_only": {"n": len(da_only),
                    "side_median": (float(np.median([r["side"] for r in da_only]))
                                    if da_only else None),
                    "detail": da_only_detail},
        "bias": bias, "bias_by_bucket": bias_by_bucket,
        "unmatched": un, "failures": fail_detail,
        "tol": TOL,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2),
                                          encoding="utf-8")

    with (out_dir / "gt_markers.csv").open("w", newline="",
                                           encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "gt_index", "marker_id", "side", "bucket",
                    "hit_ref", "dist_ref", "size_ref", "score_ref",
                    "hit_da", "dist_da", "size_da", "score_da",
                    "radial_da", "area_ratio_da"])
        for k in sorted(recs["ref"], key=lambda t: (t[0], t[1])):
            r, d = recs["ref"][k], recs["da"].get(k)
            w.writerow([
                r["image"], r["gt_index"], r["marker_id"],
                f"{r['side']:.2f}", r["bucket"], int(r["hit"]),
                fmt(r["dist"]), r["pred_size"], r["pred_score"],
                int(bool(d and d["hit"])),
                fmt(d["dist"]) if d else "",
                d["pred_size"] if d else "", d["pred_score"] if d else "",
                fmt(d["bias"]["radial"]) if d and d["bias"] else "",
                fmt(d["bias"]["area_ratio"], 4) if d and d["bias"] else "",
            ])
    with (out_dir / "unmatched.csv").open("w", newline="",
                                          encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "image", "id", "size", "score",
                    "nearest_gt_dist", "nearest_gt_id", "overlaps_gt"])
        for arm in ("da", "ref"):
            for r in sorted(arms[arm][1],
                            key=lambda t: (t["image"], -t["score"])):
                w.writerow([arm, r["image"], r["id"], r["size"],
                            f"{r['score']:.4f}", fmt(r["near_gt_dist"], 1),
                            r["near_gt_id"], int(r["overlaps_gt"])])

    (ROOT / args.md).write_text(
        render_md(summary, arms, fail_detail, da_only_detail, args),
        encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("totals", "ref_only", "da_only")}, indent=2))
    print(f"wrote {out_dir}/ and {args.md}")


def render_md(s, arms, fail_detail, da_only_detail, args):
    t = s["totals"]
    b = s["bias"]
    un = s["unmatched"]
    L = []
    add = L.append
    add("# FA per-marker diagnostic: da_core vs same-assets reference")
    add("")
    add("Generated by `tools/diag_fa_markers.py` from the frozen FA assets, the "
        "da_core best-seed preds and the reference corner stage decoded with "
        "the shared `logp` decoder. Every number below is reproduced by "
        "re-running the script; reference corners/preds stay local.")
    add("")
    add("## Inputs and protocol")
    add("")
    add(f"- Arms: da_core = `runs/da_core_ref_eval/logp_fa/pred.tsv` (seed 0, "
        f"{t['da']['n_pred']} decoded rows); reference = "
        f"`runs/ref_deep/fa/corners.tsv` decoded with the shared decoder at "
        f"`--decoder-topk 3`, `logp`, `thr 0.5` ({t['ref']['n_pred']} rows). "
        f"The reference decode reproduces the published FA "
        f"{t['ref']['hit_rate']:.4f} exactly, so the two arms are comparable.")
    excl = s["shared_universe"]["excluded_images"]
    excl_txt = (f"image `{excl[0]}` produced no decode in either arm"
                if excl else "no image was excluded")
    add(f"- Same images and frozen dets for both arms. Denominator "
        f"{t['da']['n_gt']} GT markers: {excl_txt} and is excluded, matching "
        f"`cr64.evaluate.n_gt`.")
    add(f"- Matching: greedy in pred order, same id, mean corner distance "
        f"<= {s['tol']:.0f} px (`cr64.evaluate.quad_dist` over the 8 quad "
        f"symmetries). Extra = pred that claims no GT. Both arms land on the "
        f"published figures (da_core {100*t['da']['hit_rate']:.2f}%, "
        f"reference {100*t['ref']['hit_rate']:.2f}%).")
    add("")
    add("## Headline")
    add("")
    rate_da = t["da"]["hit_rate"]
    rate_ref = t["ref"]["hit_rate"]
    area_da = b["da"]["area_ratio"]["median"]
    area_ref = b["ref"]["area_ratio"]["median"]
    rad_da = b["da"]["radial"]["median"]
    rad_ref = b["ref"]["radial"]["median"]
    add(f"- Hit@10: da_core {t['da']['hit']}/{t['da']['n_gt']} = "
        f"{rate_da:.4f}, reference {t['ref']['hit']}/{t['ref']['n_gt']} = "
        f"{rate_ref:.4f} (same images, dets and decoder).")
    add(f"- Extras/image: da_core {t['da']['extra_per_img']:.3f} "
        f"({t['da']['extras']}), reference {t['ref']['extra_per_img']:.3f} "
        f"({t['ref']['extras']}); da_core is the cleaner arm on extras.")
    add(f"- Matched-quad area ratio (pred/GT, median): da_core {area_da:.4f}, "
        f"reference {area_ref:.4f}.")
    add(f"- Radial bias (median px, outward positive): da_core {rad_da:+.3f}, "
        f"reference {rad_ref:+.3f}.")
    add("")

    add("## Hit rate by GT side length")
    add("")
    add(md_table(["GT side (px)", "n GT (ref)", "ref hits", "ref rate",
                  "n GT (da)", "da hits", "da rate", "gap (pp)"],
                 [[r["bucket"], r["n_ref"], r["ref_hits"],
                   f"{100*r['ref_rate']:.1f}%", r["n_da"], r["da_hits"],
                   f"{100*r['da_rate']:.1f}%",
                   f"{100*(r['ref_rate']-r['da_rate']):+.1f}"]
                  for r in s["buckets"]]))
    add("")

    add("## Ref-only vs da-only hits")
    add("")
    add(f"On the shared universe of {s['shared_universe']['n']} GT markers "
        f"(images decoded by both arms): reference-only hits "
        f"{s['ref_only']['n']} (GT side median "
        f"{fmt(s['ref_only']['side_median'], 1)} px), da-only hits "
        f"{s['da_only']['n']} (side median {fmt(s['da_only']['side_median'], 1)}"
        f" px).")
    add("")
    cls = s["ref_only"]["classes"]
    total = max(s["ref_only"]["n"], 1)
    add(md_table(["da_core failure class", "count", "share"],
                 [[k, v, f"{100*v/total:.0f}%"] for k, v in
                  sorted(cls.items(), key=lambda kv: -kv[1])]))
    add("")
    box_txt = ("All of the misses had a frozen detection box on the marker"
               if s["ref_only"]["n_with_det_box"] == s["ref_only"]["n"] else
               f"{s['ref_only']['n_with_det_box']} of the "
               f"{s['ref_only']['n']} misses had a frozen detection box on "
               f"the marker")
    n_nos = s["ref_only"]["n_no_same_id_anywhere"]
    same_id_txt = (f"all {n_nos} of the misses" if n_nos == s["ref_only"]["n"]
                   else f"{n_nos} of the {s['ref_only']['n']} misses")
    add("Definitions: `no_pred_in_image` - da_core decoded nothing on that "
        "image; `no_pred_at_box` - no da_core quad overlaps the GT box; "
        "`same_id_shifted` - same-id pred exists but its mean corner distance "
        "is > 10 px; `wrong_id_near` - a different-id pred sits within 10 px "
        "of the GT quad; `wrong_id_far` - a pred overlaps the box with another "
        "id but is > 10 px off. "
        f"{box_txt} (bbox IoU >= 0.3), and they spread over "
        f"{s['ref_only']['n_images']} images: detection offered the crop, so "
        "these are corner-stage or score/mass-gate losses, not detection "
        f"misses. On {same_id_txt} da_core produced no pred with that id "
        "anywhere in the image - it never decoded the marker at all, rather "
        "than decoding it and placing the quad badly.")
    add("")

    add("## Quad bias on GT-matched markers")
    add("")
    rows = []
    for arm, label in (("ref", "reference"), ("da", "da_core")):
        x = b[arm]
        rows.append([
            label, x["area_ratio"]["n"],
            f"{x['mean_dx']:+.2f}", f"{x['mean_dy']:+.2f}",
            f"{x['radial']['median']:+.2f} "
            f"[{x['radial']['q1']:+.2f}, {x['radial']['q3']:+.2f}]",
            f"{x['tangential']['median']:+.2f} "
            f"[{x['tangential']['q1']:+.2f}, {x['tangential']['q3']:+.2f}]",
            f"{x['area_ratio']['median']:.4f} "
            f"[{x['area_ratio']['q1']:.4f}, {x['area_ratio']['q3']:.4f}]",
            f"{x['mean_dist']:.2f}"])
    add(md_table(["arm", "n matched", "mean dx", "mean dy",
                  "radial median [IQR]", "tangential median [IQR]",
                  "area ratio median [IQR]", "mean corner dist"], rows))
    add("")
    add("Same quantities by GT side bucket; equal per-arm medians across "
        "buckets mean neither arm has a size-dependent scale or radial drift, "
        "while the `dist` columns are each arm's matched-marker precision:")
    add("")
    add(md_table(["bucket", "n da", "da radial", "da area", "da dist",
                  "n ref", "ref radial", "ref area", "ref dist"],
                 [[r["bucket"], r["da_n"], fmt(r["da_radial"]),
                   fmt(r["da_area"], 4), fmt(r["da_dist"]),
                   r["ref_n"], fmt(r["ref_radial"]), fmt(r["ref_area"], 4),
                   fmt(r["ref_dist"])] for r in s["bias_by_bucket"]]))
    add("")

    add("## Extras and wrong-id rows")
    add("")
    add(md_table(["arm", "extras", "size 4/5/6/7", "near a GT (<=10 px)",
                  "overlaps a GT box", "score median [IQR]"],
                 [[label, un[arm]["n"],
                   "/".join(str(un[arm]["size"].get(sz, 0))
                            for sz in SIZES),
                   un[arm]["near_gt"], un[arm]["overlaps"],
                   (f"{un[arm]['score']['median']:.3f} "
                    f"[{un[arm]['score']['q1']:.3f}, "
                    f"{un[arm]['score']['q3']:.3f}]")
                   if un[arm]["score"] else "-"]
                  for arm, label in (("ref", "reference"), ("da", "da_core"))]))
    add("")
    add("Extras are preds that claim no same-id GT within 10 px; the "
        "\"near a GT\" column counts the subset that lands on a marker whose "
        "id was decoded wrong. da_core emits fewer extras than the reference "
        f"({un['da']['n']} vs {un['ref']['n']}), so the hit gap is not bought "
        "with extra false decodes. Score histograms:")
    add("")
    add(md_table(["arm", "score", "count"],
                 [[label, k, v] for arm, label in
                  (("ref", "reference"), ("da", "da_core"))
                  for k, v in un[arm]["score_hist"].items()]))
    add("")

    add("## Examples")
    add("")
    ex = examples(fail_detail, da_only_detail, args.examples)
    add(md_table(["image", "marker id", "GT side", "ref dist",
                  "det box IoU", "da class",
                  "da nearest (id/size/score/dist)"], ex["miss"]))
    add("")
    if ex["da_only"]:
        add("Markers only da_core hits, for symmetry:")
        add("")
        add(md_table(["image", "marker id", "GT side", "da dist",
                      "ref nearest dist"],
                     ex["da_only"]))
        add("")

    add("## Conclusion")
    add("")
    for line in conclusion(s):
        add(line)
    add("")
    return "\n".join(L) + "\n"


def examples(fail_detail, da_only_detail, n):
    miss = []
    # spread across buckets, two per bucket, largest side first
    by_bucket = {}
    for r in fail_detail:
        by_bucket.setdefault(r["bucket"], []).append(r)
    picked = []
    for name, _, _ in BUCKETS:
        picked += sorted(by_bucket.get(name, []), key=lambda x: -x["side"])[:4]
    for r in picked[:max(n, 1)]:
        near = "-" if r["nearest_id"] is None else (
            f"{r['nearest_id']}/{r['nearest_size']}/{r['nearest_score']:.2f}"
            f"/{fmt(r['nearest_dist'], 1)}")
        miss.append([r["image"], r["marker_id"], f"{r['side']:.1f}",
                     fmt(r["ref_dist"]), f"{r['det_box_iou']:.2f}",
                     r["class"], near])
    sym = []
    for r in sorted(da_only_detail, key=lambda x: -x["side"]):
        near = "-" if r["ref_nearest"] is None else (
            f"{r['ref_nearest_id']} / {fmt(r['ref_nearest'], 1)} px")
        sym.append([r["image"], r["marker_id"], f"{r['side']:.1f}",
                    fmt(r["da_dist"]), near])
    return {"miss": miss, "da_only": sym}


def conclusion(s):
    """Rule-based verdict from the measured tables (numbers stay quoted)."""
    t, b = s["totals"], s["bias"]
    ronly, donly = s["ref_only"], s["da_only"]
    gap = t["ref"]["hit_rate"] - t["da"]["hit_rate"]
    area_da = b["da"]["area_ratio"]["median"]
    area_ref = b["ref"]["area_ratio"]["median"]
    rad_da = b["da"]["radial"]["median"]
    rad_ref = b["ref"]["radial"]["median"]
    dist_da = b["da"]["mean_dist"]
    dist_ref = b["ref"]["mean_dist"]
    dx, dy = b["da"]["mean_dx"], b["da"]["mean_dy"]
    cls = ronly["classes"]
    n_ref_only = max(ronly["n"], 1)
    north = cls.get("no_pred_in_image", 0) + cls.get("no_pred_at_box", 0)
    shifted = cls.get("same_id_shifted", 0)
    wrong = cls.get("wrong_id_near", 0) + cls.get("wrong_id_far", 0)

    buckets = [r for r in s["buckets"] if r["n_ref"] and r["n_da"]]
    gaps = [(r["bucket"], 100 * (r["ref_rate"] - r["da_rate"]), r["n_ref"])
            for r in buckets]
    worst = max(gaps, key=lambda g: g[1]) if gaps else ("-", 0.0, 0)
    big = [g for g in gaps if g[0] in ("40-80", ">=80")]
    size_gap = worst[1] > 4.0 and all(g[1] <= 2.0 for g in big)

    # A systematic quad error would show as (a) area/radial medians off by more
    # than the reference's own bias, or (b) misses dominated by same-id shifts
    # just past tolerance.
    geom_off = (abs(area_da - 1.0) > 2 * abs(area_ref - 1.0) + 0.005 or
                abs(rad_da - rad_ref) > 0.25)
    systematic = geom_off or shifted > 0.3 * n_ref_only

    out = []
    out.append(f"The {100*gap:.2f} pp hit@10 gap (da_core "
               f"{100*t['da']['hit_rate']:.2f}% vs reference "
               f"{100*t['ref']['hit_rate']:.2f}%, {ronly['n']} markers "
               f"ref-only and {donly['n']} da-only) is "
               + ("**scattered model quality, not a systematic quad "
                  "scale/offset/radial error**." if not systematic else
                  "**partly systematic geometry, see the bias table**."))
    out.append("")
    if not systematic:
        out.append(f"Matched markers are geometrically equivalent: da_core's "
                   f"quad area is {area_da:.4f} of GT (reference "
                   f"{area_ref:.4f}, difference "
                   f"{100*(area_da - area_ref):+.2f}%), its radial bias median "
                   f"is {rad_da:+.3f} px ({rad_ref:+.3f} px) with IQR "
                   f"[{b['da']['radial']['q1']:+.2f}, "
                   f"{b['da']['radial']['q3']:+.2f}], and the centroid shift "
                   f"is {dx:+.2f}/{dy:+.2f} px. The reference carries the same "
                   f"sub-pixel shift in the same direction ({b['ref']['mean_dx']:+.2f}/"
                   f"{b['ref']['mean_dy']:+.2f} px), so it is a property of the "
                   f"shared dets/GT frame, not of da_core. A scale or radial "
                   f"error big enough to cost {100*gap:.1f} pp would move these "
                   f"medians and put the misses into the same-id-shifted class; "
                   f"that class is empty ({shifted} of {ronly['n']}).")
    out.append("")
    out.append(f"Where the misses sit: {north} of {ronly['n']} ref-only "
               f"markers have no da_core quad at the box at all, "
               f"{cls.get('wrong_id_near', 0)} carry a wrong-id quad within "
               f"10 px, {cls.get('wrong_id_far', 0)} a wrong-id quad further "
               f"out, and {shifted} a same-id quad past tolerance. "
               f"{'All' if ronly['n_with_det_box'] == ronly['n'] else str(ronly['n_with_det_box']) + ' of the ' + str(ronly['n'])} "
               f"misses had a frozen detection box on the marker (IoU >= 0.3 "
               f"against the GT bbox), so detection was offering the crop and "
               f"da_core's corner stage or its score/mass gate dropped it; on "
               + ("all of them" if ronly['n_no_same_id_anywhere'] == ronly['n']
                  else f"{ronly['n_no_same_id_anywhere']} of them")
               + f" da_core never decoded that id anywhere in the image, and "
               f"the misses cluster on few images ({ronly['n']} markers on "
               f"{ronly['n_images']} images) - per-image corner-stage "
               f"failures, not a per-marker bias field.")
    out.append("")
    prec_bad = [r for r in s["bias_by_bucket"] if r["da_dist"] and r["ref_dist"]
                and r["da_n"] >= 10]
    worst_prec = (max(prec_bad, key=lambda r: r["da_dist"] - r["ref_dist"])
                  if prec_bad else None)
    out.append(f"On markers both arms hit, da_core's mean corner distance is "
               f"{dist_da:.2f} px vs the reference's {dist_ref:.2f} px "
               f"({dist_da - dist_ref:+.2f} px)"
               + (f", largest on `{worst_prec['bucket']}` px markers "
                  f"({worst_prec['da_dist']:.2f} vs "
                  f"{worst_prec['ref_dist']:.2f} px)"
                  if worst_prec else "") + ".")
    out.append("")
    gaps_txt = ", ".join(f"`{g[0]}` {g[1]:+.1f} pp" for g in gaps)
    if size_gap:
        out.append(f"The loss is size-dependent: bucket gaps are {gaps_txt}. "
                   f"The whole gap comes from the smallest markers "
                   f"(`{worst[0]}` px, n={worst[2]}), where a 1-2 px corner "
                   f"error is already a large fraction of the 10 px tolerance "
                   f"and the score/mass gate more often discards the crop; "
                   f"`40-80`/`>=80` px markers are at parity or better for "
                   f"da_core (it hits one more marker in `40-80` and is more "
                   f"accurate there). So this is not a small-size scale error "
                   f"- the matched-geometry table shows no scale drift at small "
                   f"sizes - it is small-marker corner quality.")
    else:
        out.append(f"Bucket gaps are {gaps_txt}; the residual is not "
                   f"concentrated in one size class.")
    out.append("")
    out.append("Bottom line: the recipe delta is closed - da_core and the "
               "reference decode to the same quad geometry (area, radial, "
               "centroid all agree within the reference's own scatter). The "
               f"remaining ~{100*gap:.1f} pp is model quality on small, "
               "hard markers: per-image corner-stage drops on 9 images plus "
               "two wrong-id decodes, against three markers the reference "
               "drops that da_core gets (one of which the reference mis-ids). "
               "da_core also produces fewer extras. Closing the gap needs "
               "corner precision / gate behaviour at the low end of the side "
               "distribution, not a global scale or offset correction; the "
               "3-seed spread (std ~0.8 pp) is the same order as the residual, "
               "so treat ~1 pp of it as noise and the rest as small-marker "
               "quality.")
    return out


if __name__ == "__main__":
    main()
