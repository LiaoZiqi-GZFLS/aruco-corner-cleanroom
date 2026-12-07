"""hit@tol / extra-per-image evaluation over the frozen assets.

Protocol (the ``opt_Aruco`` ``eval_cpp`` convention): the corner stage consumes
the frozen detection boxes and never reruns detection. A prediction hits when a
GT marker of the same id on the same image has a mean corner distance within
``tolerance``; a prediction that matches nothing is an extra. Matching is by
marker id only: ``dict_name`` is deliberately ignored (the frozen GT spans 17
dictionaries and ids repeat across them), so a decoded id that exists in any of
them can claim the GT of the same id. Ground truth is
counted only on images that produced at least one decoded marker, so a failed
corner stage cannot be hidden by diluting the denominator; the unconditional
total is reported separately as ``n_gt_all``.

Two backends produce the corners: ``python`` (ORT via ``cr64.infer``) and
``cpp`` (``cpp/build/Release/cr64_probe.exe``, whose ``--time`` sidecar carries
the per-image ``corner_ms``). Both then share one decoder,
``cpp/build/Release/decode_bench.exe`` with ``assets/decoder/md64_dict.onnx``,
so decoded ids are comparable across backends. ``--corners-tsv`` replaces both
corner backends with a pre-existing TSV (the GT-quad oracle in
``tools/gt_oracle_tsv.py``, or any reference corner stage), keeping the same
decoder and scoring; ``--decoder-topk`` is the decoder's size-head search width.
``--decoder-scales`` / ``--decoder-consensus`` forward the decoder's per-quad
multi-scale sweep and the rule that folds its candidates (default ``1.0`` /
``best``, i.e. the single-scale decode). ``--decoder-score-mode
hamming|logp`` forwards the candidate ranking: ``logp`` (the default) ranks by
``-log10`` of the codebook union-bound chance probability and accepts at
``--decoder-logp-thr`` (default 0.5), ``hamming`` keeps the historical
``hamming / s^2`` score accepted at 0.15. ``--decoder-size-prior`` (default 0,
logp only) adds ``w * size_logit[s]`` to the ranking score so the size head can
break a near-tie between two sizes; the acceptance gate still uses the
prior-free logp term.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cr64.infer import CornerRunner  # noqa: E402

ENV = {"fa": "CR64_FA_ROOT", "gplus_ho": "CR64_GPLUS_ROOT",
       "liu4k": "CR64_LIU_ROOT"}
# Both C++ tools link OpenCV, so their runtime directory has to be on the child
# PATH; override with CR64_OPENCV_BIN when OpenCV lives elsewhere.
OPENCV_BIN = Path(os.environ.get("CR64_OPENCV_BIN",
                                 "C:/opencv_pkg5/opencv/build/x64/vc16/bin"))


def dataset_root(set_name, config="configs/datasets.yaml"):
    """Local image root for a set: environment override, then the config file."""
    cfg_path = Path(config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = {}
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    root = os.environ.get(ENV[set_name]) or cfg.get(set_name)
    if not root:
        raise SystemExit(f"set {ENV[set_name]} or {cfg_path}")
    return Path(root)


def quad_dist(a, b):
    """Mean corner distance, minimal over the 4 rotations and 2 traversals.

    ArUco corner order is only defined up to the quad's cyclic start and its
    winding, and both the corner stage and the GT can pick either, so the
    distance folds out the ambiguity instead of punishing it.
    """
    a = np.asarray(a, np.float32).reshape(4, 2)
    b = np.asarray(b, np.float32).reshape(4, 2)
    best = 1e9
    for f in (b, b[::-1]):
        for k in range(4):
            best = min(best, float(np.linalg.norm(
                a - np.roll(f, k, axis=0), axis=1).mean()))
    return best


def score(preds, gt, tol=10.0):
    """``{img: [(id, quad)]}`` vs ``{img: [gt_box]}`` -> hit rate and extras.

    ``n_gt`` counts GT only on images present in ``preds`` (i.e. images with at
    least one decoded marker); each GT may be claimed once, and a prediction
    that claims nothing is an extra.
    """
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


def _load(set_name):
    dets = json.loads((ROOT / "assets/dets" / f"{set_name}.json")
                      .read_text(encoding="utf-8"))
    gt = json.loads((ROOT / "assets/gt" / f"{set_name}.json")
                    .read_text(encoding="utf-8"))
    return dets, gt


def _cpp_env():
    """Child env with the OpenCV runtime on PATH; both DLL-linked tools need it."""
    env = os.environ.copy()
    env["PATH"] = str(OPENCV_BIN) + os.pathsep + env.get("PATH", "")
    return env


def decoder_scales_arg(text):
    """Validate ``--decoder-scales`` and return the CSV handed to decode_bench.

    Each entry must be a positive finite factor: 0 or a negative scale collapses
    or mirrors the quad and would silently decode a different region, and the
    decoder rejects those anyway, so the failure belongs at argument parsing.
    """
    out = []
    for tok in str(text).split(","):
        tok = tok.strip()
        try:
            v = float(tok)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"invalid scale {tok!r}: expected a positive number") from None
        if not (v > 0.0) or v in (float("inf"), float("-inf")) or v != v:
            raise argparse.ArgumentTypeError(
                f"invalid scale {tok!r}: expected a positive finite number")
        out.append(str(v))
    if not out:
        raise argparse.ArgumentTypeError("no scales given")
    return ",".join(out)


def _finite_float_arg(text, what):
    """Parse a finite float for a decoder knob; nan/inf are never meaningful.

    ``decode_bench`` validates the same values, but a NaN reaching it as a
    threshold or prior would silently rescore every candidate, and a typo here
    should fail at argument parsing, not inside the child process.
    """
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid {what} {text!r}: expected a number") from None
    if v != v or v in (float("inf"), float("-inf")):
        raise argparse.ArgumentTypeError(
            f"invalid {what} {text!r}: expected a finite number")
    return v


def logp_thr_arg(text):
    """Validate ``--decoder-logp-thr``; nan/inf would make the gate meaningless.

    ``decode_bench`` compares scores with a plain ``>=``, so a NaN threshold
    silently rejects every candidate and an infinite one accepts none - both
    read as a legitimate ``hit 0.0`` run, so they are rejected here.
    """
    return _finite_float_arg(text, "logp threshold")


def size_prior_arg(text):
    """Validate ``--decoder-size-prior``; any finite weight is legal.

    A negative weight is the mirror image of the prior and is allowed on
    purpose: it is the control that shows the effect is the size head's
    direction and not just any re-weighting.
    """
    return _finite_float_arg(text, "size prior")


def _read_decoded(pred_tsv, key_of):
    """decode_bench rows -> ``({image key: [(marker_id, quad)]}, unmatched)``.

    Rows are ``image \\t id \\t size \\t score \\t "x y" x4`` and ``key_of`` maps
    this set's resolved image paths to GT keys. Paths outside ``key_of`` (a TSV
    built under a different dataset root, or a reference corner stage with its
    own paths) cannot be scored; they are returned as a unique list instead of
    being dropped silently, so ``_require_key_overlap`` can turn the wiring
    error into a failure.
    """
    decoded, unmatched, seen = {}, [], set()
    for line in Path(pred_tsv).read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) < 8:
            continue
        key = key_of.get(p[0])
        if key is None:
            if p[0] not in seen:
                seen.add(p[0])
                unmatched.append(p[0])
            continue
        decoded.setdefault(key, []).append(
            (int(p[1]), np.array([[float(v) for v in pt.split()]
                                  for pt in p[4:8]], np.float32)))
    return decoded, unmatched


def _require_key_overlap(preds, gt, unmatched=()):
    """Fail loudly when the decoded rows and the GT share no image.

    ``_read_decoded`` keys everything through the GT, so a TSV whose image
    paths do not resolve into this set scores an empty prediction map - hit 0.0
    and extra 0.0 - which looks like a valid (if terrible) run. Zero overlap is
    a wiring error, not a result. A partial mismatch is allowed but reported:
    the unmatched image-path count is printed whenever it is non-zero.
    """
    shared = set(preds).intersection(gt)
    if not shared:
        detail = (f"{len(unmatched)} decoded image path(s) unmatched, e.g. "
                  f"{unmatched[0]}" if unmatched else
                  "the decoder emitted no row for any known image path")
        raise SystemExit(
            f"decoded preds share no image with the GT for this set ({detail});"
            f" was the TSV built under the same dataset root? Unmatched rows "
            f"are not scored, so this would otherwise report a plausible "
            f"hit 0.0 / extra 0.0 run.")
    if unmatched:
        print(f"warning: {len(unmatched)} decoded image path(s) not in the GT "
              f"({len(shared)} image(s) matched); e.g. {unmatched[0]}",
              file=sys.stderr)


def _read_times(time_tsv):
    """One ``image \\t ms`` line per processed image -> ``{image: ms}``."""
    out = {}
    path = Path(time_tsv)
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 2:
            out[p[0]] = float(p[1])
    return out


def _read_corners(corners_path):
    """corners.tsv -> ``({image: [quad]}, {image: det_ms}, {image: corner_ms})``.

    Rows are ``image \\t det_ms \\t corner_ms \\t "x y" x4`` with resolved image
    paths, the same layout ``cr64_probe`` writes and ``decode_bench`` reads, so a
    pre-existing TSV (GT oracle, reference corner stage) can be scored through
    the shared decoder without rerunning the corner model. Short rows are
    skipped rather than raising, matching ``decode_bench``'s own tolerance.
    """
    preds, det_ms, corner_ms = {}, {}, {}
    for line in Path(corners_path).read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) < 7:
            continue
        quad = np.array([[float(v) for v in pt.split()] for pt in p[3:7]],
                        np.float32)
        preds.setdefault(p[0], []).append(quad)
        det_ms[p[0]] = float(p[1])
        corner_ms[p[0]] = float(p[2])
    return preds, det_ms, corner_ms


def run_set(set_name, onnx, out_dir, backend="python", tolerance=10.0,
            score_thr=0.2, mass_min=1.0, mass_max=80.0, input_size=64,
            norm="minmax", decoder_topk=3, corners_tsv=None,
            decoder_scales="1.0", decoder_consensus="best",
            decoder_score_mode="logp", decoder_logp_thr=0.5,
            decoder_size_prior=0.0):
    """Evaluate one frozen set; write ``results.json`` and return its metrics.

    ``corners_tsv`` short-circuits the corner stage: the given TSV is decoded
    and scored as-is, so the corner timing median is whatever that file says
    (0 for the GT oracle). ``onnx`` is unused then and may be ``None``.
    """
    if backend == "cpp" and norm != "minmax":
        raise SystemExit(
            f"--norm {norm} is not supported by the cpp backend: "
            f"cpp/build/Release/cr64_probe.exe normalizes min-max only, so the "
            f"flag would be silently ignored; use --backend python or "
            f"--norm minmax")
    if decoder_size_prior and decoder_score_mode != "logp":
        raise SystemExit(
            f"--decoder-size-prior {decoder_size_prior} is a logp-arm ranking "
            f"prior; decode_bench rejects it with --decoder-score-mode "
            f"{decoder_score_mode}, so the hamming arm cannot carry a prior")
    import cv2
    dets, gt = _load(set_name)
    root = dataset_root(set_name)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds, det_ms, corner_ms = {}, {}, {}

    if corners_tsv:
        corners_path = Path(corners_tsv)
        preds, det_ms, corner_ms = _read_corners(corners_path)
        if not preds:
            raise SystemExit(f"no corner rows in {corners_path}")
    else:
        corners_path = out / "corners.tsv"
        dets_tsv = out / "dets.tsv"
        with open(dets_tsv, "w", encoding="utf-8") as f:
            for rec in dets:
                path = str(root / rec["image"])
                for b in rec["boxes"]:
                    f.write(f"{path}\t{rec['det_ms']}"
                            f"\t{b[0]} {b[1]} {b[2]} {b[3]}\n")

        if backend == "python":
            runner = CornerRunner(onnx, input_size=input_size, norm=norm)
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
                # Quads only: the python backend reports no ids, so ``preds``
                # here feeds the valid-crop rate and the shared decoder writes
                # corners.tsv.
                preds.setdefault(path, [])
                for q in quads:
                    preds[path].append(q)
            with open(corners_path, "w", encoding="utf-8") as f:
                for path, quads in preds.items():
                    for q in quads:
                        f.write(f"{path}\t{det_ms[path]}\t{corner_ms[path]}")
                        for x, y in q:
                            f.write(f"\t{x} {y}")
                        f.write("\n")
        else:
            exe = ROOT / "cpp/build/Release/cr64_probe.exe"
            probe_time = out / "corner_time.tsv"
            subprocess.run([str(exe), "--in", str(dets_tsv), "--out",
                            str(corners_path), "--onnx", str(onnx),
                            "--crop", str(input_size),
                            "--score-thr", str(score_thr),
                            "--mass-min", str(mass_min),
                            "--mass-max", str(mass_max),
                            "--time", str(probe_time)], check=True, env=_cpp_env())
            for line in corners_path.read_text(encoding="utf-8").splitlines():
                p = line.split("\t")
                if len(p) < 7:
                    continue
                q = np.array([[float(v) for v in pt.split()] for pt in p[3:7]],
                             np.float32)
                preds.setdefault(p[0], []).append(q)
            for rec in dets:
                det_ms[str(root / rec["image"])] = rec["det_ms"]
            corner_ms = _read_times(probe_time)
            if not corner_ms:
                # Without the --time sidecar corner_ms/total_ms would silently
                # report 0.0, which reads as an impossibly fast corner stage.
                raise SystemExit(
                    f"cpp backend wrote no corner timings ({probe_time} is "
                    f"missing or empty): corner_ms/total_ms would be reported "
                    f"as 0.0; check that cr64_probe.exe ran with --time")

    pred_tsv = out / "pred.tsv"
    time_tsv = out / "decode_time.tsv"
    subprocess.run([str(ROOT / "cpp/build/Release/decode_bench.exe"),
                    "--in", str(corners_path), "--pred", str(pred_tsv),
                    "--time", str(time_tsv), "--onnx",
                    str(ROOT / "assets/decoder/md64_dict.onnx"),
                    "--hthr", "0.15", "--topk", str(int(decoder_topk)),
                    "--quad-scales", str(decoder_scales),
                    "--consensus", str(decoder_consensus),
                    "--score-mode", str(decoder_score_mode),
                    "--logp-thr", str(float(decoder_logp_thr)),
                    "--size-prior", str(float(decoder_size_prior))],
                   check=True, env=_cpp_env())
    key_of = {str(root / k): k for k in gt}
    decoded, unmatched = _read_decoded(pred_tsv, key_of)
    _require_key_overlap(decoded, gt, unmatched)

    m = score(decoded, gt, tolerance)
    dec_map = _read_times(time_tsv)
    times = list(dec_map.values())
    keys = list(corner_ms)
    m.update({
        "n_gt_all": sum(len(v) for v in gt.values()),
        "n_img": len(dets) if not corners_tsv else len(preds),
        "corner_valid_rate": sum(1 for qs in preds.values() if qs) / max(len(dets), 1),
        "det_ms": statistics.median(det_ms.values()) if det_ms else 0,
        "corner_ms": statistics.median(corner_ms.values()) if corner_ms else 0,
        "dec_ms": statistics.median(times) if times else 0,
        "total_ms": statistics.median(
            [det_ms.get(k, 0) + corner_ms.get(k, 0) + dec_map.get(k, 0)
             for k in keys]) if keys else 0,
        "set": set_name, "backend": backend,
        "corner_source": "tsv" if corners_tsv else backend,
        "decoder_topk": int(decoder_topk),
        "decoder_scales": str(decoder_scales),
        "decoder_consensus": str(decoder_consensus),
        "decoder_score_mode": str(decoder_score_mode),
        "decoder_logp_thr": float(decoder_logp_thr),
        "decoder_size_prior": float(decoder_size_prior),
    })
    (out / "results.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["fa", "gplus_ho", "liu4k"])
    ap.add_argument("--onnx", default=None,
                    help="corner model; required unless --corners-tsv is given")
    ap.add_argument("--backend", default="python", choices=["python", "cpp"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=10.0)
    ap.add_argument("--score-thr", type=float, default=0.2)
    ap.add_argument("--mass-min", type=float, default=1.0)
    ap.add_argument("--mass-max", type=float, default=80.0)
    ap.add_argument("--input-size", type=int, default=64)
    ap.add_argument("--norm", default="minmax", choices=["minmax", "255"])
    ap.add_argument("--decoder-topk", type=int, default=3, choices=[1, 2, 3, 4],
                    help="decoder size-head search width (4 = all sizes)")
    ap.add_argument("--corners-tsv", default=None,
                    help="decode this corners TSV instead of a corner stage")
    ap.add_argument("--decoder-scales", type=decoder_scales_arg, default="1.0",
                    help="per-quad scale sweep for the decoder, e.g. "
                         "0.96,0.98,1.0,1.02,1.04 (default 1.0)")
    ap.add_argument("--decoder-consensus", default="best",
                    choices=["best", "vote"],
                    help="rule folding the multi-scale candidates")
    ap.add_argument("--decoder-score-mode", default="logp",
                    choices=["hamming", "logp"],
                    help="candidate ranking: codebook-calibrated -log10(p) "
                         "(default) or the historical raw hamming/s^2")
    ap.add_argument("--decoder-logp-thr", type=logp_thr_arg, default=0.5,
                    help="logp arm acceptance threshold, score >= thr "
                         "(default 0.5: no 4x4 at d >= 1, 6x6 out to d = 6)")
    ap.add_argument("--decoder-size-prior", type=size_prior_arg, default=0.0,
                    help="logp arm only: add w * size_logit[s] to the ranking "
                         "score (default 0, i.e. no prior)")
    args = ap.parse_args()
    if not args.corners_tsv and not args.onnx:
        ap.error("--onnx is required unless --corners-tsv is given")
    m = run_set(args.set, args.onnx, args.out, args.backend, args.tol,
                args.score_thr, args.mass_min, args.mass_max, args.input_size,
                args.norm, args.decoder_topk, args.corners_tsv,
                args.decoder_scales, args.decoder_consensus,
                args.decoder_score_mode, args.decoder_logp_thr,
                args.decoder_size_prior)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
