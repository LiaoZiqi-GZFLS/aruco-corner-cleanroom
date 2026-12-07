"""Decoder multi-scale flags: argument parsing, validation and default parity.

``decode_bench`` gained ``--quad-scales`` / ``--consensus`` and ``evaluate.py``
passes them through as ``--decoder-scales`` / ``--decoder-consensus``. The
defaults (single scale 1.0, consensus ``best``) must reproduce the pre-change
decoder output byte for byte, so that parity is pinned here as a subprocess
comparison rather than an inspection.
"""

import argparse
import inspect
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cr64 import evaluate

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "cpp/build/Release/decode_bench.exe"
ONNX = ROOT / "assets/decoder/md64_dict.onnx"


def _need_binary():
    if not EXE.exists():
        pytest.skip(f"{EXE} is not built")
    if not ONNX.exists():
        pytest.skip(f"{ONNX} is not present (assets are not committed)")


def _scene(tmp_path):
    """A real 6x6 marker rendered into a PNG plus the matching corners TSV.

    The quad is the outer marker boundary, which is what the corner stage emits,
    so the decoder has a code it can actually reach; the scale sweep then only
    perturbs that quad instead of testing an undecodable pattern.
    """
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("cv2.aruco")
    side = 200
    marker = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250), 42, side)
    img = np.full((320, 320), 255, np.uint8)
    x0 = y0 = 60
    img[y0:y0 + side, x0:x0 + side] = marker
    img_path = tmp_path / "scene.png"
    assert cv2.imwrite(str(img_path), img)
    quad = [(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side)]
    tsv = tmp_path / "corners.tsv"
    row = f"{img_path}\t1.0\t0.0" + "".join(f"\t{x} {y}" for x, y in quad)
    tsv.write_text(row + "\n", encoding="utf-8")
    return tsv, img_path


def _run(tmp_path, tsv, name, extra):
    pred = tmp_path / f"{name}.tsv"
    cmd = [str(EXE), "--in", str(tsv), "--pred", str(pred),
           "--onnx", str(ONNX), "--topk", "3"] + [str(a) for a in extra]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          env=evaluate._cpp_env())
    return proc, pred


def test_scales_arg_normalizes_and_rejects():
    """``--decoder-scales`` is a positive finite CSV; blanks and junk exit 2."""
    assert evaluate.decoder_scales_arg("1.0") == "1.0"
    assert evaluate.decoder_scales_arg("0.96, 0.98 ,1.00") == "0.96,0.98,1.0"
    for bad in ("", " ", "abc", "0", "0.0", "-1", "nan", "inf", "1.0,",
                ",1.0", "1.0,,1.0"):
        with pytest.raises(argparse.ArgumentTypeError):
            evaluate.decoder_scales_arg(bad)


def test_cli_passes_decoder_scales_and_consensus(monkeypatch, tmp_path):
    """Both new flags reach ``run_set``; defaults stay single-scale ``best``."""
    params = list(inspect.signature(evaluate.run_set).parameters)
    seen = {}

    def fake_run_set(*a, **k):
        seen["bound"] = dict(zip(params, a)) | k
        return {}

    tsv = tmp_path / "corners.tsv"
    tsv.write_text("a.jpg\t1.0\t0\t0 0\t10 0\t10 10\t0 10\n", encoding="utf-8")
    monkeypatch.setattr(evaluate, "run_set", fake_run_set)

    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--set", "fa", "--out", str(tmp_path / "o1"),
        "--corners-tsv", str(tsv)])
    evaluate.main()
    assert seen["bound"]["decoder_scales"] == "1.0"
    assert seen["bound"]["decoder_consensus"] == "best"

    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--set", "fa", "--out", str(tmp_path / "o2"),
        "--corners-tsv", str(tsv), "--decoder-scales", "0.96,1.0",
        "--decoder-consensus", "vote"])
    evaluate.main()
    assert seen["bound"]["decoder_scales"] == "0.96,1.0"
    assert seen["bound"]["decoder_consensus"] == "vote"


def test_cli_rejects_unknown_consensus(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--set", "fa", "--out", str(tmp_path / "out"),
        "--decoder-consensus", "average"])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2


def test_decode_bench_rejects_bad_scale_and_consensus(tmp_path):
    """Validation runs before any image work, so the exit code is the contract."""
    _need_binary()
    tsv = tmp_path / "corners.tsv"
    tsv.write_text("a.jpg\t1.0\t0\t0 0\t10 0\t10 10\t0 10\n", encoding="utf-8")
    for extra, needle in (
            (["--quad-scales", ""], "--quad-scales"),
            (["--quad-scales", "1.0,zero"], "--quad-scales"),
            (["--quad-scales", "0"], "--quad-scales"),
            (["--consensus", "average"], "--consensus")):
        proc, _ = _run(tmp_path, tsv, "bad", extra)
        assert proc.returncode == 2, (extra, proc.stderr)
        assert needle in proc.stderr, (extra, proc.stderr)


def test_single_scale_default_is_byte_identical(tmp_path):
    """The pre-change behaviour: default output == explicit 1.0/best output."""
    _need_binary()
    tsv, _ = _scene(tmp_path)
    proc_default, pred_default = _run(tmp_path, tsv, "default", [])
    proc_explicit, pred_explicit = _run(
        tmp_path, tsv, "explicit", ["--quad-scales", "1.0", "--consensus",
                                    "best"])
    assert proc_default.returncode == 0, proc_default.stderr
    assert proc_explicit.returncode == 0, proc_explicit.stderr
    rows = pred_default.read_text(encoding="utf-8").splitlines()
    assert rows, "synthetic marker did not decode; parity test would be vacuous"
    assert rows[0].split("\t")[1:3] == ["42", "6"]
    assert pred_default.read_bytes() == pred_explicit.read_bytes()


def test_multiscale_vote_still_decodes_the_marker(tmp_path):
    """Scale sweep + vote consensus keeps the reachable code and the quad."""
    _need_binary()
    tsv, _ = _scene(tmp_path)
    proc, pred = _run(tmp_path, tsv, "vote",
                      ["--quad-scales", "0.96,0.98,1.0,1.02,1.04",
                       "--consensus", "vote"])
    assert proc.returncode == 0, proc.stderr
    rows = pred.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    cols = rows[0].split("\t")
    assert cols[1:3] == ["42", "6"]
    # The reported quad is the input quad, not the last scaled candidate.
    quad = [[float(v) for v in c.split()] for c in cols[4:8]]
    assert np.allclose(quad, [[60, 60], [260, 60], [260, 260], [60, 260]])


def test_multiscale_best_mode_runs(tmp_path):
    _need_binary()
    tsv, _ = _scene(tmp_path)
    proc, pred = _run(tmp_path, tsv, "best",
                      ["--quad-scales", "0.96,1.0,1.04", "--consensus", "best"])
    assert proc.returncode == 0, proc.stderr
    rows = pred.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1 and rows[0].split("\t")[1:3] == ["42", "6"]
