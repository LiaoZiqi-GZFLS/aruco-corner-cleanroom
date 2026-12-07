"""Decoder score mode: codebook-calibrated ``logp`` ranking and its plumbing.

``decode_bench`` gained ``--score-mode hamming|logp`` (default ``hamming`` until
E9b adopted ``logp`` at ``--logp-thr 0.5``) and ``--logp-thr``, and
``evaluate.py`` forwards them as ``--decoder-score-mode`` /
``--decoder-logp-thr``. The hamming arm must stay byte-identical to the
pre-change decoder (it is still reachable explicitly), and the logp arm must
actually rank by codebook size: a clean 6x6 marker is far more significant than
a clean 4x4 one, whose 5600-code / 2^16 space makes a perfect match a ~1e-1
chance event.
"""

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
        pytest.skip(f"{ONNX} is not present")


def _scene(tmp_path, marker_size, name):
    """One rendered marker plus the corners TSV whose quad is its boundary."""
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("cv2.aruco")
    side = 200
    dict_id = (cv2.aruco.DICT_6X6_250 if marker_size == 6
               else cv2.aruco.DICT_4X4_250)
    marker = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(dict_id), 42, side)
    img = np.full((320, 320), 255, np.uint8)
    x0 = y0 = 60
    img[y0:y0 + side, x0:x0 + side] = marker
    img_path = tmp_path / f"{name}.png"
    assert cv2.imwrite(str(img_path), img)
    quad = [(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side)]
    tsv = tmp_path / f"{name}_corners.tsv"
    row = f"{img_path}\t1.0\t0.0" + "".join(f"\t{x} {y}" for x, y in quad)
    tsv.write_text(row + "\n", encoding="utf-8")
    return tsv


def _run(tmp_path, tsv, name, extra):
    pred = tmp_path / f"{name}.tsv"
    cmd = [str(EXE), "--in", str(tsv), "--pred", str(pred),
           "--onnx", str(ONNX), "--topk", "3"] + [str(a) for a in extra]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          env=evaluate._cpp_env())
    return proc, pred


def _rows(pred):
    return [r.split("\t") for r in
            pred.read_text(encoding="utf-8").splitlines() if r]


def test_logp_thr_arg_accepts_numbers_and_rejects_non_finite():
    assert evaluate.logp_thr_arg("3.0") == 3.0
    assert evaluate.logp_thr_arg("0") == 0.0
    assert evaluate.logp_thr_arg("-1.5") == -1.5
    for bad in ("", " ", "abc", "nan", "inf", "-inf"):
        with pytest.raises(evaluate.argparse.ArgumentTypeError):
            evaluate.logp_thr_arg(bad)


def test_cli_passes_decoder_score_mode_and_logp_thr(monkeypatch, tmp_path):
    """Both flags reach ``run_set``; since E9b the defaults are logp / 0.5."""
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
    assert seen["bound"]["decoder_score_mode"] == "logp"
    assert seen["bound"]["decoder_logp_thr"] == 0.5

    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--set", "fa", "--out", str(tmp_path / "o2"),
        "--corners-tsv", str(tsv), "--decoder-score-mode", "hamming",
        "--decoder-logp-thr", "4.5"])
    evaluate.main()
    assert seen["bound"]["decoder_score_mode"] == "hamming"
    assert seen["bound"]["decoder_logp_thr"] == 4.5


def test_cli_rejects_unknown_score_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--set", "fa", "--out", str(tmp_path / "out"),
        "--decoder-score-mode", "bayes"])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2


def test_decode_bench_rejects_bad_score_mode_and_thr(tmp_path):
    """Validation runs before any image work, so the exit code is the contract."""
    _need_binary()
    tsv = tmp_path / "corners.tsv"
    tsv.write_text("a.jpg\t1.0\t0\t0 0\t10 0\t10 10\t0 10\n", encoding="utf-8")
    for extra, needle in (
            (["--score-mode", "bayes"], "--score-mode"),
            (["--logp-thr", "nan"], "--logp-thr"),
            (["--logp-thr", "inf"], "--logp-thr")):
        proc, _ = _run(tmp_path, tsv, "bad", extra)
        assert proc.returncode == 2, (extra, proc.stderr)
        assert needle in proc.stderr, (extra, proc.stderr)


def test_default_score_mode_is_logp_at_half(tmp_path):
    """No flag at all == explicit ``--score-mode logp --logp-thr 0.5``."""
    _need_binary()
    tsv = _scene(tmp_path, 6, "s6")
    proc_default, pred_default = _run(tmp_path, tsv, "default", [])
    proc_explicit, pred_explicit = _run(
        tmp_path, tsv, "explicit", ["--score-mode", "logp", "--logp-thr", "0.5"])
    assert proc_default.returncode == 0, proc_default.stderr
    assert proc_explicit.returncode == 0, proc_explicit.stderr
    assert pred_default.read_bytes(), "synthetic marker did not decode"
    assert pred_default.read_bytes() == pred_explicit.read_bytes()


def test_hamming_arm_is_still_reachable_and_agrees_on_a_clean_marker(tmp_path):
    """Switching the default must not change the hamming arm's ids or quads.

    On an easy row both modes pick the same code; only the reported score
    column differs (0.0 raw vs ~7 decades), which is what keeps the archived
    hamming numbers reproducible with an explicit ``--score-mode hamming``.
    """
    _need_binary()
    tsv = _scene(tmp_path, 6, "s6")
    proc_h, pred_h = _run(tmp_path, tsv, "ham", ["--score-mode", "hamming"])
    proc_l, pred_l = _run(tmp_path, tsv, "logp", [])
    assert proc_h.returncode == 0, proc_h.stderr
    assert proc_l.returncode == 0, proc_l.stderr
    rows_h, rows_l = _rows(pred_h), _rows(pred_l)
    assert rows_h and rows_l
    assert [r[1:3] for r in rows_h] == [r[1:3] for r in rows_l]
    assert [r[4:] for r in rows_h] == [r[4:] for r in rows_l]
    assert float(rows_h[0][3]) < float(rows_l[0][3])


def test_logp_keeps_the_6x6_marker_with_a_high_score(tmp_path):
    """A clean 6x6 match is ~7 decades significant, well past the 3.0 gate."""
    _need_binary()
    tsv = _scene(tmp_path, 6, "s6")
    proc, pred = _run(tmp_path, tsv, "logp6",
                      ["--score-mode", "logp", "--logp-thr", "3.0"])
    assert proc.returncode == 0, proc.stderr
    rows = _rows(pred)
    assert len(rows) == 1
    assert rows[0][1:3] == ["42", "6"]
    assert float(rows[0][3]) >= 3.0


def test_logp_rejects_a_4x4_marker_the_hamming_arm_accepts(tmp_path):
    """The cross-size race: a 4x4 code is a 5600-code / 2^16 chance match.

    Its best possible significance is ~1.07 decades (a 0-bit 4x4 match), so the
    3.0 gate drops it while the raw hamming score accepts it at 0.00. The
    adopted 0.5 default is the level that rejects the 4x4 *non-exact* matches
    (d >= 1 scores -0.16) while keeping this exact one.
    """
    _need_binary()
    tsv = _scene(tmp_path, 4, "s4")
    proc_h, pred_h = _run(tmp_path, tsv, "ham4", ["--score-mode", "hamming"])
    assert proc_h.returncode == 0, proc_h.stderr
    rows_h = _rows(pred_h)
    assert rows_h and rows_h[0][1:3] == ["42", "4"], rows_h
    proc_l, pred_l = _run(tmp_path, tsv, "logp4",
                          ["--score-mode", "logp", "--logp-thr", "3.0"])
    assert proc_l.returncode == 0, proc_l.stderr
    assert _rows(pred_l) == []


def test_logp_threshold_zero_readmits_the_row(tmp_path):
    """The gate, not the ranking, is what dropped the 4x4 code.

    At ``--logp-thr 0`` a row comes back, which pins that the rejection above is
    the significance gate. The id itself is *not* preserved: the score is a size
    prior (a 0.0-hamming 4x4 match, ~1.07 decades, ranks below a 4-bit 5x5
    match, ~1.26), which is the intended cross-size behaviour and the reason the
    arm is only meaningful where the GT size is the significant one.
    """
    _need_binary()
    tsv = _scene(tmp_path, 4, "s4")
    proc, pred = _run(tmp_path, tsv, "logp0",
                      ["--score-mode", "logp", "--logp-thr", "0"])
    assert proc.returncode == 0, proc.stderr
    assert _rows(pred), "logp-thr 0 must re-admit the candidate the gate cut"
