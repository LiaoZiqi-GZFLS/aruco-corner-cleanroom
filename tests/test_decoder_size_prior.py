"""Size-head prior on the logp ranking: ``--size-prior`` / ``--decoder-size-prior``.

``decode_bench`` gained ``--size-prior w`` (default 0, logp arm only), which adds
``w * size_logit[s]`` to the candidate ranking score so the md64 size head can
break a near-tie between two marker sizes. The prior is a *ranking* term only:
the acceptance gate still applies ``--logp-thr`` to the prior-free logp score,
so a large size logit (the head's raw margin is tens of nats) cannot widen the
gate. ``w = 0`` must stay byte-identical to the pre-flag decoder, the hamming arm
must reject a non-zero prior rather than silently drop it, and the prior must
visibly re-rank: a synthetic 4x4 marker whose 0-bit 4x4 match (1.07 decades)
loses to a 4-bit 5x5 near-match (1.26) moves back to the true 4x4 under a prior
that favours the size the head actually selected.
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


def test_size_prior_arg_accepts_finite_and_rejects_non_finite():
    assert evaluate.size_prior_arg("0") == 0.0
    assert evaluate.size_prior_arg("1.5") == 1.5
    assert evaluate.size_prior_arg("-0.5") == -0.5
    for bad in ("", " ", "abc", "nan", "inf", "-inf"):
        with pytest.raises(evaluate.argparse.ArgumentTypeError):
            evaluate.size_prior_arg(bad)


def test_cli_passes_decoder_size_prior(monkeypatch, tmp_path):
    """The flag reaches ``run_set`` and defaults to 0 (no prior)."""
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
    assert seen["bound"]["decoder_size_prior"] == 0.0

    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--set", "fa", "--out", str(tmp_path / "o2"),
        "--corners-tsv", str(tsv), "--decoder-size-prior", "2.0"])
    evaluate.main()
    assert seen["bound"]["decoder_size_prior"] == 2.0


def test_run_set_rejects_a_prior_on_the_hamming_arm(tmp_path):
    """The prior is logp-only; the hamming arm has no calibrated gate to hold it.

    ``decode_bench`` exits 2 on the combination, so the evaluator fails before
    the child process instead of leaving a traceback from ``check=True``.
    """
    with pytest.raises(SystemExit) as exc:
        evaluate.run_set("fa", "model.onnx", tmp_path / "out",
                         corners_tsv=tmp_path / "corners.tsv",
                         decoder_score_mode="hamming", decoder_size_prior=0.5)
    assert "--decoder-size-prior" in str(exc.value)


def test_decode_bench_rejects_bad_prior_and_hamming_combination(tmp_path):
    """Validation runs before any image work, so the exit code is the contract."""
    _need_binary()
    tsv = tmp_path / "corners.tsv"
    tsv.write_text("a.jpg\t1.0\t0\t0 0\t10 0\t10 10\t0 10\n", encoding="utf-8")
    for extra, needle in (
            (["--size-prior", "nan"], "--size-prior"),
            (["--size-prior", "inf"], "--size-prior"),
            (["--score-mode", "hamming", "--size-prior", "0.5"],
             "--size-prior")):
        proc, _ = _run(tmp_path, tsv, "badprior", extra)
        assert proc.returncode == 2, (extra, proc.stderr)
        assert needle in proc.stderr, (extra, proc.stderr)


def test_default_and_zero_prior_are_byte_identical(tmp_path):
    """``--size-prior 0`` is the pre-flag decoder; the add is not even issued."""
    _need_binary()
    tsv = _scene(tmp_path, 6, "s6")
    proc_default, pred_default = _run(tmp_path, tsv, "default", [])
    proc_zero, pred_zero = _run(tmp_path, tsv, "zero", ["--size-prior", "0"])
    assert proc_default.returncode == 0, proc_default.stderr
    assert proc_zero.returncode == 0, proc_zero.stderr
    assert pred_default.read_bytes(), "synthetic marker did not decode"
    assert pred_default.read_bytes() == pred_zero.read_bytes()


def test_prior_keeps_a_clean_6x6_and_raises_its_score(tmp_path):
    """The prior re-weights the ranking score, so the score column moves.

    Id and size are unchanged on an unambiguous 6x6 row; only the reported
    score grows by ``w * size_logit[6x6]``.
    """
    _need_binary()
    tsv = _scene(tmp_path, 6, "s6")
    proc_w0, pred_w0 = _run(tmp_path, tsv, "s6_w0", [])
    proc_w1, pred_w1 = _run(tmp_path, tsv, "s6_w1", ["--size-prior", "1.0"])
    assert proc_w0.returncode == 0, proc_w0.stderr
    assert proc_w1.returncode == 0, proc_w1.stderr
    rows0, rows1 = _rows(pred_w0), _rows(pred_w1)
    assert rows0 and rows1
    assert rows0[0][1:3] == rows1[0][1:3] == ["42", "6"]
    assert float(rows1[0][3]) > float(rows0[0][3])


def test_prior_reranks_a_4x4_marker_back_to_its_own_size(tmp_path):
    """The ranking, not the gate, is what changes: the 4x4 exact match returns.

    Default logp ranks a 4-bit 5x5 near-match (1.26 decades) above the 0-bit
    4x4 match (1.07), so the row decodes as size 5. With the size prior the
    head's own 4x4 preference lifts the true code to first place, and its
    prior-free 1.07 still clears the 0.5 gate. A negative weight is the
    mirror-image control: it pushes the winner to a 4x4 non-exact candidate
    whose prior-free score is below the gate, so the row disappears.
    """
    _need_binary()
    tsv = _scene(tmp_path, 4, "s4")
    proc_w0, pred_w0 = _run(tmp_path, tsv, "s4_w0", [])
    proc_wp, pred_wp = _run(tmp_path, tsv, "s4_wp", ["--size-prior", "0.5"])
    proc_wn, pred_wn = _run(tmp_path, tsv, "s4_wn", ["--size-prior", "-0.5"])
    assert proc_w0.returncode == 0, proc_w0.stderr
    assert proc_wp.returncode == 0, proc_wp.stderr
    assert proc_wn.returncode == 0, proc_wn.stderr
    rows_w0, rows_wp = _rows(pred_w0), _rows(pred_wp)
    assert rows_w0 and rows_w0[0][1:3] == ["958", "5"], rows_w0
    assert rows_wp and rows_wp[0][1:3] == ["42", "4"], rows_wp
    assert _rows(pred_wn) == [], "the negative control must fall below the gate"
