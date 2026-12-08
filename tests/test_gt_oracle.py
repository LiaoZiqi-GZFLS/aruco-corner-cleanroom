"""GT-oracle corners TSV, and ``--corners-tsv`` / ``--decoder-topk`` plumbing."""

import inspect
import json
import sys

import numpy as np
import pytest

from cr64 import evaluate
from tools import gt_oracle_tsv


def _q(x, y, s=10):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)


def test_read_corners_parses_rows_and_skips_short(tmp_path):
    """Quad, det_ms and corner_ms per row; a malformed row is skipped."""
    path = tmp_path / "corners.tsv"
    path.write_text(
        "a.jpg\t1.5\t2.5\t0 0\t10 0\t10 10\t0 10\n"
        "malformed line\n"
        "a.jpg\t1.5\t2.5\t5 5\t15 5\t15 15\t5 15\n",
        encoding="utf-8")
    preds, det_ms, corner_ms = evaluate._read_corners(path)
    assert len(preds["a.jpg"]) == 2
    assert np.allclose(preds["a.jpg"][1], _q(5, 5))
    assert det_ms["a.jpg"] == 1.5 and corner_ms["a.jpg"] == 2.5


def test_raw_gt_corners_score_as_hits(tmp_path):
    """The oracle TSV fed through ``_read_corners`` keeps the GT quads exact."""
    gt = {"a.jpg": [{"marker_id": 7, "corners": _q(3, 4).tolist()}]}
    path = tmp_path / "oracle.tsv"
    gt_oracle_tsv.write_tsv([("a.jpg", 9.0, _q(3, 4).tolist())], path)
    preds, det_ms, _ = evaluate._read_corners(path)
    m = evaluate.score({"a.jpg": [(7, preds["a.jpg"][0])]}, gt, tol=10.0)
    assert m["hit"] == 1.0 and m["extra_per_img"] == 0.0
    assert det_ms["a.jpg"] == 9.0


def test_oracle_rows_use_dets_timing_and_skip_gt_without_dets(tmp_path):
    """One row per GT marker; det_ms from the dets record; no-dets GT skipped."""
    assets = tmp_path / "assets"
    (assets / "dets").mkdir(parents=True)
    (assets / "gt").mkdir(parents=True)
    (assets / "dets" / "fa.json").write_text(json.dumps(
        [{"image": "a.jpg", "det_ms": 12.5, "boxes": [[0, 0, 1, 1]]}]),
        encoding="utf-8")
    (assets / "gt" / "fa.json").write_text(json.dumps({
        "a.jpg": [{"dict_name": "DICT_ARUCO_MIP_36H12", "marker_id": 7,
                   "corners": _q(0, 0).tolist()},
                  {"dict_name": "DICT_ARUCO_MIP_36H12", "marker_id": 8,
                   "corners": _q(50, 50).tolist()}],
        "b.jpg": [{"dict_name": "DICT_ARUCO_MIP_36H12", "marker_id": 9,
                   "corners": _q(0, 0).tolist()}],
    }), encoding="utf-8")
    rows, skipped = gt_oracle_tsv.rows("fa", assets=assets, root=tmp_path / "root")
    assert skipped == 1
    assert [r[1] for r in rows] == [12.5, 12.5]
    assert rows[0][0] == str(tmp_path / "root" / "a.jpg")


def test_oracle_rows_shift_gt_into_the_pixel_center_convention(tmp_path):
    """GT rows carry the -0.5 px shift; ``shift=0`` reproduces the pre-E14 TSV."""
    assets = tmp_path / "assets"
    (assets / "dets").mkdir(parents=True)
    (assets / "gt").mkdir(parents=True)
    (assets / "dets" / "fa.json").write_text(json.dumps(
        [{"image": "a.jpg", "det_ms": 1.0, "boxes": [[0, 0, 1, 1]]}]),
        encoding="utf-8")
    (assets / "gt" / "fa.json").write_text(json.dumps({
        "a.jpg": [{"dict_name": "DICT_ARUCO_MIP_36H12", "marker_id": 7,
                   "corners": _q(3, 4).tolist()}],
    }), encoding="utf-8")
    rows, _ = gt_oracle_tsv.rows("fa", assets=assets, root=tmp_path / "root")
    assert np.allclose(rows[0][2], _q(3, 4) - 0.5)
    rows0, _ = gt_oracle_tsv.rows("fa", assets=assets, root=tmp_path / "root",
                                  shift=0.0)
    assert np.allclose(rows0[0][2], _q(3, 4))


def test_cli_passes_decoder_topk_and_corners_tsv(monkeypatch, tmp_path):
    """Both flags reach ``run_set``; ``--onnx`` may be omitted with a TSV."""
    params = list(inspect.signature(evaluate.run_set).parameters)
    seen = {}

    def fake_run_set(*a, **k):
        seen["bound"] = dict(zip(params, a)) | k
        return {}

    tsv = tmp_path / "corners.tsv"
    tsv.write_text("a.jpg\t1.0\t0\t0 0\t10 0\t10 10\t0 10\n", encoding="utf-8")
    monkeypatch.setattr(evaluate, "run_set", fake_run_set)
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--set", "fa", "--out", str(tmp_path / "out"),
        "--corners-tsv", str(tsv), "--decoder-topk", "4"])
    evaluate.main()
    assert seen["bound"]["decoder_topk"] == 4
    assert seen["bound"]["corners_tsv"] == str(tsv)
    assert seen["bound"]["onnx"] is None


def test_cli_requires_onnx_without_corners_tsv(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--set", "fa", "--out", str(tmp_path / "out")])
    try:
        evaluate.main()
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("missing --onnx without --corners-tsv must exit 2")


def test_key_overlap_fails_loudly_on_foreign_dataset_root(tmp_path):
    """A TSV from another dataset root scores 0.0/0.0 silently; it must not."""
    pred_tsv = tmp_path / "pred.tsv"
    pred_tsv.write_text(
        "Z:/elsewhere/a.jpg\t7\t6\t0.0\t0 0\t10 0\t10 10\t0 10\n"
        "Z:/elsewhere/a.jpg\t8\t6\t0.0\t20 0\t30 0\t30 10\t20 10\n",
        encoding="utf-8")
    decoded, unmatched = evaluate._read_decoded(
        pred_tsv, {str(tmp_path / "a.jpg"): "a.jpg"})
    assert decoded == {}
    assert unmatched == ["Z:/elsewhere/a.jpg"]
    gt = {"a.jpg": [{"marker_id": 7, "corners": _q(0, 0).tolist()}]}
    with pytest.raises(SystemExit) as exc:
        evaluate._require_key_overlap(decoded, gt, unmatched)
    msg = str(exc.value)
    assert "share no image" in msg
    assert "1 decoded image path(s) unmatched" in msg


def test_key_overlap_passes_and_reports_partial_mismatch(tmp_path, capsys):
    """One shared image is enough; the leftover unmatched paths are reported."""
    pred_tsv = tmp_path / "pred.tsv"
    pred_tsv.write_text(
        f"{tmp_path / 'a.jpg'}\t7\t6\t0.0\t0 0\t10 0\t10 10\t0 10\n"
        "Z:/elsewhere/a.jpg\t7\t6\t0.0\t0 0\t10 0\t10 10\t0 10\n",
        encoding="utf-8")
    decoded, unmatched = evaluate._read_decoded(
        pred_tsv, {str(tmp_path / "a.jpg"): "a.jpg"})
    assert list(decoded) == ["a.jpg"] and unmatched == ["Z:/elsewhere/a.jpg"]
    gt = {"a.jpg": [{"marker_id": 7, "corners": _q(0, 0).tolist()}]}
    evaluate._require_key_overlap(decoded, gt, unmatched)
    err = capsys.readouterr().err
    assert "1 decoded image path(s) not in the GT" in err
    # No unmatched paths and a shared key: silent, no exception.
    evaluate._require_key_overlap(decoded, gt)
    assert capsys.readouterr().err == ""
