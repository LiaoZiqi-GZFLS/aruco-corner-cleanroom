"""Guards that keep the evaluator from reporting plausible-but-wrong numbers.

Two silent-wrong-number paths are pinned here: a ``cpp`` run without the
probe's ``--time`` sidecar (corner_ms/total_ms would print as 0.0) and
``--norm 255 --backend cpp`` (the C++ probe normalizes min-max only, so the
flag would be ignored). Both must fail loudly instead.
"""

import subprocess
from pathlib import Path

import pytest

from cr64 import evaluate


def _fake_assets(tmp_path):
    dets = [{"image": "a.jpg", "h": 64, "w": 64, "det_ms": 1.0,
             "boxes": [[0.0, 0.0, 32.0, 32.0]]}]
    gt = {"a.jpg": [{"dict_name": "DICT_6X6_250", "marker_id": 7,
                     "corners": [[0, 0], [10, 0], [10, 10], [0, 10]]}]}
    return dets, gt


def test_cpp_norm_flag_is_rejected_before_any_work(tmp_path):
    """``--backend cpp`` accepts min-max only; ``--norm 255`` is a hard error."""
    with pytest.raises(SystemExit, match="not supported by the cpp backend"):
        evaluate.run_set("fa", "model.onnx", tmp_path / "out", backend="cpp",
                         norm="255")


@pytest.mark.parametrize("mode", ["missing", "empty"])
def test_cpp_backend_without_corner_times_is_fatal(mode, tmp_path, monkeypatch):
    """A missing or empty ``corner_time.tsv`` must not become corner_ms 0.0."""
    dets, gt = _fake_assets(tmp_path)
    monkeypatch.setattr(evaluate, "_load", lambda set_name: (dets, gt))
    monkeypatch.setattr(evaluate, "dataset_root", lambda set_name: tmp_path)
    monkeypatch.setattr(evaluate, "_cpp_env", lambda: {})

    def fake_probe(cmd, check, env):
        corners = Path(cmd[cmd.index("--out") + 1])
        corners.write_text(
            f"{tmp_path / 'a.jpg'}\t1.0\t2.0\t0 0\t10 0\t10 10\t0 10\n",
            encoding="utf-8")
        if mode == "empty":
            Path(cmd[cmd.index("--time") + 1]).write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(evaluate.subprocess, "run", fake_probe)
    with pytest.raises(SystemExit, match="no corner timings"):
        evaluate.run_set("fa", "model.onnx", tmp_path / "out", backend="cpp")
