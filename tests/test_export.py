import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from cr64.model import Cr64Net

ROOT = Path(__file__).resolve().parents[1]
# Ops that would bake sigmoid/softmax into the graph and break the raw-logit
# contract shared with cr64.decode and the C++ consumer.
PROB_OPS = {"Sigmoid", "Softmax", "LogSoftmax", "HardSigmoid"}


def _export_cmd(tmp_path, *extra):
    ckpt = tmp_path / "m.pth"
    torch.save(Cr64Net().state_dict(), ckpt)
    out = tmp_path / "m.onnx"
    cmd = [sys.executable, "-m", "cr64.export_onnx",
           "--ckpt", str(ckpt), "--out", str(out), *extra]
    return ckpt, out, cmd


def test_export_parity(tmp_path):
    ckpt, onnx_path, cmd = _export_cmd(tmp_path, "--input-size", "64")
    subprocess.run(cmd, check=True, cwd=ROOT)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(0, 1, (2, 3, 64, 64)).astype(np.float32)
    o = sess.run(None, {"input": x})
    net = Cr64Net().eval()
    net.load_state_dict(torch.load(ckpt))
    with torch.no_grad():
        hm, off = net(torch.from_numpy(x))
    assert np.abs(o[0] - hm.numpy()).max() < 1e-4
    assert np.abs(o[1] - off.numpy()).max() < 1e-4

    graph = onnx.load(str(onnx_path))
    assert graph.opset_import[0].version == 17
    assert [i.name for i in graph.graph.input] == ["input"]
    assert [o_.name for o_ in graph.graph.output] == ["hm", "off"]
    batch_dim = graph.graph.input[0].type.tensor_type.shape.dim[0]
    assert batch_dim.dim_param == "batch"
    ops = [n.op_type for n in graph.graph.node]
    assert not any(op == "ConvTranspose" for op in ops)
    # Raw logits only: no probability/softmax op may be baked in.
    assert not any(op in PROB_OPS for op in ops), [op for op in ops if op in PROB_OPS]
    # Heads stay on the input grid, so (cell + off) / S keeps its meaning.
    for head in graph.graph.output:
        spatial = [d.dim_value for d in head.type.tensor_type.shape.dim[2:]]
        assert spatial == [64, 64], (head.name, spatial)


def test_export_parity_width_half(tmp_path):
    """--width 0.5 exports the narrower graph with the same 64px head grid."""
    ckpt = tmp_path / "m.pth"
    torch.save(Cr64Net(width=0.5).state_dict(), ckpt)
    out = tmp_path / "m.onnx"
    subprocess.run([sys.executable, "-m", "cr64.export_onnx", "--ckpt", str(ckpt),
                    "--out", str(out), "--input-size", "64", "--width", "0.5"],
                   check=True, cwd=ROOT)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(0, 1, (1, 3, 64, 64)).astype(np.float32)
    o = sess.run(None, {"input": x})
    net = Cr64Net(width=0.5).eval()
    net.load_state_dict(torch.load(ckpt))
    with torch.no_grad():
        hm, off = net(torch.from_numpy(x))
    assert np.abs(o[0] - hm.numpy()).max() < 1e-4
    assert np.abs(o[1] - off.numpy()).max() < 1e-4


@pytest.mark.parametrize("size", [65, 63])
def test_export_rejects_bad_input_size(tmp_path, size):
    """Non-multiples of 8 must exit nonzero instead of exporting a bad graph.

    Before the guard, 65 crashed deep inside the decoder Concat (33/17/9 -> 18 vs
    17) and 63 exported fine but silently rounded the heads up to 64, so both
    shapes of failure are covered.
    """
    _, onnx_path, cmd = _export_cmd(tmp_path, "--input-size", str(size))
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert res.returncode != 0
    assert "multiple of 8" in res.stderr
    assert not onnx_path.exists()
