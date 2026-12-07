import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

from cr64.model import Cr64Net


def test_export_parity(tmp_path):
    ckpt = tmp_path / "m.pth"
    torch.save(Cr64Net().state_dict(), ckpt)
    onnx_path = tmp_path / "m.onnx"
    cmd = [sys.executable, "-m", "cr64.export_onnx",
           "--ckpt", str(ckpt), "--out", str(onnx_path), "--input-size", "64"]
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1])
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
    assert not any(n.op_type == "ConvTranspose" for n in graph.graph.node)
