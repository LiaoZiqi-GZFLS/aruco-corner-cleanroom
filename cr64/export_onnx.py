"""Export ``Cr64Net`` to ONNX as a batch-dynamic NCHW graph of raw logits.

The graph keeps the training contract intact: input ``input`` is ``[B,3,S,S]``
NCHW in the same BGR order and normalization as ``cr64.data``, and outputs
``hm``/``off`` are the pre-sigmoid logits, so any consumer (ORT here,
``cv::dnn`` upstream) applies its own sigmoid and decodes offsets exactly as
``cr64.decode`` does. Nothing is baked into the graph.

Only Conv/BatchNorm/ReLU/Resize/Concat are emitted: ``Cr64Net`` fixes every
spatial step with bilinear ``Resize``, so the graph has no ``ConvTranspose``
and stays inside the ops the OpenCV 5.x ONNX importer accepts (the harness is
built and measured against OpenCV 5.1.0; the 4.13 importer accepts the same
ops). Opset 17 is the newest version that importer handles and covers all of
the above. Batch is dynamic so the C++ side can feed one crop or a whole batch
without re-export.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from cr64.model import Cr64Net

OPSET = 17
STRIDE = 8  # three stride-2 stages; the three x2 upsamples mirror them exactly


def _check_size(input_size: int) -> None:
    """Reject sizes the stride-2 stages and x2 upsamples cannot mirror.

    Heads only land back on the input grid when ``input_size`` is a multiple of
    8. Anything else either dies inside the decoder ``Concat`` (e.g. 65 -> 33/17/9
    -> 18 vs 17) or, for ``input_size % 8 in (5, 6, 7)``, silently rounds the
    heads up to the next multiple of 8 (63 -> 64), which breaks the
    ``(cell + off) / S`` contract in ``cr64.decode``.
    """
    if input_size <= 0 or input_size % STRIDE:
        raise SystemExit(
            f"--input-size must be a positive multiple of {STRIDE}, got "
            f"{input_size}: the stages downsample by {STRIDE} and the heads are "
            f"upsampled back by {STRIDE}, so any other size moves the head grid")


def export(ckpt: str, out: str, input_size: int = 64,
           width: float = 1.0) -> tuple[Path, Cr64Net]:
    """Write ``out``; return its path and the eval-mode net used for parity."""
    _check_size(input_size)
    model = Cr64Net(width=width)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, input_size, input_size)
    torch.onnx.export(
        model, dummy, str(path), input_names=["input"],
        output_names=["hm", "off"], opset_version=OPSET, dynamo=False,
        dynamic_axes={"input": {0: "batch"}, "hm": {0: "batch"},
                      "off": {0: "batch"}})
    print(f"exported {path} ({path.stat().st_size / 1024:.0f} KB) "
          f"opset={OPSET} input=1x3x{input_size}x{input_size} dynamic=batch")
    return path, model


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export Cr64Net to batch-dynamic NCHW ONNX (logits).")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--input-size", type=int, default=64)
    ap.add_argument("--width", type=float, default=1.0,
                    help="channel width multiplier, must match the checkpoint")
    args = ap.parse_args()

    path, model = export(args.ckpt, args.out, args.input_size, args.width)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(
        0, 1, (1, 3, args.input_size, args.input_size)).astype(np.float32)
    with torch.no_grad():
        hm, off = model(torch.from_numpy(x))
    o = sess.run(None, {"input": x})
    print(f"parity hm={np.abs(o[0] - hm.numpy()).max():.2e} "
          f"off={np.abs(o[1] - off.numpy()).max():.2e}")


if __name__ == "__main__":
    main()
