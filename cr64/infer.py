"""ORT CPU inference for the 64x64 corner regressor: boxes -> quads.

``CornerRunner`` mirrors the C++ probe exactly: one crop per detection box
expanded by ``expand`` of each side and clamped to the image, resized to the
network input, min-max normalised over the whole crop, all boxes of one image
pushed through a single batched forward, then the gated ``cr64.decode`` decode
per crop. A crop whose four corners do not decode is dropped, so every returned
quad is a decodable marker. Time is measured for the whole call (crop, resize,
normalise, forward, decode) so latency is comparable with ``corner_ms`` from
``cpp/cr64_probe.cpp``.
"""

import time

import cv2
import numpy as np

from cr64.constants import SIZE
from cr64.data import crop_window, normalize_crop
from cr64.decode import decode_heatmaps


class CornerRunner:
    """Batched ONNX corner inference on CPU, one image at a time."""

    def __init__(self, onnx_path, input_size=SIZE, norm="minmax"):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path),
                                         providers=["CPUExecutionProvider"])
        self.input_size = int(input_size)
        self.norm = norm

    def run(self, image, boxes, expand=0.2, score_thr=0.2,
            mass_range=(1.0, 80.0)):
        """``image_bgr`` + ``[(x1,y1,x2,y2)]`` -> ``(list[quad(4,2)], ms)``."""
        t0 = time.perf_counter()
        crops, rects = [], []
        h, w = image.shape[:2]
        for box in boxes:
            x1, y1, x2, y2 = crop_window(box, expand, w, h)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crop = cv2.resize(image[int(y1):int(y2), int(x1):int(x2)],
                              (self.input_size, self.input_size),
                              interpolation=cv2.INTER_LINEAR)
            crops.append(normalize_crop(crop, self.norm).transpose(2, 0, 1))
            rects.append((x1, y1, x2 - x1, y2 - y1))
        out = []
        if crops:
            blob = np.stack(crops).astype(np.float32)
            hm, off = self.sess.run(None, {"input": blob})
            for i, (x, y, ww, hh) in enumerate(rects):
                q = decode_heatmaps(hm[i], off[i], score_thr=score_thr,
                                    mass_range=mass_range)
                if q is None:
                    continue
                out.append(np.stack([x + q[:, 0] * ww, y + q[:, 1] * hh],
                                    axis=1).astype(np.float32))
        return out, (time.perf_counter() - t0) * 1000.0
