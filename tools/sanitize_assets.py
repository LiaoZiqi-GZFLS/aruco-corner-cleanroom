"""Freeze final_e2e dets/GT into path-free repo assets.

Detection boxes and ground-truth corners are copied verbatim apart from the
image identifier, which becomes a dataset-relative key (``441.jpg`` for the flat
sets, ``seq_00/00/0001.jpg`` for G+HO). Absolute producer paths therefore never
reach the repository, and the same key resolves under any local dataset root
declared in ``configs/datasets.yaml``.

Ground truth keeps only boxes whose ``dict_name`` is one of the 17 md64
dictionaries the decoder knows and that carry four corners.

The upstream corner annotations are CC-BY-4.0 (FlyingArUco v2, G+ArUco,
Liu4K); this tool only filters and re-keys them, so the CC-BY-4.0 terms and the
attribution written into ``ASSETS.md`` travel with the output - the GT JSON is
not project-owned Apache-2.0 content.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cr64.constants import DICT_NAMES  # noqa: E402

SETS = ("fa", "gplus_ho", "liu4k")


def _posix(path):
    """Separator-normalised string; ``Path`` alone would restore backslashes."""
    return str(path).replace("\\", "/")


def dataset_key(set_name, image_path):
    """Producer path -> dataset-relative key, independent of the host OS."""
    text = _posix(image_path)
    if set_name == "gplus_ho":
        m = re.search(r"(seq_\d+/\d+/\d+\.jpg)$", text)
        return m.group(1) if m else text.rsplit("/", 1)[-1]
    return text.rsplit("/", 1)[-1]


def ann_name(set_name, key):
    """Dataset-relative key -> annotation file name next to the dataset images."""
    if set_name == "gplus_ho":
        m = re.match(r"seq_(\d+)/\d+/(\d+)\.jpg$", key)
        return f"{m.group(1)}_{m.group(2)}.json"
    return key.rsplit(".", 1)[0] + ".json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-e2e", default="../opt_Aruco/work_dirs/final_e2e")
    ap.add_argument("--ann-fa", default="../opt_Aruco/data/raw/flyingarucov2_ann")
    ap.add_argument("--ann-gplus", default="../opt_Aruco/data/labelv2_gplus_ho/ann")
    ap.add_argument("--ann-liu", default="../opt_Aruco/data/raw/liu4k_ann")
    ap.add_argument("--decoder", default="../opt_Aruco/work_dirs/multidict_decoder/md64_dict.onnx")
    ap.add_argument("--detector", default="../opt_Aruco/release/yunet_aruco_n_v62_mixreal3.onnx")
    ap.add_argument("--out", default=str(ROOT / "assets"))
    args = ap.parse_args()
    anns = {"fa": Path(args.ann_fa), "gplus_ho": Path(args.ann_gplus),
            "liu4k": Path(args.ann_liu)}
    out = Path(args.out)
    (out / "dets").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    (out / "decoder").mkdir(parents=True, exist_ok=True)
    (out / "detector").mkdir(parents=True, exist_ok=True)
    counts = {}
    for set_name in SETS:
        dets = json.loads((Path(args.final_e2e) / set_name / "dets.json")
                          .read_text(encoding="utf-8"))
        det_out, gt_out = [], {}
        for rec in dets:
            key = dataset_key(set_name, rec["image"])
            boxes = [list(map(float, b[:4])) for b in rec["boxes"]]
            det_out.append({"image": key, "h": rec["h"], "w": rec["w"],
                            "det_ms": rec["det_ms"], "boxes": boxes})
            ann = json.loads((anns[set_name] / ann_name(set_name, key))
                             .read_text(encoding="utf-8"))
            gt_out[key] = [
                {"dict_name": b["dict_name"], "marker_id": int(b["marker_id"]),
                 "corners": b["corners"]}
                for b in ann["boxes"]
                if b.get("dict_name") in DICT_NAMES and b.get("corners")]
        (out / "dets" / f"{set_name}.json").write_text(
            json.dumps(det_out), encoding="utf-8")
        (out / "gt" / f"{set_name}.json").write_text(
            json.dumps(gt_out), encoding="utf-8")
        counts[set_name] = (len(det_out), sum(len(v) for v in gt_out.values()))
        print(set_name, "imgs", counts[set_name][0],
              "gt", counts[set_name][1])
    shutil.copyfile(args.decoder, out / "decoder" / "md64_dict.onnx")
    shutil.copyfile(args.detector, out / "detector" / "yunet_aruco_v62_mixreal3.onnx")
    (out / "ASSETS.md").write_text(
        "# Evaluation assets\n\n"
        "- `dets/*.json`: frozen detector boxes from `opt_Aruco/final_e2e`; "
        "images identified by dataset-relative keys. Project-owned, Apache-2.0.\n"
        "- `gt/*.json`: ground-truth corners filtered to the 17 md64 dictionaries. "
        "Derived and filtered from the upstream annotations of FA, G+ArUco and "
        "Liu4K (see Attribution); redistributed under their CC-BY-4.0 terms, not "
        "project-owned Apache-2.0.\n"
        "- `decoder/md64_dict.onnx`: project-owned md64 decoder weights, "
        "Apache-2.0.\n"
        "- `detector/yunet_aruco_v62_mixreal3.onnx`: project-owned detector, "
        "included for provenance; evaluation uses the frozen dets and does not "
        "rerun detection.\n\n"
        "Dataset images are CC-BY-4.0 and are not redistributed here. "
        "Set roots in `configs/datasets.yaml`.\n"
        "\n"
        "## Attribution\n\n"
        "Corner annotations, CC-BY-4.0 "
        "(https://creativecommons.org/licenses/by/4.0/):\n"
        "- FA: FlyingArUco v2 Dataset, Zenodo 10.5281/zenodo.14053985, "
        "Berral-Soler, Muñoz-Salinas, Medina-Carnicer, Marín-Jiménez.\n"
        "- G+ArUco: Zenodo 10.5281/zenodo.21027919, Romero-Ramírez, "
        "Muñoz-Salinas, Garrido-Jurado.\n"
        "- Liu4K (aruco_nano): Zenodo 10.5281/zenodo.18667018, Muñoz-Salinas.\n\n"
        "`gt/*.json` holds derived, dictionary-filtered copies of those "
        "annotations; the upstream CC-BY-4.0 terms and the attribution above "
        "apply to it.\n"
        "\n"
        "## Format\n\n"
        "- Image keys are relative to the set root (`441.jpg`; G+HO keeps the "
        "sequence prefix, `seq_00/00/0001.jpg`), so no absolute path is stored.\n"
        "- `dets` record: `{image, h, w, det_ms, boxes}` with `boxes` as "
        "`[x1, y1, x2, y2]` in pixels.\n"
        "- `gt` record: `{key: [{dict_name, marker_id, corners}]}` with "
        "`corners` as four `[x, y]` pixels in dataset order.\n"
        "\n"
        "## Frozen contents\n\n"
        "| set | images | GT markers |\n"
        "| --- | --- | --- |\n"
        f"| fa | {counts['fa'][0]} | {counts['fa'][1]} |\n"
        f"| gplus_ho | {counts['gplus_ho'][0]} | {counts['gplus_ho'][1]} |\n"
        f"| liu4k | {counts['liu4k'][0]} | {counts['liu4k'][1]} |\n",
        encoding="utf-8")
    print("assets written to", out)


if __name__ == "__main__":
    main()
