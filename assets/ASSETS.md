# Evaluation assets

- `dets/*.json`: frozen detector boxes from `opt_Aruco/final_e2e`; images identified by dataset-relative keys. Project-owned, Apache-2.0.
- `gt/*.json`: ground-truth corners filtered to the 17 md64 dictionaries. Derived and filtered from the upstream annotations of FA, G+ArUco and Liu4K (see Attribution); redistributed under their CC-BY-4.0 terms, not project-owned Apache-2.0.
- `decoder/md64_dict.onnx`: project-owned md64 decoder weights, Apache-2.0.
- `detector/yunet_aruco_v62_mixreal3.onnx`: project-owned detector, included for provenance; evaluation uses the frozen dets and does not rerun detection.

Dataset images are CC-BY-4.0 and are not redistributed here. Set roots in `configs/datasets.yaml`.

## Attribution

Corner annotations, CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/):
- FA: FlyingArUco v2 Dataset, Zenodo 10.5281/zenodo.14053985, Berral-Soler, Muñoz-Salinas, Medina-Carnicer, Marín-Jiménez.
- G+ArUco: Zenodo 10.5281/zenodo.21027919, Romero-Ramírez, Muñoz-Salinas, Garrido-Jurado.
- Liu4K (aruco_nano): Zenodo 10.5281/zenodo.18667018, Muñoz-Salinas.

`gt/*.json` holds derived, dictionary-filtered copies of those annotations; the upstream CC-BY-4.0 terms and the attribution above apply to it.

## Format

- Image keys are relative to the set root (`441.jpg`; G+HO keeps the sequence prefix, `seq_00/00/0001.jpg`), so no absolute path is stored.
- `dets` record: `{image, h, w, det_ms, boxes}` with `boxes` as `[x1, y1, x2, y2]` in pixels.
- `gt` record: `{key: [{dict_name, marker_id, corners}]}` with `corners` as four `[x, y]` pixels in dataset order.

## Frozen contents

| set | images | GT markers |
| --- | --- | --- |
| fa | 100 | 502 |
| gplus_ho | 100 | 200 |
| liu4k | 100 | 950 |
