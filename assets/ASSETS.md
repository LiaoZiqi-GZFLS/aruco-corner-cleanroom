# Evaluation assets

- `dets/*.json`: frozen detector boxes from `opt_Aruco/final_e2e`; images identified by dataset-relative keys.
- `gt/*.json`: ground-truth corners filtered to the 17 md64 dictionaries.
- `decoder/md64_dict.onnx`: project-owned md64 decoder weights.
- `detector/yunet_aruco_v62_mixreal3.onnx`: project-owned detector, included for provenance; evaluation uses the frozen dets and does not rerun detection.

Datasets are CC-BY-4.0 and are not redistributed here. Set roots in `configs/datasets.yaml`.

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
