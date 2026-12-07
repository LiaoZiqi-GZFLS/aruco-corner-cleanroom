## E1: 64px baseline (2026-12-07)

| set | hit | extra/img | corner_ms | total_ms |
|---|---:|---:|---:|---:|
| fa | 0.797 | 0.99 | 21.4 | 39.0 |
| gplus_ho | 1.000 | 1.00 | 12.8 | 30.7 |
| liu4k | 0.869 | 3.28 | 50.3 | 249.4 |

Reference: .904 / 1.000 / .835; corner_ms 8.6 / 7.1 / 14.9.

Gate (all hits >= reference, extra <= 0.6/0.99/2.08): **FAIL** — FA hit is 0.107 short,
and extra/img is over the cap on all three sets (0.99 / 1.00 / 3.28). G+HO hit matches
the reference and Liu4K clears it by 0.034.

Setup: `runs/cr64_64` trained 30 epochs (24 min) on `reg64/{train,valid}`, input 64,
min-max, focal + offset-weight 2, AdamW 1e-3, cosine, batch 64, workers 4. Model
selection used the `reg_luma_bc` valid split only. Best epoch 27, valid median
per-corner error 0.00729 normalized (0.47 px at 64 px); final epoch 30 is 0.00736, so
valid had plateaued and the 30-epoch run was kept rather than stopped early.
Weights `weights/cr64_64.onnx` (1133 KB, opset 17, 1x3x64x64, dynamic batch).

Attribution (measured, not selected on):

- Peak rate: 517/532 (97.2%), 300/300 (100%), 1215/1402 (86.7%) detection boxes yield
  all four gated peaks; `corner_valid_rate` is 1.0 on every set, and `n_gt` equals
  `n_gt_all` (502/200/950), so no set is diluted by missing images or a dead corner
  stage.
- Corners are accurate: on decoded predictions whose id is in the image GT, the median
  mean-corner distance is 0.3 / 0.6 / 1.4 px (p90 0.6 / 0.9 / 4.5). 1 / 0 / 13 of them
  exceed the 10 px tolerance.
- The FA and Liu4K shortfall is id decoding, not corner placement: 98 FA and 313 Liu4K
  decoded markers return an id absent from the image GT, and 76 / 70 of those sit within
  a few pixels of a real GT marker (median 0.3 px on FA). G+HO's 100 wrong-id rows are
  107 px from any GT: those are frozen-detector false positives, and they are exactly the
  1.00 extra/img.
- GT-quad oracle: decoding the GT corners themselves with the shared `md64_dict.onnx`
  (`--hthr 0.15`) caps hit at 0.867 / 1.000 / 0.925 with extra 0.60 / 0.00 / 0.63. The
  FA ceiling is below the 0.904 reference, so E1's FA gap cannot be closed by corner
  accuracy alone; decode-side work is required.
- Latency: the reference is a Python/TF corner stage; these python numbers are ORT CPU
  per image (21.4 / 12.8 / 50.3 ms). A spot check of the same ONNX through `cv::dnn`
  (`--backend cpp`, gplus_ho) gives identical counting (hit 1.000, extra 1.00) at
  corner_ms 3.3 ms, so the Python gap is ORT overhead rather than model cost; the C++
  path is measured for real in T12.
