## E1: 64px baseline (2026-12-07)

| set | hit | extra/img | corner_ms | total_ms |
|---|---:|---:|---:|---:|
| fa | 0.797 | 0.99 | 21.4 | 39.0 |
| gplus_ho | 1.000 | 1.00 | 12.8 | 30.7 |
| liu4k | 0.869 | 3.28 | 50.3 | 249.4 |

Reference: .904 / 1.000 / .835; corner_ms 8.6 / 7.1 / 14.9.

Gate (all hits >= reference, extra <= 0.6/0.99/2.08): **FAIL** — FA hit is 0.107 short,
and extra/img is over the cap on all three sets (0.99 / 1.00 / 3.28). G+HO hit matches
the reference and Liu4K clears it by 0.034; G+HO's 1.00 extra is an annotation floor, not
a corner-model error (see attribution).

Setup: `runs/cr64_64` trained 30 epochs (24 min) on `reg64/{train,valid}`, input 64,
min-max, focal + offset-weight 2, AdamW 1e-3, cosine, batch 64, workers 4. Model
selection used the `reg_luma_bc` valid split only. Best epoch 27, valid median
per-corner error 0.00729 normalized (0.47 px at 64 px); final epoch 30 is 0.00736, so
valid had plateaued and the 30-epoch run was kept rather than stopped early.
Weights `weights/cr64_64.onnx` (1132.9 KiB = 1,160,100 B, opset 17, 1x3x64x64, dynamic
batch).

Attribution (measured, not selected on):

- Peak rate: 517/532 (97.2%), 300/300 (100%), 1215/1402 (86.7%) detection boxes yield
  all four gated peaks. `corner_valid_rate` is 1.0 on every set, but it only counts the
  fraction of images with at least one quad, not per-box validity, so it is not evidence
  of a healthy corner stage; the evidence is `n_gt` equals `n_gt_all` (502/200/950), i.e.
  no image lost markers to a dead stage. The per-box figure to read is the 86.7% on
  Liu4K, which is where the corner stage actually loses boxes.
- Corners are accurate: on decoded predictions whose id is in the image GT, the median
  mean-corner distance is 0.3 / 0.6 / 1.4 px (p90 0.6 / 0.9 / 4.5). 1 / 0 / 13 of them
  exceed the 10 px tolerance.
- The Liu4K shortfall is not mostly corner placement. Its 124 misses decompose as 71
  wrong-id rows sitting on a GT marker (decode), 11 quads on the marker that the decoder
  rejected, 27 markers with a detection box but no corner quad (corner-stage peak
  failure, the 86.7% above) and 15 with no detection box at all. That is ~57% id
  decoding and ~22% corner placement/stage, consistent with the 86.7% peak bullet rather
  than contradicting it.
- FA is genuinely decode-dominated: of its 102 misses, 76 are wrong-id rows on a GT
  marker (median 0.3 px) and 17 are quads the decoder rejected, against 3 corner-stage
  failures and 6 detection misses, i.e. ~90% decode-side. Liu4K shares that decode
  failure (313 wrong-id rows) but also loses 27 boxes at the corner stage, which is why
  its loss is mixed rather than decode-only.
- G+HO's 100 wrong-id rows all decode exactly (score 0.00) at 6x6 and sit 107 px from any
  GT marker: they are a real but unannotated third marker in the scene. 1.00 extra/img is
  therefore an annotation floor that no corner model can beat, and the 0.99 cap is
  unreachable on these dets.
- Wrong ids are cross-dictionary matches from a wrong marker size, not aliasing inside
  MIP_36h12. All FA and Liu4K GT is `DICT_ARUCO_MIP_36H12` (6x6, 250 codes); 96/98 FA and
  312/313 Liu4K wrong-id rows decode at size 4 or 5, with 1-3 bit errors at those sizes
  (scores 1/16-2/16 at 4x4, 2/25-3/25 at 5x5), i.e. a near-match against a code of another
  size. MIP_36h12 has a minimum Hamming distance of 12, so a 1-2 bit alias within that
  dictionary is impossible. The mechanism is in `cpp/decode_bench.cpp:160-176`: the md64
  size head is sorted over the four sizes (4/5/6/7) but only the top three are searched,
  so when 6x6 is ranked fourth the correct `DICT_ARUCO_MIP_36H12` codebook is never tested
  and a 4x4/5x5 code wins at 1-2 bits. The lever is size selection (search all four
  sizes, or fall back when the winner is a 1-2 bit match in a size no GT marker uses),
  not dictionary reconciliation or a reference-config difference.
- GT-quad oracle: decoding the GT corners themselves with the shared `md64_dict.onnx`
  (`--hthr 0.15`) caps hit at 0.867 / 1.000 / 0.925 with extra 0.60 / 0.00 / 0.63. That
  oracle runs the same top-3 size head, so 0.867 is a size-head ceiling, not evidence
  that the 0.904 reference is unreproducible. The oracle gap (0.797 vs 0.867 FA, 0.869 vs
  0.925 Liu4K) is also a joint corner + decode + detection ceiling, since GT quads
  replace the detection boxes as well as the corner stage; it is not corner-side headroom
  alone.
- Latency: the reference is a Python/TF corner stage; these python numbers are ORT CPU
  per image (21.4 / 12.8 / 50.3 ms). A spot check of the same ONNX through `cv::dnn`
  (`--backend cpp`, gplus_ho) gives identical counting (hit 1.000, extra 1.00) at
  corner_ms 3.3 ms, so the Python gap is ORT overhead rather than model cost; the C++
  path is measured for real in T12.
