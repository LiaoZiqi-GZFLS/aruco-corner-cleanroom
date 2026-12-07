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
  dictionary is impossible. The mechanism is the cross-size score in
  `cpp/decode_bench.cpp:168-178`: `hamming / s^2` is minimised over the searched sizes
  with no per-size calibration, and the 4x4 codebook is dense — 5600 rotated codes cover
  ~77% of the 2^16 bit patterns within 1 bit and effectively all of them within 2 bits —
  so a wrong 4x4 code at 1 bit (0.0625) beats the correct 6x6 code whenever the 6x6
  sampling is 3-4 bits off (0.083-0.111), while the 6600-code 6x6 codebook has no such
  floor on 2^36 patterns. Truncating the size-head search to three (E1.5 below) turns out
  to *mask* this rather than cause it: widening the search to all four sizes loses
  correct 6x6 ids to 4x4 near-matches. The lever is per-size calibration of the score,
  not search width, dictionary reconciliation or a reference-config difference.
- GT-quad oracle: decoding the GT corners themselves with the shared `md64_dict.onnx`
  (`--hthr 0.15`, `tools/gt_oracle_tsv.py`) caps hit at 0.867 / 1.000 / 0.925 with extra
  0.60 / 0.00 / 0.63. Of FA's 60 oracle extras 47 decode at 4x4 and 13 at 5x5 (7 more GT
  markers yield no row), so that cap is the same cross-size score defect rather than corner
  placement, and searching all four sizes lowers it to 0.819 instead of raising it (E1.5).
  The oracle gap (0.797 vs 0.867 FA, 0.869 vs 0.925 Liu4K) is also a joint corner + decode
  + detection ceiling, since GT quads replace the detection boxes as well as the corner
  stage; it is not corner-side headroom alone.
- Latency: the reference is a Python/TF corner stage; these python numbers are ORT CPU
  per image (21.4 / 12.8 / 50.3 ms). A spot check of the same ONNX through `cv::dnn`
  (`--backend cpp`, gplus_ho) gives identical counting (hit 1.000, extra 1.00) at
  corner_ms 3.3 ms, so the Python gap is ORT overhead rather than model cost; the C++
  path is measured for real in T12.

## E1.5: decoder search width, top-3 vs top-4 (2026-12-07)

Hypothesis under test: `cpp/decode_bench.cpp` sorts the four size-head logits (4/5/6/7)
but searched only the top three, so a 6x6 marker whose size head ranks 6x6 fourth could
never reach the `DICT_ARUCO_MIP_36h12` codebook and a 4x4/5x5 near-match won instead.
Widening the search to all four sizes (`--topk 4`) was expected to turn wrong ids into
hits. Only the decoder width changes: `weights/cr64_64.onnx` is unchanged (no corner
retraining) and both arms run on the frozen assets, top-3 and top-4 reported side by side.

| set | E1 hit top-3 | E1 hit top-4 | E1 extra top-3 | E1 extra top-4 | oracle hit top-3 | oracle hit top-4 | oracle extra top-3 | oracle extra top-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fa | 0.797 | 0.743 | 0.99 | 1.44 | 0.867 | 0.819 | 0.60 | 0.91 |
| gplus_ho | 1.000 | 1.000 | 1.00 | 1.00 | 1.000 | 1.000 | 0.00 | 0.00 |
| liu4k | 0.869 | 0.842 | 3.28 | 4.15 | 0.925 | 0.900 | 0.63 | 0.95 |

Reference: .904 / 1.000 / .835. Decision gate: adopt top-4 only if it improves E1 on at
least two sets without losing another *and* raises the FA oracle toward/above .904.
Top-4 improves nothing: FA -0.054, Liu4K -0.027, G+HO flat, extras up everywhere, and the
FA oracle falls from .867 to .819. **Top-3 is kept**; the hypothesis is refuted.

Why it loses (measured, not selected on). The two arms share the corner quads exactly
(517 / 300 / 1215 rows, columns `image` and the four `x y` pairs identical when E1 is
re-run with `--topk 4`), so every difference is decoder-only. Decoded-size counts per arm
(rows = `hit`/`extra`, from `pred.tsv` joined with the GT by the same `quad_dist`
matching):

| set | arm | 4x4 | 5x5 | 6x6 | 7x7 |
|---|---|---:|---:|---:|---:|
| fa | E1 top-3 | 73 extra | 24 extra | 400 hit / 2 extra | - |
| fa | E1 top-4 | 135 extra | 9 extra | 373 hit | - |
| liu4k | E1 top-3 | 299 extra | 20 extra | 826 hit / 9 extra | - |
| liu4k | E1 top-4 | 399 extra | 7 extra | 800 hit / 9 extra | - |
| fa | oracle top-3 | 47 extra | 13 extra | 435 hit | - |
| fa | oracle top-4 | 85 extra | 6 extra | 411 hit | - |
| liu4k | oracle top-3 | 58 extra | 4 extra | 879 hit / 1 extra | - |
| liu4k | oracle top-4 | 93 extra | 2 extra | 855 hit | - |

G+HO is identical in both arms (100 rows at each of 5x5 / 6x6 / 7x7, every one an extra by
the unannotated-third-marker floor of E1), so no size is displaced there.

The transition is not a pure 6x6 -> 4x4 relabel. The 5x5 bucket nearly empties (E1 24 -> 9
and 20 -> 7; oracle 13 -> 6 and 4 -> 2) and the number of emitted rows changes, because a
4x4 code can score under `hthr` for a quad that all three searched sizes rejected. Row
attribution uses image + rounded quad centroid as the row identity: the corner quads are
shared between arms and the centroid keys are unique within each arm, so no row is lost or
merged, and every top-3 row has a top-4 counterpart. Hits are attributed per row with the
same `quad_dist` rule, so the per-row hit counts can exceed the `score()` totals by the
handful of double-claims that function resolves greedily:

| arm | rows top-3 -> top-4 | 6x6 hit -> 4x4 extra | 5x5 extra -> 4x4 extra | 6x6 extra -> 4x4 extra | newly emitted 4x4 | extra -> hit |
|---|---:|---:|---:|---:|---:|---:|
| E1 fa | 499 -> 517 | 27 | 15 | 2 | 18 | 0 |
| E1 liu4k | 1154 -> 1215 | 26 | 13 | 0 | 61 | 0 |
| oracle fa | 495 -> 502 | 24 | 7 | 0 | 7 | 0 |
| oracle liu4k | 942 -> 950 | 24 | 2 | 1 | 8 | 0 |

The 4x4 growth is the sum of those columns: FA E1 73 -> 135 is 27 + 15 + 2 + 18 = 62,
Liu4K 299 -> 399 is 26 + 13 + 61 = 100, oracle FA 47 -> 85 is 24 + 7 + 7 = 38, oracle
Liu4K 58 -> 93 is 24 + 2 + 1 + 8 = 35, with no row dropped and no wrong id promoted to a
hit. "Newly emitted" means the quad scored >= 0.15 (hthr) for every searched size under
top-3 but a 4x4 code at <= 2 bits (2/16 = 0.125) pulls it under the threshold under
top-4; those rows are extras, which is why the extra rate rises without the hit rate
falling by the same amount. For the FA oracle the seven new rows are exactly the seven GT
markers that produced no row at all under top-3.

The claim that the size head had already ranked 6x6 inside the searched top-3 and 6x6 won
holds only for the hit -> extra rows: E1 FA 27 and Liu4K 26, oracle FA 24 and Liu4K 24.
Those are the markers that had already decoded correctly at 6x6, and the fourth-ranked
4x4 displaced them - e.g. FA oracle rows scoring 0.083 / 0.111 / 0.139 at 6x6 (3-5 of 36
bits) lose to a 4x4 code at 1 bit (0.0625), at 2 bits (0.125) or at an exact 0.0. The
5x5 -> 4x4 rows and the newly emitted rows do not support that statement: there the 6x6
never won, either a 5x5 candidate did (and lost on score) or nothing decoded. So the size
head is refuted exactly where it was blamed - the correct 6x6 ids top-4 loses - while the
remaining 4x4 rows are the same cross-size floor reaching quads top-3 rejected outright.
That floor is expected: the score `hamming / s^2` is not comparable across sizes because
5600 rotated 4x4 codes cover ~77% of the 2^16 bit patterns within 1 bit (all within 2
bits), while 6600 6x6 codes sit on 2^36 patterns with essentially no 2-bit neighbourhood.
Top-4 exposes every marker to that floor.

The FA oracle cap is thus not a search-width artefact. With perfect corners the decoder
still misses 67 of 502 FA markers (the 0.867 cap), and the 60 extra rows among them all
decode at 4x4 (47) or 5x5 (13), so the 0.904 reference is unreachable by corner work and
by search width alike; a per-size calibrated score (or a size prior) is the remaining
decoder lead, and it was not tuned here because the same assets would be both tuned and
reported.

Decode cost of the wider search, measured on the identical `runs/e1/*/corners.tsv`:
median 3.44 -> 3.61 ms (FA, +5%) and 9.06 -> 10.16 ms (Liu4K, +12%), i.e. the extra
codebook scan, not a free option even if it had helped.

Commands (assets, model and `configs/datasets.yaml` unchanged):

```
cmake --build cpp/build --config Release --target decode_bench
python -m cr64.evaluate --set S --onnx weights/cr64_64.onnx --backend python \
    --out runs/e1_topk4/S --decoder-topk 4
python tools/gt_oracle_tsv.py --set S --out runs/oracle/S.tsv
python -m cr64.evaluate --set S --out runs/oracle_topk3/S --corners-tsv runs/oracle/S.tsv
python -m cr64.evaluate --set S --out runs/oracle_topk4/S --corners-tsv runs/oracle/S.tsv \
    --decoder-topk 4
```

`--topk 3` reproduces `runs/e1/*/pred.tsv` byte for byte, and the oracle tool reproduces
the 0.867 / 1.000 / 0.925 oracle of E1 exactly, so both arms are measured through the same
plumbing that produced E1.
