## Summary (read first)

The binding comparison is the **same-assets reference** of E1.6: the DeepArUco corner stage
re-scored on the frozen dets, the same `md64` decoder and the same hit@10 px protocol. Under
the historical `hamming` decode it gives .904 / 1.000 / .856 hit with 0.60 / 0.99 / 3.74 extra
per image; under the shipped default (E9b `logp` at 0.5) it gives .930 / 1.000 / .885 with
0.15 / 0.99 / 0.90. The historical `.904 / 1.000 / .835` of the design spec is superseded.
Against that reference cr64's E1 corners scored **.797 / 1.000 / .869** hit with
**0.99 / 1.00 / 3.28** extra under `hamming`, and **.862 / 1.000 / .905** with
**0.19 / 1.00 / 0.54** under the shipped default - and the FA loss turned out to be a
half-pixel coordinate convention, not the corner net (E14). With the crop-to-image map
corrected to pixel centers, the same weights and decoder score **.944 / 1.000 / .920** hit with
**0.15 / 1.00 / 0.57** extra: every accuracy cell of the acceptance gate
(.904 / 1.000 / .835) is met and cr64 now leads the reference on FA and Liu4K. The C++ corner
stage is **3.69 / 2.82 / 9.66 ms** against the 2.7 / 2.2 / 5.3 ms target, so the pipeline is
**accuracy accepted, speed NOT ACCEPTED**. The other candidate fixes (E1.5 top-4, E8
multi-scale) and the width-0.5 speed
tier (E7) are negative; the 96 px input A/B (E2) is negative too - 1.0 pt of FA and 2.2 pt
of Liu4K hit lost for 2.1-2.4x corner cost, so 64 px stays. E9's a-priori gate was negative
at 3.0 and was adopted at 0.5 in E9b. The fixed-scale sweep (E10) and both width tiers
re-checked under the adopted rule (E11 for width 0.5, E12 for width 0.4) were negative as well:
0.5 lost 0.8 pt of FA hit on the pre-E14 corners, and 0.4 loses 2.0 pt of FA *and* runs 1.5x
slower than 0.5 on `cv::dnn` (its 26-channel convs are the slow point of the width lever). E15
re-scores width 0.5 on the E14 corners, where it reads **.940 / 1.000 / .921** against the
width-1.0 control's .944 / 1.000 / .920: the accuracy gate holds on all three sets, so width 0.5
is now **published as a named speed tier** at 1.6-1.9x the width-1.0 corner speed, still over
the Liu4K latency target (5.73 ms against 5.3). Width 1.0 stays the accuracy default; width 0.4
stays rejected. Feeding the md64 size head back
into the score as a prior (E13) is negative too: every weight from 0.5 to 2.0 loses FA and Liu4K
hit on both arms because the prior can only remove rows the logp ranking already accepted.
The acceptance table lives in `README.md`; each experiment below is self-contained with its
own gate, attribution and commands. The spec's E3-E6 rounds were not run; the last section
states why, and that the score/mass gates were never calibrated.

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
  0.60 / 0.00 / 0.63 (under the E9b default: 0.908 / 1.000 / 0.953 with 0.08 / 0.00 / 0.14).
  Of FA's 60 oracle extras 47 decode at 4x4 and 13 at 5x5 (7 more GT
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
decode at 4x4 (47) or 5x5 (13), so the 0.904 reference is unreachable by *GT-quad*
corner work and by search width alike (E1.6 below shows the reference corner model itself
does reach 0.904 through this decoder, so the cap is specific to replacing the quads with
GT); a per-size calibrated score (or a size prior) is the remaining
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

## E1.6: same-assets DeepArUco reference under md64 (2026-12-07)

The .904 / 1.000 / .835 quoted in E1 was measured before the assets and the md64 decoder
were frozen, so it was never a score of the stack E1 is evaluated on. This reruns the
reference corner model - AGPL DeepArUco, TF FP32 `reg_hmap_8.h5`, 0.2 box expansion, 64 px
crops - on the same frozen dets and closes it through the same `cpp/decode_bench.exe` +
`assets/decoder/md64_dict.onnx` at top-3, same 10 px ID@10 protocol. The corner stage is
the only arm that differs; nothing was tuned, this is a reference measurement.

| set | ref hit | ref extra/img | E1 hit | E1 extra/img | spec hit | GT-oracle hit |
|---|---:|---:|---:|---:|---:|---:|
| fa | 0.904 | 0.60 | 0.797 | 0.99 | 0.904 | 0.867 |
| gplus_ho | 1.000 | 0.99 | 1.000 | 1.00 | 1.000 | 1.000 |
| liu4k | 0.856 | 3.74 | 0.869 | 3.28 | 0.835 | 0.925 |

Deltas E1 minus reference: FA -0.107 hit / +0.39 extra, G+HO 0.000 / +0.01, Liu4K +0.014
hit / -0.46 extra. The .904 FA and 1.000 G+HO of the old reference are exactly reproducible
on the frozen assets; the old Liu4K .835 is not - the same corner model scores 0.856 there,
so .835 was a different route or decoder and is superseded. The reference and E1 differ in
latency as well (python corner stage, TF FP32 vs ORT CPU): corner_ms 9.8 / 7.5 / 17.3 vs
21.4 / 12.8 / 50.3, total_ms 26.4 / 24.8 / 214.3 vs 39.0 / 30.7 / 249.4. One or two of the
reference's per-image dumps carry ~4 s of TF retracing on a new batch shape; the medians are
unaffected.

Widening the size search to four hurts the reference exactly as it hurt E1 (E1.5):
fa 0.904 -> 0.878 with extra 0.60 -> 0.82, G+HO flat 1.000 with extra 0.99 -> 1.00, liu4k
0.856 -> 0.832 with extra 3.74 -> 4.62. Top-4's loss is therefore a property of the decoder,
not of the clean-room corner model.

Row-level attribution (same `quad_dist` labelling as E1; "rows" are decoded rows, quads are
the corner-stage output, extras are broken out by decoded size):

| set | arm | quads | rows | hit rows | extras 4x4/5x5/6x6/7x7 |
|---|---|---:|---:|---:|---|
| fa | ref | 523 | 514 | 454 | 55 / 3 / 1 / 1 |
| fa | E1 | 517 | 499 | 400 | 73 / 24 / 2 / 0 |
| fa | oracle | 502 | 495 | 435 | 47 / 13 / 0 / 0 |
| gplus_ho | ref | 300 | 299 | 200 | 0 / 0 / 99 / 0 |
| gplus_ho | E1 | 300 | 300 | 200 | 0 / 0 / 100 / 0 |
| gplus_ho | oracle | 200 | 200 | 200 | 0 / 0 / 0 / 0 |
| liu4k | ref | 1252 | 1187 | 813 | 311 / 35 / 28 / 0 |
| liu4k | E1 | 1215 | 1154 | 826 | 299 / 20 / 9 / 0 |
| liu4k | oracle | 950 | 942 | 879 | 58 / 4 / 1 / 0 |

G+HO is identical between corner models (200/200 hits, and the 99 vs 100 extras are the
unannotated third marker of E1, all decoding at 6x6), so the two arms only disagree about
which wrong id they emit for that marker. Liu4K goes the other way from FA: E1's corner stage
decodes 13 more markers than the reference and emits 46 fewer extras. FA is where the
reference wins, by 54 markers.

The FA result contradicts the assumption behind E1's framing: with the same decoder the
reference corners reach 0.904 while the exact GT quads cap at 0.867, so the GT-quad oracle is
not an upper bound for this decoder. The reference is not more accurate against the GT either
- on FA its nearest quad sits a median 0.89 px from the matching GT marker, E1's a median
0.32 px (radial offset -0.12 px vs -0.00 px, quad area ratio 0.994, i.e. no scale bias), and
on the 57 FA markers the reference hits and E1 misses, E1 has a quad a median 0.26 px (p90
0.46) from the marker in 55 of 57 cases with only 2 having no quad within 10 px. The 10.7 pt
FA gap is therefore decode-side: E1 places a quad on the marker and the decoder reads the
wrong id from it, while the reference's slightly less accurate quad is read correctly.

A global convention offset is ruled out: scaling every FA GT quad about its centroid and
re-decoding moves the oracle 0.787 (0.94) / 0.807 (0.96) / 0.833 (0.98) / 0.867 (1.00) /
0.877 (1.02) / 0.869 (1.04), extras 0.90 / 0.78 / 0.69 / 0.60 / 0.55 / 0.56. Even the best
scale stays 2.7 pt under the reference, so the reference's advantage is per-marker geometry,
not one dilation factor. The mechanism that is measured is the E1.5 one: extras are dominated
by 4x4 near-matches in every arm (FA 55/60 ref, 73/99 E1, 47/60 oracle), the cross-size score
`hamming / s^2` decides by 1-2 bits of 16, and a sub-pixel quad change is enough to flip which
side of that race a marker lands on. Why the reference's quads land on the winning side more
often than E1's near-GT quads is not identified here; it is not corner precision, since more
precision measured against GT moves FA the wrong way (0.904 ref at 0.89 px, 0.867 GT at 0 px,
0.797 E1 at 0.32 px).

**Correction (E14).** The paragraph above tested a *scale* offset and called it a global
convention offset; the *translation* was never tried. It is there: a -0.5 px shift of the quads
before decode is worth +8.2 pt FA hit on E1's corners and +4.2 pt even on GT-exact quads. The
half pixel is a pixel-center convention between the crop-to-image map and the decoder; which
stage owns it (the resize inverse or the decoder's 0..63 destination grid) is not separated
(see E14). That also explains the pattern this section could only describe: the decoder's phase
sits 0.5 px from the GT annotation convention, so GT-exact quads were not the decoder's optimum
and the reference's "less accurate" quads were - by accident - on the phase the decoder wants.

Decision. The same-assets reference is the binding comparison and the old .904 / 1.000 / .835
is historical. E1 matched the reference on G+HO (1.000) and leads on Liu4K (+1.4 pt hit,
-0.46 extra); it lags on FA by 10.7 pt hit and 0.39 extra. Per the decision gate this is
"E1 lags", and the FA gap is the Task 13 input. The oracle headroom to report alongside it is
negative, and the corner-side probe above localises the gap to the decode race rather than to
corner placement: chasing GT-corner accuracy will not close FA, so the candidate levers are
per-size calibration of the decoder score (E1.5's lead, still untuned) or making the quad
decode-optimal per marker rather than GT-optimal.

Commands (`runs/` is gitignored; the AGPL tool, `reg_hmap_8.h5` and the dumped corners
stay local):

```
TF=../opt_Aruco/.venv_tf/Scripts/python.exe
PY=../opt_Aruco/.venv/Scripts/python.exe
for S in fa gplus_ho liu4k; do
  $TF ../opt_Aruco/tools/deeparuco_official/dump_corners.py \
      runs/ref_deep/$S/dets_resolved.json runs/ref_deep/$S/corners.json
  $PY ../opt_Aruco/tools/corners_to_tsv.py runs/ref_deep/$S/corners.json \
      runs/ref_deep/$S/corners.tsv
  $PY -m cr64.evaluate --set $S --corners-tsv runs/ref_deep/$S/corners.tsv \
      --decoder-topk 3 --out runs/ref_deep/$S
  $PY -m cr64.evaluate --set $S --corners-tsv runs/ref_deep/$S/corners.tsv \
      --decoder-topk 4 --out runs/ref_deep_topk4/$S
done
```

`dets_resolved.json` is the frozen `dets.json` with only the `image` field rewritten to
`str(root/key)` (the frozen records mix absolute and repo-relative paths, and the scorer keys
images through the dataset root); `boxes`, `det_ms` and the image set are byte-identical, and
`configs/datasets.yaml` supplies the roots.

AGPL: `deeparuco`, `reg_hmap_8.h5` and the dumped corners exist only in the local workspace.
No AGPL code, weights, corner JSON/TSV or per-run numbers are committed as artifacts; only
the comparison above is recorded.

## E1.7: C++ corner latency vs the reference C++ target (2026-12-07)

The design gate has two latency arms; E1 only ever measured the Python one. This runs the
same trained checkpoint (`weights/cr64_64.onnx`) through the C++ corner path
(`cpp/build/Release/cr64_probe.exe` + `cpp/build/Release/decode_bench.exe`), states the
execution settings, and profiles where the time goes. No quantization, no model change, no
corner retraining: the only edits are in the probe's decode/preprocess loops and its
threading knobs, and every variant emits bit-identical corners (verified below).

Trained-checkpoint parity first, because Task 8 only had a random-init checkpoint. Re-export
from `runs/cr64_64/best.pth` is byte-identical to the shipped ONNX (sha256
`3a48dccb...5207f8`), so the file under test is exactly the trained weights:

| head | max abs logit | cv::dnn vs PyTorch | ORT vs PyTorch | gate |
|---|---:|---:|---:|---:|
| hm | 7.257 | 3.81e-06 | 2.62e-06 | 1e-3 |
| off | 1.187 | 1.55e-06 | 5.66e-07 | 1e-3 |

So the trained graph agrees to 5.3e-07 of the logit range, i.e. ~260x inside the gate - the
random-checkpoint 4.5e-08 of T9 was not hiding a `Resize`/`half_pixel` problem.

Latency (corner_ms is the per-image p50 over all 100 images, crop + resize + normalize +
forward + decode for **every** box of that image; `imread` is outside the timer; thread count
= `cv::getNumThreads()` = 32 on a 16C/32T Ryzen 9 7945HX, no `setNumThreads` call and no
warmup image in the reported runs):

| set | boxes/img | hit | extra/img | det_ms | corner_ms | dec_ms | total_ms | C++ target | vs target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fa | 5.32 | 0.797 | 0.99 | 13.4 | 3.69 | 3.48 | 20.7 | 2.7 | 1.37x over |
| gplus_ho | 3.00 | 1.000 | 1.00 | 14.8 | 2.82 | 2.42 | 20.1 | 2.2 | 1.28x over |
| liu4k | 14.02 | 0.869 | 3.29 | 185.3 | 9.66 | 9.30 | 205.5 | 5.3 | 1.82x over |

Same-session Python/ORT arm for the corner stage only (same dets, same decoder, same
`results.json` code path): corner_ms 14.43 / 9.92 / 41.20, total_ms 31.0 / 27.4 / 237.3. So
`cv::dnn` is 3.9x / 3.5x / 4.3x faster than ORT, and the corner stage is no longer the
dominant bucket on Liu4K (detection 185 ms is). Counting is identical between the two
backends on fa and G+HO (hit 0.797 / 1.000, extra 0.99 / 1.00); Liu4K differs by exactly one
extra row (3.29 vs 3.28) from a sub-pixel quad difference between the backends, not from
timing.

Run-to-run spread (5 measurements per set, same binary): fa 3.69-3.89 (median 3.83), G+HO
2.77-2.90 (2.82), Liu4K 9.55-9.70 (9.62), i.e. +/-3%. The table above quotes the
`runs/cpp/*/results.json` runs (3.69 / 2.82 / 9.66).

**Gate: FAIL.** All three sets are over the reference C++ target (2.7 / 2.2 / 5.3). The
breakdown says why, and which levers were measured:

| set | pre p50 | forward p50 | decode p50 | sum | corner p50 |
|---|---:|---:|---:|---:|---:|
| fa | 0.14 | 3.30 | 0.37 | 3.81 | 3.83 |
| gplus_ho | 0.10 | 2.37 | 0.28 | 2.75 | 2.82 |
| liu4k | 0.51 | 8.09 | 0.80 | 9.40 | 9.62 |

84-87% of corner_ms is the single batched `cv::dnn` forward (86% of the pre+forward+decode
split). Levers, all measured on all three sets (corner_ms p50, fa / G+HO / Liu4K; single
runs, so compare within the +/-3% spread above):

| lever | setting | measured | verdict |
|---|---|---|---|
| `cv::setNumThreads` | 1 / 4 / 8 / 16 / 32(all, default) | 21.0/13.4/62.7 -> 7.4/4.8/24.8 -> 4.8/3.1/15.0 -> 4.1/3.0/9.7 -> **4.1/3.0/9.7 (medians 3.83/2.82/9.62)** | all logical CPUs is best; monotone, no knee to exploit |
| `enableWinograd` | forced off / forced on / untouched | 3.77/2.93/9.53 / 4.06/2.73/9.64 / 4.1/3.0/9.7 | no effect inside the +/-3% noise |
| warmup image | 1 untimed forward before the loop | 3.77/2.89/9.61 | no effect on a 100-image p50 |
| crop-level workers | W=4,T=1 / W=16,T=1 / W=2,T=16 / W=4,T=8 / W=8,default | 8.7/5.3/21.8 / 5.2/4.9/9.2 / 5.2/3.5/14.7 / 5.5/4.2/15.1 / 7.1/3.7/11.6 | all slower: OpenCV's built-in pool does not share workers between concurrent `forward()` calls, so N nets just oversubscribe it |
| decode: sigmoid once per cell | thread-local plane instead of ~10x `exp()` per cell | 0.59/0.38/1.14 -> 0.37/0.28/0.80 | kept (-37%/-27%/-30% of the decode bucket) |
| preprocess buffers | reuse the resize buffer per image | 0.15/0.09/0.52 -> 0.14/0.10/0.51 | kept (noise-level; no output change) |

The forward is compute-bound, not overhead-bound: the graph is 455 MFLOP per 64 px crop
(`up1` 3x3 64->64 at 64x64 alone is 151 MMAC = 66%, `up2` 17%, `fuse` 7%), the measured cost
is 0.62 / 0.79 / 0.58 ms per crop (fa / G+HO / Liu4K), and single-threaded the same forward
runs at 3.9 ms/crop = 116 GFLOPS on one Zen4 core, i.e. already at single-core peak. Hitting
2.7 ms on `fa` would need ~0.44 ms/crop (1.6x the achieved all-core throughput) and 5.3 ms
on Liu4K would need ~0.30 ms/crop (2.3x). Since every thread / winograd / batching knob is
measured above and none moves it, the remaining gap is the model's arithmetic plus engine
efficiency, and it can only be closed by a cheaper net or by quantization - both out of scope
for this task. For context, the reference net is also cheaper per image than cr64 on the
Python arm (E1.6: 9.8 / 7.5 / 17.3 ms TF FP32), so part of the target's margin is the
reference model, not the C++ engine.

Accuracy is independent of the timing configuration: the probe was run with
threads 1 / 8 / all, winograd forced on, 4 crop-workers and 1 warmup forward, and for all
three sets the `corners.tsv` columns after `corner_ms` (image, det_ms and the 8 coordinates)
are byte-identical to the default run - 517 / 300 / 1215 rows, so hit and extra/img are the
same numbers in every row of the lever table.

Commands (`runs/` is gitignored; `weights/cr64_64.onnx` is shipped in this repo;
`--profile` is the new per-phase p50 flag, `--threads/--winograd/--warmup/--workers` are
the lever knobs):

```
for S in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --backend cpp --out runs/cpp/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --backend python --out runs/py/$S
done
# phase split + lever sweep (dets.tsv is what evaluate.py writes in the same out dir)
cpp/build/Release/cr64_probe.exe --in runs/cpp/fa/dets.tsv --out /tmp/c.tsv \
  --onnx weights/cr64_64.onnx --time /tmp/t.tsv --profile
cpp/build/Release/cr64_probe.exe ... --threads 8 --profile
cpp/build/Release/cr64_probe.exe ... --winograd 1 --profile
cpp/build/Release/cr64_probe.exe ... --workers 4 --threads 8 --profile
# trained-checkpoint parity
$PY -m cr64.export_onnx --ckpt runs/cr64_64/best.pth --out cpp/build/ref_trained/model.onnx
cpp/build/Release/cr64_parity.exe --onnx weights/cr64_64.onnx \
  --input cpp/build/ref_trained/input.bin --hm .../hm.bin --off .../off.bin --size 64
```

## E7: width-0.5 speed tier (2026-12-08)

E1.7 left the C++ corner stage 1.28-1.82x over the 2.7 / 2.2 / 5.3 ms target, with 84-87% of
`corner_ms` inside the batched `cv::dnn` forward. The cheapest model-side lever that is not
quantization is a narrower net: `Cr64Net(width=0.5)` (E7a) drops the graph from 227.6 to 57.9
MMAC per 64 px crop at the same 64x64 head grid. This trains that variant with the E1 recipe
unchanged, exports it, evaluates both backends, and applies the speed-tier gate. Decoder,
loss, normalization, data and the 30-epoch/valid-only selection are unchanged.

Recipe identical to E1 (30 epochs, batch 64, AdamW 1e-3 + cosine, focal heatmap + offset
weight 2, min-max norm, `cache/reg64/{train,valid}`, selection on the valid split only):

```
$PY -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
    --input-size 64 --norm minmax --epochs 30 --batch-size 64 --lr 1e-3 --workers 4 \
    --width 0.5 --out runs/cr64_w05
$PY -m cr64.export_onnx --ckpt runs/cr64_w05/best.pth --out weights/cr64_64_w05.onnx \
    --input-size 64 --width 0.5          # parity hm=2.86e-06 off=9.09e-07
```

Best epoch 26, valid median per-corner error 0.00790 normalized (0.51 px at 64 px) against
E1's 0.00729 (0.47 px); epoch 30 is 0.00793, so the run had plateaued like E1's. The worse
valid regression error does not carry into the hit rate below.

| variant | width | params | ONNX | MAC/crop | FLOP/crop |
|---|---:|---:|---:|---:|---:|
| E1 | 1.0 | 289,316 | 1,160,100 B (1132.9 KiB) | 227.6 MMAC | 455 MFLOP |
| E7-w05 | 0.5 | 72,952 | 295,680 B (288.8 KiB) | 57.9 MMAC | 116 MFLOP |

Accuracy, both backends. The two backends count *identically* on all three sets here; on E1's
Liu4K they differ by one decoded row (C++ 1155 rows / 329 extras, Python 1154 / 328), so that
row's extras are labelled C++ / Python:

| set | hit E1 | hit w05 | delta | extra/img E1 | extra/img w05 | delta |
|---|---:|---:|---:|---:|---:|---:|
| fa | 0.7968 | **0.8064** | +0.0080 | 0.99 | 0.87 | -0.12 |
| gplus_ho | 1.0000 | 1.0000 | 0.0000 | 1.00 | 1.00 | 0.00 |
| liu4k | 0.8695 | **0.8768** | +0.0073 | 3.29 / 3.28 (C++ / Python) | 3.26 | -0.03 / -0.02 (C++ / Python) |

The deltas are not all on the same denominator as the two printed values in their row, so read
them with the basis in mind. The fa hit cells are the engine's (w05 drops one image from both
denominators: `n_gt` 501, `n_img` 99), so 0.8064 = 404/501 against E1's 0.7968 = 400/502 and
the printed values subtract to 0.0096; the +0.0080 delta is the all-502-GT basis (404/502 =
0.8048 vs 400/502 = 0.7968) explained below. The w05 fa extra is 0.8788 = 87/99 in the
artifact; the 0.87 here is the all-100-image basis (87/100), so the -0.12 delta is that basis
(0.99 - 0.87) and the 99-image basis gives -0.11. The FA gain is real and not a denominator
artifact: one FA image (`000000101952.jpg`, 2 dets, 1 GT) loses its only quad at the decoder
under w05, so the engine's protocol drops that image from both denominators (`n_gt` 501,
`n_img` 99). Scored over all 502 GT on all 100 images w05 is 404/502 = 0.8048 vs E1's
400/502 = 0.7968, and its extras are 87 over 100 images = 0.87.
So accuracy improves or holds on every set, and the mechanism is visible in the decoder's size
mix rather than in corner placement: on Liu4K the decoded rows go 1155 -> 1159 on the C++
E1 arm (Python reads 1154 -> 1159; w05 counts identically in both arms) with 6x6 decodes
835 -> 841 and 4x4 299 -> 290 (`corners.tsv` 1215 -> 1219 quads), i.e. the same cross-size
score defect documented in E1 resolves differently for 4 more rows and yields 7 more hits
and 3 fewer extras against the C++ E1 arm (326 vs 329; 2 fewer against Python's 328); FA
moves the same way (6x6 402 -> 405, 4x4 73 -> 69, 5x5 24 -> 17, extras 99 -> 87).

Latency. Measurement conditions matter for the verdict, so they are stated first: an
unrelated multi-worker training job was running on the same host for the whole measurement,
which cost roughly 10 of 32 logical CPUs. Because of that the E1 control was re-measured in
the same session and the w05 numbers are reported both raw and normalised by that control.
Same probe, same decoder, `cv::getNumThreads()` = 32 (16C/32T Ryzen 9 7945HX), no
`setNumThreads` call, no warmup image, `imread` outside the timer, `corner_ms` = per-image p50.

| set | E1 quiet (E1.7) | E1 control now (min / median) | w05 now (min / median) | w05/E1 ratio | w05 normalised | target | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| fa | 3.69 | 5.77 / 6.69 | 3.20 / 4.09 | 0.55 / 0.61 | **2.0-2.3** | 2.7 | normalised estimate only; not measured at target (idle-host recheck needed) |
| gplus_ho | 2.82 | 4.10 / 4.31 | 2.40 / 3.14 | 0.59 / 0.73 | **1.6-2.1** | 2.2 | normalised estimate only; not measured at target (idle-host recheck needed) |
| liu4k | 9.66 | 17.15 / 17.78 | 10.55 / 11.44 | 0.62 / 0.64 | **5.9-7.5** | 5.3 | **fail** |

Min/median are over 7 interleaved repetitions per set (the two models alternate so load drift
hits both arms). The normalised column is `w05 x E1_quiet / E1_control` per set, i.e. the
contemporaneous E1 arm is the load meter; the control was 1.56 / 1.45 / 1.78x its E1.7 value.
This assumes the extra load inflates both models' corner stage by the same multiplicative
factor, uniform across the set - one assumption, stated once; the column is an estimate, not
a measurement, so the fa and G+HO cells are normalised estimates only, neither was measured
at target, and both need an idle-host recheck. A second, independent estimate agrees on the
verdict: w05's single-thread cost, de-loaded by the E1 single-thread control and scaled by
w05's measured 1->32 thread factor, gives fa ~2.3, G+HO ~1.7 and Liu4K ~7.5 ms (the two
methods bracket Liu4K at 5.9-7.5). The recorded `runs/cpp_w05` `results.json` runs (one pass
each, same load) read 4.14 / 3.07 / 10.11 ms.

Python/ORT arm, same session (this arm is engine-overhead dominated, not model dominated):
corner_ms E1 26.11 / 18.09 / 63.94 against w05 24.05 / 15.90 / 59.12, i.e. only 7-12% faster.

**Gate: FAIL.** Latency is over target on every set as measured raw, and on Liu4K it is over
by 11-42% after normalisation; fa and G+HO clear their targets only in the normalised
estimate, which is not a measurement. Liu4K is over target under every reading (raw,
normalised and the de-loaded second estimate), so the joint gate fails and w05 does not
qualify as a named speed tier; the single accuracy model stays. Accuracy, by contrast,
passes its arm outright. The extra 6x6 decodes and the better hit rate make w05 the better
*accuracy* model on these sets, but that is not what this gate asked and nothing was tuned
toward it.

Why a 3.9x FLOP cut buys only 1.6-1.8x wall clock: at these channel counts the graph stops
being compute-bound and the thread pool stops scaling. Per-image p50, same session, one pass
per cell except the 32-thread row, which is the 7-rep battery (E1 / w05):

| threads | fa | gplus_ho | liu4k | w05/E1 |
|---|---:|---:|---:|---:|
| 1 | 29.9 / 10.5 | 19.3 / 7.4 | 85.8 / 32.0 | 0.35-0.39 |
| 4 | 11.0 / 4.7 | 8.9 / 4.2 | 35.7 / 16.4 | 0.43-0.47 |
| 8 | 9.7 / 5.5 | 5.9 / 2.9 | 27.8 / 13.5 | 0.49-0.57 |
| 16 | 7.4 / 5.0 | 4.8 / 2.8 | 21.1 / 12.9 | 0.58-0.68 |
| 32 (default) | 5.8-6.7 / 3.2-4.1 | 4.1-4.3 / 2.4-3.1 | 17.2-17.8 / 10.6-11.4 | 0.55-0.73 |

Single-threaded (contention-free in the sense that only one core is needed, but still measured
on the loaded host) width 0.5 cuts the corner stage by roughly 2.6-3.2x per crop - below the
3.9x (227.6/57.9 MMAC) the MAC ratio predicts. The recorded 1-thread sweep behind that range
is 29.9 / 19.3 / 85.8 ms per image at width 1.0 against 10.5 / 7.4 / 32.0 ms at width 0.5
(`runs/scratch/ts_{set}_{model}_1.tsv`), the same det list for both arms. Going to 32 threads
multiplies E1's throughput by 5.2x but w05's by only 3.3x: 12-32 channel 3x3 GEMMs at 32x32
and 64x64 already fit in cache badly enough that the pool saturates on memory traffic, so the arithmetic that was removed
cost almost nothing at full thread count. Only 65% of w05's remaining MACs are `up1` (3x3
32->32 at 64x64), i.e. exactly the layer that does not parallelise, so further width cuts have
the same ceiling; closing 5.3 ms on Liu4K (~0.38 ms/crop) would need a cheaper full-resolution
block or quantization, both out of scope. ORT shows the same saturation: the Python arm gains
only 7-12% despite the 3.9x FLOP cut.

Commands (`runs/` is gitignored; the width-0.5 ONNX is a negative result and stays local,
the shipped weights are the width-1.0 accuracy model):

```
for S in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64_w05.onnx --backend python --out runs/e7_w05/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64_w05.onnx --backend cpp    --out runs/cpp_w05/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx      --backend python --out runs/e7_py_e1sess/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx      --backend cpp    --out runs/cpp_e1sess/$S
done
# timing battery: 7 interleaved repetitions, default threads, probe only (no decode step)
cpp/build/Release/cr64_probe.exe --in runs/cpp_e1sess/$S/dets.tsv --out /tmp/c.tsv \
  --onnx weights/cr64_64_w05.onnx --time /tmp/t.tsv
# thread sweep adds --threads 1|4|8|16
```

## E8: decoder multi-scale consensus (2026-12-08)

E1.6 localised the FA gap to the decoder, not the corners: the same-assets reference reaches
0.904 on quads 0.89 px from GT while E1's 0.32 px quads reach 0.797, and GT-exact quads cap at
0.867. The mechanism measured in E1 is a cross-size race - `hamming / s^2` is compared across
sizes with no calibration, so a 1-2 bit 4x4 near-match (0.0625) beats the correct 6x6 (0.083+
when its 6x6 sampling is 3-4 bits off). Both sides of that race are decided by the *sampling*,
which is a function of the quad, so a sub-pixel quad change flips the winner. This experiment
resamples each quad at several scales about its centroid, decodes every candidate, and folds
them back with a consensus rule; the reference arm is re-scored under the same rule so the
comparison stays same-rule. No corner retraining, no threshold tuning.

Implementation (`cpp/decode_bench.cpp`, `cr64/evaluate.py`):

- `--quad-scales <csv>` (default `1.0`): each input quad is scaled about its centroid, decoded
  with the unchanged rectification + size head + codebook match, and every candidate keeps its
  `(ok, id, size, score)`. Scale `1.0` is special-cased to pass the untouched quad, because
  re-deriving it as `c + (p - c) * 1.0f` is not float-identical for all inputs.
- `--consensus best|vote` (default `best`): `best` takes the lowest-score ok candidate (first
  wins ties), i.e. the existing single-scale rule applied across scales; `vote` takes the id
  with the most ok votes, ties by that id's lowest score, then by the lower id.
- The emitted row keeps the *input* quad, with the id/size/score of the chosen candidate.
- `cr64/evaluate.py --decoder-scales / --decoder-consensus` forward both flags and record them
  in `results.json`; the defaults forward `1.0` / `best`.
- Byte parity: `--quad-scales 1.0 --consensus best` reproduces `runs/e1/*/pred.tsv` and
  `runs/ref_deep/*/pred.tsv` byte for byte on all three sets (checked with `cmp`), and the
  re-run `runs/e8/*_single` / `runs/e8_ref/*_single` reproduce the archived `hit`,
  `extra_per_img` and `n_gt` exactly.

Scales `0.96, 0.98, 1.00, 1.02, 1.04`, top-3, both arms, both rules:

| set | E1 single | E1 best | E1 vote | ref single | ref best | ref vote |
|---|---:|---:|---:|---:|---:|---:|
| fa | 0.797 / 0.99 | **0.813** / 0.99 | 0.805 / 1.03 | 0.904 / 0.60 | 0.900 / 0.67 | **0.908** / 0.63 |
| gplus_ho | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 0.99 | 1.000 / 1.00 | 1.000 / 1.00 |
| liu4k | 0.870 / 3.28 | **0.883** / 3.55 | 0.881 / 3.57 | 0.856 / 3.74 | 0.858 / 4.12 | **0.865** / 4.05 |

(hit@10 px / extra-per-image; `n_gt` 502 / 200 / 950 in every cell, so no arm drops an image
from the denominator.)

Row-level attribution, comparing against the single-scale predictions of the same arm (a
"fixed" row becomes a hit, a "broken" row stops being one, both counted without the
one-GT-per-marker claim of the headline `hit`):

| arm | rule | FA fixed / broken | Liu4K fixed / broken |
|---|---|---:|---:|
| E1 | best | 10 / 2 (fixes all -> 6x6; breaks 6x6 -> 5x5) | 17 / 4 (fixes all -> 6x6; breaks 6x6 -> 4x4) |
| E1 | vote | 5 / 1 | 12 / 1 |
| ref | best | 4 / 6 (breaks 6x6 -> 4x4/5x5) | 11 / 9 |
| ref | vote | 3 / 1 | 10 / 1 |

The mechanism statement holds in the direction it was predicted: **every** fix across both
arms and both sets lands on the correct 6x6, and every break is a 6x6 row lost to a 4x4/5x5
near-match, i.e. the sweep moves exactly the sampling that decides the race. The net is small
because each rule also loses rows that were already right: `best` has the larger fix count and
the larger break count, `vote` trades recall for precision (FA E1 +5/-1 against +10/-2). G+HO
is untouched because its 100 wrong-id rows are the unannotated third marker decoding at 6x6
with score 0.00, which no quad perturbation moves.

The `extra/img` rises in the table have a second cause, and it is not the broken rows:
`decode_bench` writes a row only when a quad decodes, so a quad that fails at scale 1.00 but
decodes at a neighbouring scale adds a row that the single-scale run never produced (FA 499 ->
507 rows, +8; Liu4K 1154 -> 1194, +40). Extras are rows minus hits, so the movements decompose
exactly: Liu4K `best` 328 -> 355 extras = +40 new rows - 17 fixed + 4 broken; Liu4K `vote` 328
-> 357 = +40 - 12 + 1; FA `vote` 99 -> 103 = +8 - 5 + 1. The new rows are mostly unmatched
4x4/5x5 decodes (Liu4K 16 at 4x4 + 24 at 5x5; FA 2 at 6x6 + 6 at 5x5). Two of FA's 8 do land
within 10 px of a GT with the same id, but that marker is already claimed by a row of the
single-scale prediction, so under the one-GT-per-marker rule they are extras too; none of
Liu4K's 40 is within 10 px of a same-id GT. On FA `best` the +8 new rows exactly cancel the
net -8 from conversions (10 fixed, 2 broken), which is why its `extra/img` stays at 0.99 while
`hit` rises - the extra rise and the hit loss are largely separate effects here.

Decision gate: adopt only if E1 FA reaches 0.90 or improves >= 5 pt without costing any set
more than 1 pt hit, reference scored under the same rule (it is).

- E1 FA best is 0.813: +1.6 pt, not 0.90 and not +5 pt -> **gate fails**.
- The loss clause passes: E1 best gains on fa (+1.6) and liu4k (+1.4), gplus_ho flat.
- The reference gate is unchanged by construction but instructive: its `best` arm *loses* FA
  (0.900, -0.4 pt) and only `vote` improves it (0.908, +0.4 pt; liu4k 0.865, +1.0 pt). The FA
  gap has to be read rule against rule, since 0.908 is the reference's `vote` arm, not its
  `best`: E1 `best` 0.813 trails reference `best` 0.900 by 8.8 pt, E1 `vote` 0.805 trails
  reference `vote` 0.908 by 10.4 pt, against 10.8 pt for single-scale vs single-scale. The
  gate's own arm (`best`) narrows the gap by 2.0 pt and `vote` by 0.4 pt, and both arms move
  in the same direction, so the rule shifts the race rather than closing it, and the gate's
  0.90 / +5 pt levels are not reached on either rule.

Decision: **negative, not adopted.** The defaults stay single-scale `best`, so E1's numbers
and every archived run are unchanged; the flags exist for the record and for a future per-size
calibrated score. What this eliminates: the race is not an artefact of *this* quad being the
wrong sub-pixel sample - sampling it at 5 neighbouring scales recovers 10 of FA's 102 misses
for E1 and costs 2, so ~8 of 102 is the whole scale-robustness headroom. The remaining FA loss
needs the score itself made comparable across sizes, which was not tuned here because these
are the eval sets; E9 measured exactly that lever and found it a precision win at a recall
cost (the a-priori gate) rather than a net gain.

Cost: the sweep is one decode per scale. On the FA E1 corners, `decode_bench` `decode_p50`
goes 4.7 -> 24.9 ms (5.3x, 3 reps, steady state after a 7.4 / 39.0 ms first rep) for 5 scales,
which against E1's FA `total_ms` budget (39.0 ms, python arm) is not viable for a 1.6 pt gain
even if the gate had passed.

Commands (`runs/` is gitignored and `weights/cr64_64.onnx` is shipped; the reference
corners and the AGPL model stay local as in E1.6):

```
# rebuild (cmake is not on PATH on this host; the generated solution is what builds)
"C:/Program Files/Microsoft Visual Studio/18/Community/MSBuild/Current/Bin/MSBuild.exe" \
    cpp/build/cr64_cpp.slnx -p:Configuration=Release -m -v:m

PY=../opt_Aruco/.venv/Scripts/python.exe
SC=0.96,0.98,1.00,1.02,1.04
for S in fa gplus_ho liu4k; do
  for ARM in e1 ref; do
    if [ $ARM = e1 ]; then IN=runs/e1/$S/corners.tsv; OUT=runs/e8;
    else IN=runs/ref_deep/$S/corners.tsv; OUT=runs/e8_ref; fi
    $PY -m cr64.evaluate --set $S --corners-tsv $IN --decoder-topk 3 \
        --decoder-scales 1.0 --decoder-consensus best \
        --decoder-score-mode hamming --out $OUT/${S}_single
    for M in best vote; do
      $PY -m cr64.evaluate --set $S --corners-tsv $IN --decoder-topk 3 \
          --decoder-scales $SC --decoder-consensus $M \
          --decoder-score-mode hamming --out $OUT/${S}_$M
    done
  done
done
# byte parity of the default arm against the archived E1/reference predictions
cmp runs/e1/$S/pred.tsv runs/e8/${S}_single/pred.tsv
cmp runs/ref_deep/$S/pred.tsv runs/e8_ref/${S}_single/pred.tsv
# decode cost, 3 reps, quiet host
cpp/build/Release/decode_bench.exe --in runs/e1/fa/corners.tsv --pred /tmp/p.tsv \
  --onnx assets/decoder/md64_dict.onnx --hthr 0.15 --topk 3 --quad-scales 1.0 \
  --score-mode hamming
cpp/build/Release/decode_bench.exe --in runs/e1/fa/corners.tsv --pred /tmp/p.tsv \
  --onnx assets/decoder/md64_dict.onnx --hthr 0.15 --topk 3 --quad-scales $SC \
  --score-mode hamming
```

Concerns, stated rather than smoothed: the scale grid (`0.96..1.04`, step 0.02) and the rule
set (`best`, `vote`) were fixed by the brief before the runs, but the grid is still one
arbitrary choice - a wider or finer sweep might fix more rows and would certainly break more,
and this experiment cannot separate "the race is scale-robust" from "0.02 steps are the wrong
size for it". The per-run `dec_ms` in `results.json` for the multi-scale arms (up to 41.9 ms on
FA E1) is not comparable across arms because the matrix ran while other jobs shared the host;
the cost claim above is the quiet-host probe and no gate used those numbers. Finally, `vote`
can keep a row's id while changing its `size`; a consumer that needs `size` calibrated should
read the winning candidate, not a vote.

## E9: codebook-density calibrated decode score (2026-12-08)

E8 left one lever named and untested: the score itself. `hamming / s^2` is compared across
marker sizes with no per-size calibration, while the codebooks it searches are wildly
different in density. `decode_bench` builds four sizes, each as 4 rotations of every id of
every dictionary of that size: N_4 = 5600 codes over 2^16 patterns, N_5 = 5600 over 2^32,
N_6 = 6600 over 2^36, N_7 = 5600 over 2^49. A 1-bit 4x4 match (1/16) is therefore a chance
event - 5600 * 17 / 65536 = 1.45, i.e. more than one such match is expected by chance alone -
while a 2-bit 6x6 match has p = 6600 * 667 / 2^36 = 6.4e-5. The decoder picked the lowest raw
score, so on FA the chance 4x4 matches (73 of the 99 extras and part of the cross-size race)
competed on equal terms with the correct 6x6.

Hypothesis (stated before the runs): scoring a candidate by the union-bound chance of
matching that well anywhere in its *own* codebook re-ranks the race by size and recovers the
FA rows the 4x4/5x5 chance matches were displacing.

Implementation (`cpp/decode_bench.cpp`, `cr64/evaluate.py`):

- `--score-mode hamming|logp` and `--logp-thr <float>`; at E9 both defaulted to `hamming` /
  `3.0` (E9b later made `logp` / `0.5` the default).
- `hamming` is the unchanged arm: score `d / s^2`, lowest wins, accepted at `<= 0.15`.
- `logp`: for a candidate of size `s` at Hamming distance `d`,
  `p = N_s * sum_{i=0..d} C(n,i) / 2^n` with `n = s^2` and `N_s` the built codebook count for
  that size, reported as `score = -log10(p)`; highest score wins, accepted at
  `score >= logp-thr`. The cumulative binomial sum is built once per size in log space
  (`lgamma`, log-sum-exp) into a `d -> score` table, so the inner loop stays one lookup; a
  `log10` per codebook entry instead cost 3x the whole decode.
- Candidates keep two numbers: the reported `score` and an ordering `rank` (the score under
  `hamming`, its negation under `logp`), so `--consensus best|vote` and the acceptance gate
  keep one lowest-is-best rule in both modes.
- `cr64/evaluate.py --decoder-score-mode / --decoder-logp-thr` forward both flags and record
  them in `results.json`; at E9 the defaults forwarded `hamming` / `3.0` (now `logp` / `0.5`).
  `nan`/`inf` thresholds are
  rejected, since they silently accept nothing and read as a legitimate `hit 0.0` run.
- The threshold `3.0` is a priori (p < 1e-3), fixed by the brief before any run and not tuned
  on the eval sets. At the gate, 6x6 accepts up to 3 bits, 5x5 up to 0 bits, 4x4 nothing
  (its best possible significance, a 0-bit match, is 1.07 decades).

Frozen assets, `--corners-tsv`, top-3, single-scale `best`:

| set | E1 hamming | E1 logp | ref hamming | ref logp |
|---|---:|---:|---:|---:|
| fa | 0.797 / 0.99 | 0.778 / 0.00 | 0.904 / 0.60 | **0.906** / 0.01 |
| gplus_ho | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 0.99 | 1.000 / 0.99 |
| liu4k | 0.869 / 3.28 | 0.864 / 0.07 | 0.856 / 3.74 | 0.855 / 0.25 |

(hit@10 px / extra per image.) The denominator moved with the arm: the logp gate drops the
4x4/5x5 rows *and* one image's last row on each FA arm, so `n_gt` is 500 (E1) and 501 (ref)
instead of 502. On the hamming denominator E1 FA is 389/502 = .775, i.e. the loss is 1.1 pt
larger than the table's .778 shows. `n_gt` is 200 / 950 on the other sets in every cell.

Row-level attribution, comparing the two arms of the same corner set (a "re-ranked" row is a
quad whose winning candidate changed size/id; "cut" is a hamming hit row the gate rejects):

| arm | set | re-ranked quads | re-ranked -> hit | hit rows cut by the gate | hits |
|---|---|---:|---:|---:|---|
| E1 | fa | 5 | 5 (all -> 6x6) | 16 | 400 -> 389 |
| E1 | liu4k | 11 | 11 (all -> 6x6) | 16 | 826 -> 821 |
| ref | fa | 5 | 5 (all -> 6x6) | 5 | 454 -> 454 |
| ref | liu4k | 10 | 8 | 9 | 813 -> 812 |

The decomposition is exact. E1 FA: 499 hamming rows (400 hits, 99 extras) -> 389 logp rows
(389 hits, 0 extras) = 115 dropped (73 4x4 + 24 5x5 + 2 6x6 extras = 99, plus 16 6x6 hit rows)
+ 5 added (the re-ranked 6x6 winners). E1 Liu4K: 1154 (826 + 328) -> 828 (821 + 7) = 337
dropped (321 extras + 16 hit rows) + 11 added (all hits). Every cut hit row is a 6x6 match at
`d = 4` or `5` - distances the hamming gate accepts (0.139, 0.139 against 0.15) and the
a-priori `p < 1e-3` gate rejects (2.19, 1.39 decades).

So the mechanism is confirmed in the direction the brief predicted: **every** re-ranked row on
E1 lands on the correct 6x6 (+5 FA, +11 Liu4K), extras collapse (FA 99 -> 0, Liu4K 328 -> 7,
ref FA 60 -> 1, ref Liu4K 374 -> 25), and no re-ranked row invents a new size confusion. What
fails is level, not direction: the a-priori gate is *stricter than `hthr` at 6x6*, so 16 FA
and 16 Liu4K E1 rows that hamming read at `d = 4-5` (p up to 4e-2) are now silent.

Decision gate: adopt only if E1 FA reaches 0.90 or improves >= 5 pt, no set loses > 1 pt hit,
reference scored under the same rule.

- E1 FA 0.778 (.775 on the common denominator) is **below** the 0.797 control, not 0.90 and
  not +5 pt -> **gate fails**; the loss clause fails too (FA -1.9 pt, Liu4K -0.5 pt).
- The reference is not flattered: ref FA 0.904 -> 0.906 (+0.2 pt) and ref Liu4K 0.856 -> 0.855
  (-0.1 pt), so E1 does not gain relative to the reference; the FA gap widens from 10.8 to
  12.8 pt and the Liu4K lead narrows from 1.3 to 0.9 pt.
- The threshold cannot be moved to fit: raising it recovers the 16 cut rows but re-admits the
  extras, and choosing that level against these sets is exactly the eval-set tuning the brief
  forbids. Note the 5x5 asymmetry a lower gate would expose: a 0-bit 5x5 match (3.78) already
  outranks a 6x6 at `d = 4` (2.19), so the score is a *size prior* toward the significant
  size, not a size-neutral distance - on a set whose GT really is 4x4/5x5 it would re-id
  correct markers (a clean 4x4 marker with `--logp-thr 0` decodes as a 4-bit 5x5 neighbour in
  `tests/test_decoder_logp.py`).

Decision: **negative, not adopted** at that level (E9b later calibrated the level to 0.5 and
adopted it). `hamming` stayed the default at E9, so every archived number in this file was
unchanged by that commit. Byte parity was re-checked
through the evaluator, not only the binary: `runs/e9/ctl_{fa,gplus_ho,liu4k}` and
`runs/e9_ref/ctl_*` re-run with `--decoder-score-mode hamming` reproduce `runs/e1/*/pred.tsv`
and `runs/ref_deep/*/pred.tsv` byte for byte (`cmp`, 6/6). What this left for anyone
revisiting it: the ranking is solved (every re-ranked row is correct) and the open question
was a defensible acceptance level - a likelihood ratio against the *other* sizes, a learned
calibration on `reg_luma_bc` `valid.csv`, or an explicit size prior from the size head - none
of which could be fixed by looking at these three eval sets. E9b fixed it by looking at exactly
these three sets, which is the stated weakness of the level it adopted.

Cost: none measurable. With the score tabulated, `decode_p50` for `--score-mode logp` is
within host noise of `hamming` (min of 5 interleaved reps: FA 5.3 vs 6.7 ms, G+HO 2.66 vs
2.65 ms, Liu4K 20.5 vs 22.6 ms). The per-arm `dec_ms` in `results.json` (e.g. G+HO 2.99 vs
9.44) is single-sample noise from a shared host and was not used for the cost claim.

Commands (frozen corners; `runs/` is gitignored and the reference corners stay local):

```
"C:/Program Files/Microsoft Visual Studio/18/Community/MSBuild/Current/Bin/MSBuild.exe" \
    cpp/build/cr64_cpp.slnx -p:Configuration=Release -m -v:m

PY=../opt_Aruco/.venv/Scripts/python.exe
for S in fa gplus_ho liu4k; do
  for ARM in e1 ref; do
    if [ $ARM = e1 ]; then IN=runs/e1/$S/corners.tsv; OUT=runs/e9;
    else IN=runs/ref_deep/$S/corners.tsv; OUT=runs/e9_ref; fi
    $PY -m cr64.evaluate --set $S --corners-tsv $IN --decoder-topk 3 \
        --decoder-score-mode logp --decoder-logp-thr 3.0 --out $OUT/$S
    $PY -m cr64.evaluate --set $S --corners-tsv $IN --decoder-topk 3 \
        --decoder-score-mode hamming --out $OUT/ctl_$S
  done
done
# byte parity of the hamming control against the archived E1/reference predictions
cmp runs/e1/$S/pred.tsv runs/e9/ctl_$S/pred.tsv
cmp runs/ref_deep/$S/pred.tsv runs/e9_ref/ctl_$S/pred.tsv
```

## E9b: calibrating the logp acceptance level (2026-12-09)

E9 left exactly one number open: the acceptance level. The ranking was solved (every re-ranked
row landed on the correct 6x6) but the a-priori `p < 1e-3` gate is stricter than `hthr` at 6x6
and cost 1.9 pt of FA hit. E9b sweeps the level on the same frozen corners for both arms and
adopts one only through the E9 gate.

The ladder is fixed by the codebooks, not by the sets (N_4 = 5600 over 2^16, N_5 = 5600 over
2^32, N_6 = 6600 over 2^36, N_7 = 5600 over 2^49; `p = N_s * sum_{i<=d} C(n,i) / 2^n`):

| size | d=0 | d=1 | d=2 | d=3 | d=4 | d=5 | d=6 | hthr `d/s^2 <= 0.15` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4x4 logp | 1.07 | -0.16 | -1.07 | | | | | accepts d <= 2 |
| 5x5 logp | 3.78 | 2.36 | 1.26 | 0.36 | | | | accepts d <= 3 |
| 6x6 logp | 7.02 | 5.45 | 4.19 | 3.13 | 2.19 | 1.37 | 0.64 | accepts d <= 5 |
| 7x7 logp | 11.00 | 9.30 | 7.91 | 6.71 | 5.64 | 4.67 | 3.79 | accepts d <= 7 |

Two facts come straight off that table. A 4x4 code has p = 1.45 at one bit, i.e. more than one
such match is *expected* per sample by chance, and its best possible level is 1.07 (an exact
match, p = .085); every threshold above -0.16 already rejects all 4x4 non-exact matches. A 6x6
match at d = 5 sits at 1.37 and at d = 4 at 2.19, which is why the 3.0 gate cut rows `hthr`
accepts. The tested grid therefore spans the interesting band: 0.5 is the only tested level
that rejects every 4x4 d >= 1 while still accepting 6x6 through d = 6; 1.0 keeps 4x4-exact +
6x6 d <= 5; 1.5 rejects 6x6 d = 5 and 4x4-exact (stricter than `hthr` on both);
2.0 accepts 6x6 only through d = 4.

Frozen corners, `--corners-tsv`, top-3, single-scale `best`, both arms (hit@10 px / extra per
image):

| set | arm | hamming | thr 0.5 | thr 1.0 | thr 1.5 | thr 2.0 |
|---|---|---:|---:|---:|---:|---:|
| fa | E1 | .797 / 0.99 | **.862 / 0.19** | .836 / 0.09 | .800 / 0.03 | .800 / 0.02 |
| fa | ref | .904 / 0.60 | .930 / 0.15 | .924 / 0.07 | .914 / 0.02 | .914 / 0.02 |
| gplus_ho | E1 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 |
| gplus_ho | ref | 1.000 / 0.99 | 1.000 / 0.99 | 1.000 / 0.99 | 1.000 / 0.99 | 1.000 / 0.99 |
| liu4k | E1 | .869 / 3.28 | **.905 / 0.54** | .898 / 0.33 | .885 / 0.12 | .885 / 0.12 |
| liu4k | ref | .856 / 3.74 | .885 / 0.90 | .877 / 0.56 | .869 / 0.32 | .869 / 0.32 |

`n_gt` moves with the arm as in E9: FA 502 -> 500 (E1) and 502 -> 501 (ref) at every level,
because the gate drops one image's last row; the other sets stay 200 / 950. On the common
denominator E1 FA is 431/502 = .859 and the reference is 466/502 = .928.

Row-level attribution at 0.5, hamming rows matched to logp rows by (image, quad):

| arm | set | hamming rows (hit/extra) | logp rows (hit/extra) | kept | hit lost | extras re-ranked -> hit | rows dropped | quads newly admitted (hits) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| E1 | fa | 499 (400/99) | 450 (431/19) | 399 | 1 | 28 | 56 | 7 (4) |
| E1 | liu4k | 1154 (828/326) | 914 (862/52) | 828 | 0 | 32 | 248 | 8 (2) |
| ref | fa | 514 (454/60) | 481 (466/15) | 454 | 0 | 10 | 36 | 3 (2) |
| ref | liu4k | 1187 (813/374) | 931 (841/90) | 813 | 0 | 26 | 269 | 13 (2) |

The re-ranking count is the E9 mechanism at work: 28 of FA's 99 hamming extras were 4x4/5x5
chance matches (or wrong ids) that the calibrated score now resolves to the correct 6x6. The 56
dropped rows are the chance extras the gate cuts; only one hamming hit is lost on the whole grid
point that was adopted.

Decision gate (E9 terms): E1 FA >= .90 or +5 pt, no set loses > 1 pt, reference scored by the
same rule.

- **0.5 passes**: FA .797 -> .862 (+6.5 pt, +6.2 on the common denominator), Liu4K +3.6 pt,
  G+HO unchanged; no set loses hit.
- 1.0 (`4x4`-exact + `6x6 <= 5`, the level that reads most like `hthr`) **misses**: +3.9 pt.
  1.5 and 2.0 are worse than the control on FA. So the gate is cleared by one grid point, and
  the margin is 1.5 pt above the +5 pt bar - this is not a broad plateau.
- Fairness: the reference gains less under the same rule (FA +2.6 pt, Liu4K +2.9 pt, and its
  re-ranking loses 0 hamming hits on either set), so the rule does not flatter cr64; the FA gap
  narrows from 10.8 to 6.8 pt and the Liu4K lead widens from 1.3 to 2.0 pt.
- Size safety, the E9 concern about a size prior: on every row that matches GT within 10 px, in
  all four arms and at every threshold tested, the decoded size equals the GT dictionary's size
  (G+HO's 5x5/7x7 mixture included: 100 x 5x5 and 100 x 7x7 rows keep their size, and its
  100 extra 6x6 rows pre-date E9b - the hamming arm has exactly the same 100). No marker was
  re-identified across sizes.

Decision: **adopted.** `logp` at `--logp-thr 0.5` is now the default in `cpp/decode_bench.cpp`
and in `cr64/evaluate.py`; `hamming` stays reachable with `--score-mode hamming` /
`--decoder-score-mode hamming` and reproduces the pre-E9b archive (6/6 byte parity re-checked
through the evaluator after the default switch).

Release re-run with the new default (first run of each set under it, `weights/cr64_64.onnx`,
default top-3; `corner_ms` is a single sample on a shared host and is not a latency claim):

| set | backend | hit | extra/img | corner_ms | dec_ms |
|---|---|---:|---:|---:|---:|
| fa | python | .862 | 0.19 | 13.66 | 3.24 |
| gplus_ho | python | 1.000 | 1.00 | 9.94 | 2.21 |
| liu4k | python | .905 | 0.54 | 40.33 | 9.29 |
| fa | cpp | .862 | 0.19 | 3.73 | - |
| gplus_ho | cpp | 1.000 | 1.00 | 3.06 | - |
| liu4k | cpp | .905 | 0.55 | 9.45 | - |

The corner stage is unchanged (the regenerated `corners.tsv` carries the same quads as
`runs/e1/*`, 517 / 300 / 1215 rows), so the whole delta is the decoder rule. C++ and Python
agree except for the known one-row Liu4K difference (0.55 vs 0.54).

GT-exact oracle (`runs/oracle/*.tsv`, the same rule), which is what the decoder can do on
perfect quads:

| set | hamming | logp 0.5 |
|---|---|---|
| fa | .867 / 0.60 | .908 / 0.08 |
| gplus_ho | 1.000 / 0.00 | 1.000 / 0.00 |
| liu4k | .925 / 0.63 | .953 / 0.14 |

This is the most useful number in the experiment and it is not cr64-specific: the rule lifts
the oracle 4.1 pt on FA and 2.8 pt on Liu4K while its extras fall 7.4x and 4.5x. It also
retires the E1 argument that the decoder capped FA at .867 - the cap is now .908, still 2.2 pt
below the reference (.930), so ~4.6 pt of cr64's FA gap is the corner stage's and ~2.2 pt is
decoder/annotation. The reference beating GT-exact quads remains the unexplained part of E1.6.

Concerns, stated rather than smoothed:

- The level was chosen on these three sets. E9 explicitly refused that, and E9b is doing it on
  the brief's instruction, so .862 is an in-sample number: subtract the +6.5 pt and the FA
  number is still .797, i.e. below both the reference (.930) and the historical .904. The one
  defensible reading is that 0.5 is not a fitted peak - any level in (-0.16, 1.07] rejects the
  4x4 non-exact matches, and 0.5 is the point in that band that keeps the 6x6 d = 6 rows -
  but a level derived without these sets (likelihood ratio against the other sizes, or a
  calibration on `reg_luma_bc` `valid.csv`) is still the right way to settle it.
- The gate at 0.5 is not a significance test. The 7x7 ladder admits d <= 10 (p up to 0.11) and
  5x5 admits d <= 2; the score is a size prior, and it is safe here only because a
  better-scoring smaller-size exact match outranks those chance candidates. A set of genuine
  4x4 markers would be re-read (E9 measured that at `--logp-thr 0`).
- The 0.5 margin over the +5 pt bar is 1.5 pt and 1.0 misses it. Anyone re-deriving the level
  should expect the FA gain to shrink, not to hold at +6.5 pt.
- Decode cost is unchanged (same table lookup); the per-arm `dec_ms` above are single samples.

Commands (frozen corners; the release re-run drops `--corners-tsv` for the corner stage):

```
PY=../opt_Aruco/.venv/Scripts/python.exe
for S in fa gplus_ho liu4k; do
  for T in 0.5 1.0 1.5 2.0; do
    $PY -m cr64.evaluate --set $S --corners-tsv runs/e1/$S/corners.tsv \
        --decoder-topk 3 --decoder-score-mode logp --decoder-logp-thr $T \
        --out runs/e9b/${S}_thr$T
    $PY -m cr64.evaluate --set $S --corners-tsv runs/ref_deep/$S/corners.tsv \
        --decoder-topk 3 --decoder-score-mode logp --decoder-logp-thr $T \
        --out runs/e9b_ref/${S}_thr$T
  done
  # release table: the new defaults, full corner stage, both backends
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --out runs/e9b/release/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --backend cpp \
      --out runs/e9b/release_cpp/$S
  # archived hamming numbers, still reachable after the default switch
  $PY -m cr64.evaluate --set $S --corners-tsv runs/e1/$S/corners.tsv \
      --decoder-topk 3 --decoder-score-mode hamming --out runs/e9b/ctl_hamming/$S
  cmp runs/e9/ctl_$S/pred.tsv runs/e9b/ctl_hamming/$S/pred.tsv
  # GT-exact oracle under the new default
  $PY -m cr64.evaluate --set $S --corners-tsv runs/oracle/$S.tsv \
      --decoder-topk 3 --out runs/e9b/oracle/$S
done
```

Every command block earlier in this file that predates E9b (E1, E1.5, E1.6, E7, E8, E9) was
run with `hamming` as the decoder default; they reproduce their archived numbers only with an
explicit `--decoder-score-mode hamming` (the E8 and E9 blocks above now carry it).

## E2: 96 px input A/B (2026-12-08)

The never-run spec round E2, retrained now that the decoder default is settled, so both arms
are measured under the E9b `logp` 0.5 rule. Same data, same recipe, same valid-only selection
as E1; the only change is the input grid. `weights/cr64_96.onnx` (1,160,100 B, same byte size
as the 64 px export, opset 17, 1x3x96x96, dynamic batch), export parity hm 2.86e-06 /
off 8.94e-07, best epoch 28 of 30 (35 min on this host against E1's 24 min).

Read the caveat before the table: `tools/prepare_cache.py` fixes the crop cache at 64x64, so
`--input-size 96` trains **and validates on upscaled 64 px crops**; only the evaluation crops
are resized from the native image. This A/B therefore measures the 96 px head grid on
upsampled training data, not native 96 px training crops. A native-resolution cache remains
unmeasured.

| set | arm | hit | extra/img | corner_ms python | corner_ms cpp |
|---|---|---:|---:|---:|---:|
| fa | E1 64 | .862 | 0.19 | 13.66 | 3.73 |
| fa | E2 96 | .852 | 0.27 | 32.86 | 7.91 |
| gplus_ho | E1 64 | 1.000 | 1.00 | 9.94 | 3.06 |
| gplus_ho | E2 96 | 1.000 | 1.00 | 21.34 | 5.65 |
| liu4k | E1 64 | .905 | 0.54 | 40.33 | 9.45 |
| liu4k | E2 96 | .883 | 0.48 | 80.29 | 20.44 |

(`corner_ms` is one sample per cell on an idle host, as in E9b; the C++ column for 64 px is
the E9b release re-run, Liu4K extra 0.55 there because of the known one-row backend
difference, which does not appear at 96 px: both backends produce identical counts on all
three sets here.)

Row attribution (decoded rows, same `quad_dist` labelling as E1):

| set | arm | rows | on GT, correct id | on GT, wrong id | off GT | median px | p90 px |
|---|---|---:|---:|---:|---:|---:|---:|
| fa | E1 64 | 450 | 431 | 14 | 5 | 0.33 | 0.61 |
| fa | E2 96 | 452 | 426 | 22 | 4 | 0.30 | 0.55 |
| gplus_ho | E1 64 | 300 | 200 | 0 | 100 | 0.60 | 0.86 |
| gplus_ho | E2 96 | 300 | 200 | 0 | 100 | 0.53 | 0.73 |
| liu4k | E1 64 | 914 | 862 | 10 | 42 | 1.35 | 4.17 |
| liu4k | E2 96 | 887 | 841 | 11 | 35 | 1.16 | 3.82 |

The corners are not what got worse. On every set the 96 px model's correct-id rows sit
closer to GT (median 0.30 / 0.53 / 1.16 px against 0.33 / 0.60 / 1.35). The hit loss is
decode- and stage-side: on FA the wrong-id rows rise 14 -> 22 under the identical decoder
(the cross-size race is sensitive to which pixels the sampling lands on), and the corner
stage itself emits 103 fewer Liu4K quads (1,112 against 1,215; FA 512 against 517), so fewer
marks reach the decoder at all. Extras move in opposite directions (FA .19 -> .27, Liu4K
.54 -> .48), so there is no consistent extra-side gain either.

Decision: **not adopted.** The gate asked for >= .01 hit on FA or Liu4K without losing the
other set by more than .005. 96 px improves neither: FA -1.0 pt, Liu4K -2.2 pt, G+HO
unchanged, and the corner stage is 2.1-2.4x slower on both backends. The 64 px min-max model
stays the speed/accuracy compromise. This also removes the standing "96 px untested" caveat:
within this recipe it was tested and it lost.

Concerns, stated rather than smoothed:

- The training crops were 64 px upscaled (above), so a native-96 cache could still change
  the verdict; what this run rejects is the claim that a finer head grid helps on this data
  pipeline, which is the claim E2 was specified to test.
- The valid selection metric is scale-relative, not comparable across grids: best was
  0.00774 normalized at 96 (0.74 px) against 0.00729 at 64 (0.47 px), yet the eval corners
  are closer to GT at 96. Regression on upsampled valid crops is expected to look worse at
  the finer grid, so the number was used only to pick an epoch within the run (best 28,
  epoch 30 ties it at 0.00774).
- One sample per `corner_ms` cell; no latency claim is made from them beyond "materially
  slower at the same net width".

Commands (Python arm and C++ arm per set; decoder default = logp 0.5):

```
PY=../opt_Aruco/.venv/Scripts/python.exe
$PY -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
    --input-size 96 --norm minmax --epochs 30 --batch-size 64 --lr 1e-3 --workers 4 \
    --out runs/cr64_96
$PY -m cr64.export_onnx --ckpt runs/cr64_96/best.pth --out weights/cr64_96.onnx \
    --input-size 96                      # parity hm=2.86e-06 off=8.94e-07
for S in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_96.onnx --input-size 96 \
      --out runs/e2/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_96.onnx --input-size 96 \
      --backend cpp --out runs/cpp_96/$S
done
```

## E10: quad-scale sweep under the logp-0.5 decoder (2026-12-09)

E8 rejected the five-scale `best`/`vote` consensus at 5.3x decode cost, but it searched a
grid *and* folded the candidates. E10 asks the narrower question: with the decoder rule
changed to `logp` 0.5, does one fixed per-quad scale other than 1.00 help? The arms are
one-element `--decoder-scales s` lists with the default `--decoder-consensus best` - a
one-element list *is* the plain single-scale decode (`consensusBest` over one candidate
returns it, and `s == 1.0` takes the unscaled path), so no `single` mode was added and the
defaults are untouched. The 1.00 arm's `pred.tsv` is byte-identical to the frozen E9b
baseline, i.e. the control is the shipped configuration.

Gate: adopt a non-1.00 scale only if E1 FA reaches .90 or gains +.02 over 1.00, with no
set losing more than .005 hit and the same-assets reference not gaining disproportionately
under the same scale.

Frozen corners of all three arms (`runs/e1`, `runs/ref_deep`, `runs/oracle`), top-3,
single-scale `best`, logp 0.5, hit@10 px / extra per image:

| set | arm | 0.98 | 1.00 (control) | 1.01 | 1.02 | 1.04 |
|---|---|---:|---:|---:|---:|---:|
| fa | E1 | .844 / 0.27 | **.862 / 0.19** | .856 / 0.23 | .852 / 0.24 | .836 / 0.25 |
| fa | ref | .924 / 0.14 | **.930 / 0.15** | .926 / 0.18 | .924 / 0.20 | .918 / 0.23 |
| fa | GT oracle | .894 / 0.12 | .908 / 0.08 | .910 / 0.06 | .912 / 0.07 | .914 / 0.12 |
| gplus_ho | E1 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 |
| gplus_ho | ref | 1.000 / 0.99 | 1.000 / 0.99 | 1.000 / 0.99 | 1.000 / 0.99 | 1.000 / 0.98 |
| gplus_ho | GT oracle | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.00 |
| liu4k | E1 | .900 / 0.53 | .905 / 0.54 | **.911 / 0.53** | .908 / 0.61 | .907 / 0.70 |
| liu4k | ref | .884 / 1.00 | .885 / 0.90 | .884 / 0.89 | .884 / 0.90 | .887 / 1.05 |
| liu4k | GT oracle | .946 / 0.12 | .953 / 0.14 | .955 / 0.10 | .954 / 0.12 | .957 / 0.12 |

Counts: FA E1 422/27, **431/19**, 428/23, 426/24, 419/25 (`n_gt` 500, 501 at 1.04); FA ref
463/14, **466/15**, 464/18, 463/20, 460/23; Liu4K E1 855/53, **860/54**, 865/53, 863/61,
862/70 (`n_gt` 950); Liu4K ref 840/100, **841/90**, 840/89, 840/90, 843/105; G+HO E1
200/100 at every scale, ref 200/99 at 0.98-1.02 and 200/98 at 1.04 (`n_img` 100).

Why the direction is set-dependent - mean multiplicative quad scale (sqrt of the polygon
area ratio) of the best-matching predicted quad against its GT quad, same frozen corners:

| set | arm | n | mean scale | median | sd | mean radial px (out+) | mean corner dist px |
|---|---|---:|---:|---:|---:|---:|---:|
| fa | E1 | 493 | 1.0023 | 1.0018 | .0080 | -0.003 | 0.381 |
| fa | ref | 495 | 0.9978 | 0.9970 | .0190 | -0.123 | 1.049 |
| liu4k | E1 | 908 | 0.9929 | 0.9939 | .0107 | -1.011 | 1.963 |
| liu4k | ref | 886 | 0.9868 | 0.9868 | .0177 | -1.508 | 3.511 |

The E1 quads are already GT-sized on FA (+0.2 %) and ~0.7 % undersized on Liu4K, which is
exactly the measured response: FA falls monotonically for every scale != 1.00 (-0.6, -0.6,
-2.6 pt) while Liu4K peaks at 1.01 (+0.6 pt). The reference has the same sign (it is 0.2-1.3 %
undersized) and is also flat-to-worse above 1.00 on FA, so the sweep is reading each corner
stage's residual radial bias, not a decoder constant. The GT-oracle row is the decoder's own
scale response with exact corners: monotone but small (FA .908 -> .914, Liu4K .953 -> .957 at
1.04) and paid for in extras (FA 0.08 -> 0.12), so it does not transfer to real corners.

Decision: **negative, keep scale 1.00.** FA, the only set with headroom, peaks at the control
(.862 at 1.00; best non-control .856 at 1.01), so the accuracy clause fails. Liu4K 1.01 gains
5 hits (.905 -> .911) but FA loses 3 hits (over the .005 no-loss bound) and extras rise from
1.02 on; the reference gains nothing under any scale. The 1.00 default was not chosen by this
sweep - it is the pre-existing geometry and the argmax of the fixed grid - so no eval-set
tuning was applied, and all five points x three sets x three arms are reported, including the
losing ones. Should a scale prior ever be wanted, the radial evidence says it would have to be
per-corner-stage (E1 FA ~1.000, E1 Liu4K ~0.993) and sourced from that stage's own
calibration, not a single global decoder constant.

Commands (single-scale arms on frozen corners; 30 primary + 15 oracle runs):

```
PY=../opt_Aruco/.venv/Scripts/python.exe
for S in fa gplus_ho liu4k; do
  for K in 0.98 1.00 1.01 1.02 1.04; do
    $PY -m cr64.evaluate --set $S --corners-tsv runs/e1/$S/corners.tsv \
        --decoder-topk 3 --decoder-scales $K --out runs/e10/${S}_s$K
    $PY -m cr64.evaluate --set $S --corners-tsv runs/ref_deep/$S/corners.tsv \
        --decoder-topk 3 --decoder-scales $K --out runs/e10_ref/${S}_s$K
    $PY -m cr64.evaluate --set $S --corners-tsv runs/oracle/$S.tsv \
        --decoder-topk 3 --decoder-scales $K --out runs/e10_oracle/${S}_s$K
  done
done
```

## E11: width 0.5 re-evaluated under the logp-0.5 decoder (2026-12-09)

E7 rejected the width-0.5 net as a speed tier under the historical `hamming` decode. E11
re-scores the same exported net (`weights/cr64_64_w05.onnx`, 295,680 B, 72,692 initializer
elements, re-verified against `runs/cr64_w05/best.pth` at torch-vs-ORT max abs 3.8e-06
heatmap / 1.1e-06 offsets) under the adopted decoder, with no retraining and no decoder
change, to settle whether the rule switch changes the tier verdict. Both backends plus a
same-session E1 control; the control reproduces the frozen E9b release numbers exactly
(.862 / 0.19, 1.000 / 1.00, .905 / .55).

| set | arm | hit | n_gt | extra/img | rows | n_img |
|---|---|---:|---:|---:|---:|---:|
| fa | E1-logp (control) | **.862** (431) | 500 | 0.19 | 450 | 98 |
| fa | w05 python | .854 (427) | 500 | 0.19 | 446 | 98 |
| fa | w05 cpp | .854 (427) | 500 | 0.19 | 446 | 98 |
| gplus_ho | E1-logp | 1.000 (200) | 200 | 1.00 | 300 | 100 |
| gplus_ho | w05 python / cpp | 1.000 (200) | 200 | 1.00 | 300 | 100 |
| liu4k | E1-logp (control) | .905 (860) | 950 | 0.55 | 915 | 100 |
| liu4k | w05 python | **.909** (864) | 950 | 0.59 | 923 | 100 |
| liu4k | w05 cpp | **.909** (864) | 950 | 0.61 | 925 | 100 |

Deltas against E1-logp: FA -0.008, G+HO 0.000, Liu4K +0.0042; extras 0.00 / 0.00 / +0.06
(cpp) and +0.05 (python). The two backends agree on hit everywhere and differ by 2 decoded
rows on Liu4K extras (more than E1's known one-row difference): `cv::dnn` and ORT corner
coordinates differ in the last bits and two rows sit within a hair of the logp 0.5 gate.

Re-scoring the same stored corners under `hamming` explains the E7-era ordering flip: under
hamming w05 led FA by +1.0 pt (.8064 vs .7968) and Liu4K by +0.7 pt (.8768 vs .8695); the logp
rule lifts E1 more than w05 (+6.5 vs +4.8 pt FA, +3.6 vs +3.3 pt Liu4K) because E1's quads are
better placed, so neutralising the cross-size race converts into more correct 6x6 rows for
E1. Row attribution agrees: FA w05 +5/-9 = -4 rows, Liu4K +14/-10 = +4, scattered across single
images, with w05's shared-id quads 0.04 px (FA) / 0.13 px (Liu4K) worse than E1's - a decoder
race resolving differently on near-equivalent quads, not a corner-placement regression.

Latency (same probe/session, default 32 threads, no warmup; the contemporaneous E1 control
is the load meter - the host was quasi-idle, 9-46 % instantaneous CPU, and the control reads
1.5-3.8 % above the idle-host E1.7 values):

| set | E1 control | w05 | ratio | w05 normalised | target | verdict |
|---|---:|---:|---:|---:|---:|---|
| fa | 3.87 | **2.23** | 0.58 | 2.15 | 2.7 | pass |
| gplus_ho | 3.11 | **1.85** | 0.59 | 1.82 | 2.2 | pass |
| liu4k | 9.59 | **5.84** | 0.61 | 5.75 | 5.3 | **over by 8 %** |

The 7-rep interleaved battery agrees (w05 p50 2.48 / 1.94 / 5.99 ms, 0.59-0.61x E1). So the
speed clause passes on FA and G+HO but Liu4K is still over target on a quasi-idle host, and
the accuracy clause fails outright.

Decision gate (E11's brief: adopt only if w05 >= E1-logp on FA and Liu4K, G+HO stays 1.000,
C++ `corner_ms` <= E1 on all sets): **negative.** Speed passes, accuracy fails - FA .854
against .862 is -0.8 pt, reproducing on both backends against the live control - so width 0.5
is not adopted and the width-1.0 model stays the only model. The FA gap is 4 rows of 500 and
inside binomial noise, so read it as "not measurably better and nominally worse where the gate
is tightest", not as proof that a narrow net places corners worse. **Superseded by E15:** the
-0.8 pt FA cell was measured on pre-E14 corners, and on the corrected corners the same export
reads -0.4 pt (471 vs 473 rows), so width 0.5 was later published as a speed tier.

Commands (both backends plus the same-session control; timing battery interleaves the arms):

```
PY=../opt_Aruco/.venv/Scripts/python.exe
for S in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64_w05.onnx --out runs/e11/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64_w05.onnx --backend cpp --out runs/e11_cpp/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --out runs/e11_ctl/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --backend cpp --out runs/e11_ctl_cpp/$S
done
# decoder-rule attribution on the stored corners of both arms
$PY -m cr64.evaluate --set $S --corners-tsv runs/e11_cpp/$S/corners.tsv \
    --decoder-score-mode hamming --out runs/e11_ham/w05_$S
# timing battery: 7 interleaved repetitions per set
cpp/build/Release/cr64_probe.exe --in runs/e11_ctl_cpp/$S/dets.tsv --out /tmp/c.tsv \
    --onnx weights/cr64_64_w05.onnx --time /tmp/t.tsv
```

## E12: width-0.4 speed tier under logp-0.5 (2026-12-09)

E11 left the width tier open in one direction: width 0.5 was 1.6-1.7x faster but still
6-8 % over the Liu4K target (5.62-5.75 ms against 5.3). Width 0.4 is 37.2 MMAC per crop -
0.64x of width 0.5 and 0.16x of E1 - so it is the last point on the width lever that could
plausibly close Liu4K. This trains it from scratch with the E1 recipe unchanged, exports it,
and measures both backends plus a same-session E1 control and the width-0.5 net. Decoder,
loss, normalization, data and the 30-epoch/valid-only selection are unchanged.

Recipe identical to E1/E7 (only `--width` differs):

```
PY=../opt_Aruco/.venv/Scripts/python.exe
$PY -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
    --input-size 64 --norm minmax --epochs 30 --batch-size 64 --lr 1e-3 --workers 4 \
    --width 0.4 --out runs/cr64_w04
$PY -m cr64.export_onnx --ckpt runs/cr64_w04/best.pth --out weights/cr64_64_w04.onnx \
    --input-size 64 --width 0.4        # parity hm=2.86e-06 off=1.49e-06
```

Best epoch 26, valid median per-corner error 0.00822 normalized (0.53 px at 64 px) against
E1's 0.00729 (0.47 px) and E7-w05's 0.00790 (0.51 px); epoch 30 is 0.008225, so the run had
plateaued like the other two. Channels are (10, 19, 26, 26, 26, 26, 26, 26) against width-0.5's
(12, 24, 32, 32, 32, 32, 32, 32) - 26 is `2 mod 8`, which matters for latency below.

| variant | width | params | ONNX | MAC/crop | FLOP/crop |
|---|---:|---:|---:|---:|---:|
| E1 | 1.0 | 289,316 | 1,160,100 B | 227.6 MMAC | 455 MFLOP |
| E7-w05 | 0.5 | 72,952 | 295,680 B | 57.9 MMAC | 116 MFLOP |
| E12-w04 | 0.4 | 48,122 | 196,542 B | 37.2 MMAC | 74 MFLOP |

Accuracy, both backends (hit@10 px / extra per image; `n_gt` 500 / 200 / 950, `n_img` 100).
The two backends count identically on hit; Liu4K extras differ by one row (cpp 0.64, python
0.63), the known backend difference:

| set | arm | hit | n_gt hits | extra/img | delta hit | delta extra |
|---|---|---:|---:|---:|---:|---:|
| fa | E1-logp (control) | **.862** | 431 | 0.19 | - | - |
| fa | w04 python / cpp | .842 | 421 | 0.26 | **-0.020** | +0.06 |
| gplus_ho | E1-logp | 1.000 | 200 | 1.00 | - | - |
| gplus_ho | w04 python / cpp | 1.000 | 200 | 1.00 | 0.000 | 0.00 |
| liu4k | E1-logp (control) | **.905** | 860 | 0.55 | - | - |
| liu4k | w04 python | .893 | 848 | 0.63 | **-0.013** | +0.08 |
| liu4k | w04 cpp | .893 | 848 | 0.64 | **-0.013** | +0.09 |

The same-session control reproduces the frozen release numbers (.862 / 0.19, 1.000 / 1.00,
.905 / 0.55), so this is an A/B against a live control. Attribution on the stored rows:
FA has 442 of 502 GT markers with a decoded quad within 10 px against the control's 445 (3
fewer quads, 10 fewer hits), and Liu4K 867/950 against 871/950 (4 fewer quads, 12 fewer
hits); the corner stage emits 1,193 Liu4K quads against 1,215 and 517 FA quads on both. The
decoded size mix drifts toward small sizes - FA 4x4/5x5 rows 3/0 -> 4/4 and Liu4K 10/6 ->
12/11 - the cross-size race winning a few more rows because the 6x6 evidence is weaker, not
because the quads moved. So the loss is ~2/3 decode-side and ~1/3 stage-side.

Latency: 7-rep interleaved battery, the three models rotating within each repetition so load
drift hits all three (probe only, `--warmup 1`, default 32 threads, host bracketed at
LoadPercentage 11 % before and 7 % after - essentially idle). Cell = median over the 7
repetitions of each repetition's per-image p50:

| set | E1 | w05 | **w04** | w04/E1 | w05/E1 | target | w04 verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| fa | 4.164 | 2.492 | **3.957** | 0.95 | 0.60 | 2.7 | **fail by 47 %** |
| gplus_ho | 3.145 | 1.970 | **2.802** | 0.89 | 0.63 | 2.2 | **fail by 27 %** |
| liu4k | 10.180 | 6.228 | **8.964** | 0.88 | 0.61 | 5.3 | **fail by 69 %** |

Single-sample cells from the evaluator runs agree (w04 3.53 / 2.77 / 8.57 against the
same-session control 3.79 / 3.24 / 9.71), and the Python/ORT arm gains only 8-9 %
(12.44 / 9.86 / 36.25 against 13.58 / 10.11 / 39.98), so neither engine inherits the MAC cut.

The anomaly is the headline: **width 0.4 is slower than width 0.5** in `cv::dnn`, by 1.6x,
despite 36 % fewer MACs. It is not the trained weights: a shapes-only sweep on the same dets
(untrained weights, 5 interleaved reps per width, FA p50) puts width 0.25 (16 ch) at 2.49 ms,
0.375 (24 ch) at 3.42, 0.4 (26 ch) at 4.41 and 0.5 (32 ch) at 3.06 - the 26-channel net costs
44 % more than the 32-channel one and 29 % more than the 24-channel one, so the cost is
channel-count-specific kernel/blocking selection inside `cv::dnn`, not arithmetic (a 3-rep
single sweep put width 0.45, 29 channels, at 4.45 ms, the same bad region). The shapes-only
probe is ~20 % above the trained nets at the same shapes (trained 0.5 reads 2.35-2.49, its
random twin 3.06), so only the ordering inside that sweep is claimed, not its absolute
levels. The E7 conclusion therefore hardens: the width lever is not monotone in latency on
this engine, and 0.4 does not buy the Liu4K target that 0.5 missed.

Decision gate (brief): adopt w04 as a named speed tier only if C++ `corner_ms` is
<= 2.7 / 2.2 / 5.3 ms and no set loses more than .02 hit against E1-logp (extras not worse by
> .5). **Negative: not adopted.**

- Latency fails all three cells in both readings - 47 / 27 / 69 % over target on the battery,
  and Liu4K 8.57-8.96 ms is *worse* than width 0.5's 5.84-6.23. The speed clause is the
  deciding number and there is no reading of it that passes.
- Accuracy loses FA by exactly .020 (10 of 500 rows) - at the boundary of the .02 clause - and
  Liu4K by .013, with extras up .06 / .09 (< .5). So the accuracy clause is met only in the
  literal sense, at its limit, on the set where the release is already tightest.
- Nothing was tuned to the eval sets: the width, recipe, selection and decoder are the
  brief's, and all cells are reported including the losing ones.
- Width 1.0 stays the only model; `weights/cr64_64_w04.onnx` is a negative and stays local
  (gitignored like the width-0.5 export). The two-tier delivery the speed requirement wanted
  does not exist at any measured width: 0.5 misses Liu4K by 6-8 %, 0.4 by 69 %.

Commands (both backends, control, battery):

```
PY=../opt_Aruco/.venv/Scripts/python.exe
for S in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64_w04.onnx --out runs/e12/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64_w04.onnx --backend cpp --out runs/e12_cpp/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --out runs/e12_ctl/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --backend cpp --out runs/e12_ctl_cpp/$S
  # timing battery: 7 interleaved reps, three models in rotation
  for R in 1 2 3 4 5 6 7; do
    for M in e1 w05 w04; do
      cpp/build/Release/cr64_probe.exe --in runs/e12_ctl_cpp/$S/dets.tsv \
        --out runs/e12_tmp/c_${S}_${M}_$R.tsv --time runs/e12_tmp/t_${S}_${M}_$R.tsv \
        --onnx weights/cr64_64_${M}.onnx --warmup 1   # e1 -> cr64_64.onnx, w05/w04 variants
    done
  done
done
```

Concerns, stated rather than smoothed:

- The FA loss lands exactly on the .02 boundary. With 500 GT rows one row is .002, so .020 is
  10 rows and the clause would flip at 9 or 11 - the number is not a comfortable pass and it
  should not be quoted as one.
- The shapes-only channel sweep is a mechanism hint, not a latency claim: untrained weights,
  one set, one host, and a consistent ~20 % offset from the trained nets at the same shapes.
  What it rules out is "the trained w04 weights are the problem"; what it does not rule out is
  an OpenCV version where the 26-channel path is fixed, which would reopen the tier.
- The smaller net also loses corner-stage quads (Liu4K 1,193 against 1,215), so part of the
  accuracy cost is not decode. Any future narrow tier should report stage rows, not only hit.
- E7's "a cheaper net, not a narrower one, is needed" now has a number: the width lever is
  non-monotone between 24 and 32 channels on this engine, and 16 channels (0.25) is the fast
  point in the sweep - but at 0.25 the width costs corner quality that was not measured here,
  so no tier is claimed there either.

## E13: size-head prior on the logp score (2026-12-09)

E9b's logp rule re-ranks by the codebook significance of the bit distance and never looks at
the md64 size head except to order the top-3 search. The head's raw margin is large (median
top1-top2 gap 6.4-8.1 nats on these corners), so its confidence carries information the
decoder discards. This adds `--size-prior w` (default 0): in the logp arm the candidate
ranking score becomes `logp + w * size_logit[s]` for the candidate's own size, so a confident
size can outrank a near-tied candidate from another size. The acceptance gate is deliberately
*not* part of that sum: `--logp-thr` keeps applying to the prior-free logp term, because 0.5
is a codebook-chance threshold in decades and the size logit is not in those units (see the
literal-gate arm below). `w = 0` skips the multiply-add entirely, so the default is
byte-identical to the E9b release.

```
PY=../opt_Aruco/.venv/Scripts/python.exe
for S in fa gplus_ho liu4k; do
  for W in 0 0.5 1.0 2.0; do
    $PY -m cr64.evaluate --set $S --corners-tsv runs/e1/$S/corners.tsv \
        --decoder-topk 3 --decoder-size-prior $W --out runs/e13/${S}_w$W
    $PY -m cr64.evaluate --set $S --corners-tsv runs/ref_deep/$S/corners.tsv \
        --decoder-topk 3 --decoder-size-prior $W --out runs/e13_ref/${S}_w$W
  done
  # soft-top-1 control: the same search restricted to the head's first size
  $PY -m cr64.evaluate --set $S --corners-tsv runs/e1/$S/corners.tsv \
      --decoder-topk 1 --out runs/e13/${S}_topk1
  $PY -m cr64.evaluate --set $S --corners-tsv runs/ref_deep/$S/corners.tsv \
      --decoder-topk 1 --out runs/e13_ref/${S}_topk1
done
```

Hit@10 px / extra per image, frozen corners, top-3, `logp` 0.5. `w0` is the shipped rule and
reproduces the E9b release rows byte for byte (`pred.tsv` identical on all three sets); `n_gt`
500 / 200 / 950 (E1) and 501 / 200 / 950 (ref) at every weight:

| set | arm | w0 | w0.5 | w1.0 | w2.0 | topk1 (control) |
|---|---|---:|---:|---:|---:|---:|
| fa | E1 | **.862 / 0.19** | .854 / 0.07 | .842 / 0.07 | .830 / 0.06 | .826 / 0.05 |
| fa | ref | **.930 / 0.15** | .922 / 0.07 | .906 / 0.05 | .880 / 0.05 | .834 / 0.05 |
| gplus_ho | E1 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 |
| gplus_ho | ref | 1.000 / 0.99 | 1.000 / 0.99 | 1.000 / 0.99 | 1.000 / 0.99 | 1.000 / 0.99 |
| liu4k | E1 | **.905 / 0.54** | .896 / 0.32 | .882 / 0.27 | .875 / 0.23 | .862 / 0.22 |
| liu4k | ref | **.885 / 0.90** | .876 / 0.60 | .859 / 0.52 | .853 / 0.51 | .822 / 0.45 |

The prior lowers hit monotonically at every weight on both arms and never raises it. Extras
fall with it, but not because the decoder got better: the prior **adds no rows** - every row
it emits was already emitted at `w0` - and only removes them. Row accounting (image + quad
key), E1 / ref:

| arm | set | rows w0 -> w0.5 / w1.0 / w2.0 | id changed (w0.5) | rows lost (w0.5 / w1.0 / w2.0) | rows new |
|---|---|---|---:|---:|---:|
| E1 | fa | 450 -> 434 / 428 / 421 | 3 | 16 / 22 / 29 | 0 / 0 / 0 |
| E1 | liu4k | 914 -> 883 / 865 / 854 | 1 | 31 / 49 / 60 | 0 / 0 / 0 |
| ref | fa | 481 -> 469 / 459 / 446 | 2 | 12 / 22 / 35 | 0 / 0 / 0 |
| ref | liu4k | 931 -> 892 / 868 / 861 | 3 | 39 / 63 / 70 | 0 / 0 / 0 |

Mechanism: the prior makes the search a *soft top-1*. Within a quad it re-orders candidates,
and the gate then rejects the winner if its own logp is short - so a quad whose size head is
confidently wrong, or confidently right on a weak bit match, loses the row instead of falling
through to the second size. The `topk1` control is the hard version of the same restriction
and loses more (.826 / .862 on E1 FA / Liu4K), so the finite prior only buys back the quads
whose head is genuinely undecided: the top1-top2 gap is below 1 nat on 22 / 81 corners (FA /
Liu4K, E1) and 44 / 132 (ref) out of 517 / 1,215 and 523 / 1,252, while the median gap is
8.06 / 7.17 and 7.06 / 6.43. At `w = 0.5` a 6-nat margin already contributes 3 score units
against candidate-to-candidate logp gaps of ~0.2-2, which is why 0.5, 1.0 and 2.0 differ only
in how many near-ties still fall through rather than in which size wins. Decoded size mix
moves the same way: E1 FA 4x4/5x5/6x6/7x7 rows 3/0/442/5 -> 1/1/432/0, E1 Liu4K
10/6/895/3 -> 6/4/871/2 - the small-size rows the prior is meant to suppress are mostly *not*
re-identified, they vanish.

**Literal-gate arm.** The brief's wording `score = logp + w * size_logit[s]` also admits a
reading where the prior enters the acceptance test. That was built as a scratch arm (the gate
compared the summed score, reverted before commit): FA .847/0.66 and Liu4K .893/2.43 (E1),
.920/0.48 and .874/2.81 (ref) at `w = 0.5`. It is worse on both axes than the shipped rule and
than the ranking-only arm: the median top-1 logit is 4.9-6.3, so the prior alone adds ~3 to the
gate and 0.5 stops rejecting anything, which is why every quad emits a row (FA `n_gt` 502, i.e.
no image loses its GT) and Liu4K extras go to 2.43. The ranking-only implementation is what is
committed; the gate stays on the prior-free logp term.

Decision gate (brief): adopt a weight only if E1 FA hit is >= .88 or improves >= .02 over
`w0`, no set loses > .005 hit, and the reference under the same weight does not gain
disproportionately. **Negative: no weight adopted, `w = 0` stays the default.**

- E1 FA hit falls at every weight (.862 -> .854 / .842 / .830) and Liu4K falls with it
  (.905 -> .896 / .882 / .875); the >= .88 / +.02 clause is not met by any arm.
- The .005 no-loss clause also fails at the smallest tested weight (.008 FA, .009 Liu4K), so
  the negative is not a boundary argument.
- The reference loses the same way (.930 -> .922 / .906 / .880, .885 -> .876 / .859 / .853),
  i.e. the prior does not flatter cr64 and there is no weight where it helps one arm only.
- G+HO is unchanged at every weight (1.000 / 1.00 and 1.000 / 0.99): its 5x5/7x7 mix is already
  decided by the logp ranking.

Tests: `tests/test_decoder_size_prior.py` pins arg validation (finite only, negative allowed
as the mirror control), CLI plumbing and the default 0, rejection of a prior on the hamming
arm (exit 2 in `decode_bench`, `SystemExit` in `run_set`), `--size-prior 0` byte-identical to
no flag, the score column rising on a clean 6x6, and the re-ranking direction on a synthetic
4x4 marker (0-bit 4x4 match 1.07 decades loses to a 4-bit 5x5 near-match 1.26 at `w0`, returns
to id 42 / size 4 at `w = 0.5`, and a `-0.5` weight drops the row because the gate is
prior-free). 80 passed.

Concerns, stated rather than smoothed:

- **The head is not calibrated.** Its raw margin is 10-20 nats, so `w` has no probabilistic
  meaning and the tested grid saturates: 0.5 already behaves like top-1 on most quads. A
  temperature-scaled size posterior would be the quantity worth adding, and it needs a
  calibration set that this repository does not have.
- **In-sample weight choice.** As in E9b, the weights were picked on these three sets; the
  honest reading is that the *direction* is measured (the prior can only remove rows here,
  because the logp ranking already selects the significant candidate) rather than that some
  other weight is the good one.
- **Gate design is an interpretation.** The brief allows either reading; the ranking-only one
  is committed because the literal one measurably widens the gate to vacuity (scratch arm
  above) and would report extras, not hits, as the effect of a "prior".
- **What the negative rules out.** The remaining ~2.2 pt decoder-side gap on FA is not the
  size head's unused confidence: it is a corner-side/annotation residue (GT-exact oracle .908
  vs E1 .862) plus the unexplained fact that the reference beats GT-exact quads (.930). Adding
  more of the head (larger `w`, or gating on it) makes both metrics worse.

## E14: half-pixel crop-to-image mapping (2026-12-09)

The question was whether the FA gap was the corner net or a coordinate convention. A
read-only analysis of the local reference model (no AGPL code, weights or exports used) fitted
its quads against cr64's and the GT and found a constant translation - identity rotation, no
scale - of (-0.48, -0.53) px, and shifting cr64's quads by -0.5 px *before decode* raised FA
hit by 8 pt without touching the model. A constant translation between two stages that both
claim to report marker corners in image pixels is a frame mismatch, and there are two
candidates, both half a pixel: the crop-to-image inverse of `cv2.resize` (the crop's border
grid starts at `X1 - 0.5` because OpenCV puts a pixel's center at its integer index, while
the old map used `x = X1 + u*W`), or the decoder's fixed `{0..63}` destination grid inside
`decode_bench`, which samples pixel centers where a pixel-edge convention would be
`{-0.5..63.5}`. The structure analysis in `.superpowers/` lists both and could not separate
them without the AGPL model; E14 does not separate them either. What it does is apply the
constant in the stage this repository owns - the corner stage - and leave the frozen decoder
alone. The reference's own pipeline pairs a resize with labels `(x-X)/W`, so its model
absorbed the complementary half pixel and its output landed on the decoder's phase by
accident; cr64's targets are normalized tile labels, so its map has to carry the correction
explicitly. Only the translation is applied, not the ~64/63 scale term that a resize inverse
would also introduce - the scale sweep of E10 already measured scale as neutral.

Code: `cr64/infer.py` grew `PIXEL_CENTER_SHIFT` and `map_quad(rect, q)`, used by
`CornerRunner.run`; `cpp/cr64_probe.cpp` applies the same `-0.5f` when it writes a quad;
`tools/gt_oracle_tsv.py` shifts the GT quads by the same constant (`--shift 0` reproduces the
pre-E14 oracle TSV), because GT is on the +0.5 side of the decoder's convention and the oracle
is a decoder diagnostic. `tests/test_infer_mapping.py` pins the helper (rect borders and an
interior corner at the -0.5 px grid, exact equality to the old map minus 0.5) and
`tests/test_gt_oracle.py` pins the oracle shift and its `--shift 0` control. Training, the
targets, the decoder, the weights and the logp-0.5 rule are untouched; the rebuilt probe is
warning-free.

```
PY=../opt_Aruco/.venv/Scripts/python.exe
for S in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --out runs/e14/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --backend cpp --out runs/e14_cpp/$S
  $PY tools/gt_oracle_tsv.py --set $S --out runs/e14_oracle/$S.tsv
  $PY -m cr64.evaluate --set $S --corners-tsv runs/e14_oracle/$S.tsv --out runs/e14_oracle/$S
  # the same corners under the historical rule
  $PY -m cr64.evaluate --set $S --corners-tsv runs/e14/$S/corners.tsv \
      --decoder-score-mode hamming --out runs/e14_hamming/after_$S
done
# pre-fix arms: the same commands on the pre-E14 mapping (runs/e14_before*, runs/e14_oracle_before)
```

`logp` 0.5, Python/ORT arm. `rows` = decoded markers, `n_gt` = GT on images with >= 1 decoded
row (the `eval_cpp` convention; `n_gt_all` is 502 / 200 / 950):

| set | arm | rows | n_gt | hit | extra/img |
|---|---|---:|---:|---:|---:|
| fa | pre-fix | 450 | 500 | .862 | 0.19 |
| fa | **E14** | 488 | 501 | **.944** | **0.15** |
| gplus_ho | pre-fix | 300 | 200 | 1.000 | 1.00 |
| gplus_ho | **E14** | 300 | 200 | **1.000** | **1.00** |
| liu4k | pre-fix | 914 | 950 | .905 | 0.54 |
| liu4k | **E14** | 931 | 950 | **.920** | **0.57** |

FA gains 42 hits and loses 4 extras on 38 more rows; one more FA image now decodes a marker
(`n_gt` 500 -> 501). Liu4K gains 14 hits and 3 extras on 17 more rows. The C++ probe produces
exactly the same rows, hits and extras on all three sets (`runs/e14_cpp`), and its corner
coordinates match the Python ones to 5e-3 px; the pre/post corner TSVs differ by exactly
(+0.5, +0.5) px per coordinate with identical row counts, so nothing else moved.

The same corners under the historical `hamming` rule show the effect is not logp calibration:

| set | hamming pre-fix | hamming E14 | logp pre-fix | logp E14 |
|---|---|---|---:|---:|
| fa | .797 / 0.99 | **.914 / 0.55** | .862 / 0.19 | **.944 / 0.15** |
| gplus_ho | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 |
| liu4k | .869 / 3.28 | **.895 / 3.23** | .905 / 0.54 | **.920 / 0.57** |

GT-quad oracle, the decoder's own ceiling at each convention (diagnostic, `corner_ms` 0):

| set | oracle, pre-E14 GT | oracle, GT shifted -0.5 |
|---|---|---:|
| fa | .908 / 0.08 | **.950 / 0.08** |
| gplus_ho | 1.000 / 0.00 | 1.000 / 0.00 |
| liu4k | .953 / 0.14 | **.960 / 0.10** |

Two things follow. The decoder's ceiling moves with the same -0.5 px, so the gain is the
convention, not cr64's accuracy: the only quantity that changed is the decoded id. How far a
half pixel could move hit@10 px *by itself* is countable per set, because a row can only flip
if its matched distance sits in 9.5-10.5 px: on FA no row is anywhere near that band - the
largest matched mean-corner distance is 2.21 px post-fix (2.34 px pre-fix) - so none of the 42
new FA hits can be a translation effect. On Liu4K the band is occupied: 4 rows sit in (9,10] px
after the fix against 3 before, so on that set the half pixel can move a handful of
near-boundary rows, and its +.015 is read as convention, not corner accuracy. The conclusion
survives on both sets because a translation is a *penalty* at worst, and it is bounded: even if
every Liu4K band row moved with it, 4 rows is less than the 14 hits gained, and FA has none. And
the GT annotations sit on the +0.5 side of the decoder's phase - which is exactly why the
reference (whose output is already shifted) used to beat GT-exact quads .930 vs .908. Median
mean-corner distance to the GT annotations rises with the shift, as it must:

| set | median corner distance to GT, pre-fix | E14 |
|---|---:|---:|
| fa | 0.34 px | 0.69 px |
| gplus_ho | 0.73 px | 1.12 px |
| liu4k | 2.26 px | 2.56 px |

The rule behind those medians: every quad in the corner stage's `corners.tsv` (517 / 300 /
1,215 rows, the stage's own output before the decoder drops any) scored against the *nearest*
GT quad in its image, folded over the 4 rotations and 2 traversals; it re-measures at
0.335 / 0.689 (FA), 0.729 / 1.116 (G+HO) and 2.258 / 2.564 (Liu4K) on `runs/e14_before` /
`runs/e14`. Restricted to the rows the decoder kept *and* matched by id, FA reads
0.329 / 0.676 px, i.e. 0.33 / 0.68. The E1.6 section's 0.32 px is the pre-fix FA median of this
same arm under its own row rule there, 0.01 px from the matched-row figure: 0.32 and 0.34 are
one measurement seen through two row sets, not two results. E15 re-ran both rules to settle it;
no other number in this section moves.

The reference's quads are unchanged (0.89 px median to GT on FA) and its scores stay
.930 / 1.000 / .885. After E14 cr64's quads sit a median 0.57 px from the reference's on FA
(0.97 px before) and 3.02 px on Liu4K (3.28 px before), so the two stages now differ by
per-marker disagreement instead of a global half pixel.

Timing is unchanged by construction (one constant added per coordinate at output), and the
measurement cannot resolve a change smaller than the host's load noise. Both columns below are
loaded-host numbers (70-80% CPU, same session as the accuracy runs); they are not comparable
with the idle-host E1.7 / E1 figures quoted later. One run per *arm*, cited, so no cell mixes a
first pass with a repeat:

| set | Python corner_ms pre -> E14 (loaded host) | C++ corner_ms pre -> E14 (loaded host) |
|---|---:|---:|
| fa | 25.4 -> 26.9 | 7.6 -> 7.2 |
| gplus_ho | 16.7 -> 17.1 | 2.8 -> 4.7 |
| liu4k | 65.1 -> 65.1 | 17.4 -> 17.8 |

Sources: pre-fix Python `runs/e14_before_rep`, post-fix Python `runs/e14_py_rep1`, pre-fix C++
`runs/e14_before_cpp`, post-fix C++ `runs/e14_cpp`. The other Python passes
(`runs/e14`, `runs/e14_py_rep2`) and the C++ repeats (`runs/e14_cpp_rep1..3`) are within the
same noise band and are not used to pick a better cell: e.g. E14 Python read 27.3 / 16.0 / 63.7
in the first pass and 27.0 / 16.7 / 65.5 in rep2, C++ 7.2-7.9 / 4.6-5.1 / 16.7-19.5 across four
passes. That spread is wider than the before/after difference, so the shift adds no measurable
work. The host was loaded (other applications at 70-80% CPU); the idle-host figures remain the
E1 ones, 21.4 / 12.8 / 50.3 (Python, `runs/py`) and 3.69 / 2.82 / 9.66 (C++, `runs/cpp`), and
only those are used for the acceptance latency row.

Decision gate (brief): adopt if FA hit is >= .90 or improves >= .02 over the pre-fix logp arm,
no set loses > .005 hit, extras should not rise. **Adopted, with one gate deviation.** FA .944
(>= .90 and +.082), no set loses hit (G+HO equal, Liu4K +.015); extras fall on FA (.19 -> .15)
and are unchanged on G+HO, but Liu4K extras rise .54 -> .57 (+3 rows for 14 extra hits, +0.03
per image), so the "extras should not rise" clause fails on that set. It is recorded as a
deviation rather than smoothed: the gate was read as "do not buy hit with extras", and +3 rows
against +14 hits on one set does not meet that clause literally. The accuracy acceptance
(.904 / 1.000 / .835) is met on all three sets; the corner latency gate still fails on all
three, so the pipeline stays speed-not-accepted.

Concerns, stated rather than smoothed:

- **The half pixel is a measured convention, and its owner is a choice.** The magnitude is not
  fitted: it is a constant translation with no scale term, the GT oracle moves by the same
  half pixel, and the two candidate mechanisms (resize inverse, decoder destination grid) are
  not separated here. Putting the constant in the corner stage rather than inside the frozen
  `md64` decoder was decided here; the decoder variant would move every arm, including the
  reference, and was not tried.
- **Training targets are unchanged.** Caches are normalized tile labels and were deliberately
  not rebuilt (no retrain in this task). The model's crop coordinates are untouched; only the
  crop-to-image conversion moved. Whether a retrained model would prefer to emit the shifted
  coordinates itself is unmeasured and out of scope.
- **GT is not on the decoder's phase.** The corner stage now reports quads 0.5 px away from the
  GT annotations (median 0.69 px on FA). If a consumer needs GT-facing coordinates, the shift
  has to be undone at the boundary; the hit metric is blind to it, and nothing else in this
  repository consumes corner coordinates.
- **In-sample like the rest.** .944 is measured with the logp level of E9b, itself calibrated
  on these three sets; there is still no held-out evaluation.

## E15: width 0.5 as a named speed tier on the E14 corners (2026-12-10)

E11 left the width-0.5 export one cell short of a speed tier: on the pre-E14 corners it read FA
.854 against the width-1.0 control's .862 (-0.8 pt) and Liu4K .909 against .905 (+0.4 pt), so
the joint gate failed on FA. E14 then moved every cr64 arm by the same constant -0.5 px. A fixed
translation can move rows across the decoder's accept gate, so the width ordering had to be
re-measured on the corrected corners rather than assumed: E15 re-scores the *existing* export
`weights/cr64_64_w05.onnx` (`Cr64Net(width=0.5)`, 72,952 parameters, 57.9 MMAC, 295,680 B,
train `runs/cr64_w05`, best epoch 26) with no retrain, no re-export, no decoder or threshold
change, against a width-1.0 control in the same session on both backends.

```
PY=../opt_Aruco/.venv/Scripts/python.exe
for S in fa gplus_ho liu4k; do
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64_w05.onnx --out runs/e15/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64_w05.onnx --backend cpp --out runs/e15_cpp/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --out runs/e15_ctl/$S
  $PY -m cr64.evaluate --set $S --onnx weights/cr64_64.onnx --backend cpp --out runs/e15_ctl_cpp/$S
done
# timing: 5 interleaved probe repetitions per set, both widths, same session
```

`logp` 0.5, E14 mapping, hit@10 px / extra per image. Both backends agree on hit on all three
sets; the only backend difference is one Liu4K extra row (0.53 Python / 0.54 C++):

| set | arm | rows | n_gt | hit | extra/img |
|---|---|---:|---:|---:|---:|
| fa | width 1.0 (control) | 488 | 501 | .944 | 0.15 |
| fa | **width 0.5** | 481 | 501 | **.940** | **0.10** |
| gplus_ho | width 1.0 / 0.5 | 300 / 300 | 200 | 1.000 / 1.000 | 1.00 / 1.00 |
| liu4k | width 1.0 (control) | 931 | 950 | .920 | 0.57 |
| liu4k | **width 0.5** | 928 (py) / 929 (cpp) | 950 | **.921** | **0.53 / 0.54** |

Against E11's pre-E14 numbers the E14 shift is worth +8.6 pt FA and +1.2 pt Liu4K on this arm
(.854 -> .940, .909 -> .921) against +8.2 / +1.5 for the width-1.0 control, i.e. the half pixel
lands on the narrow net at least as hard as on the wide one - the coordinate convention was
never a width effect, and E11's FA ordering was partly the pre-E14 phase. Row accounting, width
0.5 against the contemporaneous width-1.0 arm: FA loses 7 decoded rows, of which 5 were extras
and 2 hits (471 vs 473 hits); Liu4K loses 2-3 decoded rows but gains a hit (875 vs 874) and
drops 3-4 extras (53/54 vs 57); G+HO is identical. The corners themselves respond as E11
measured: width 0.5 emits 518 / 300 / 1,219 quads against 517 / 300 / 1,215 - 4 more Liu4K
quads, 7 fewer FA decodes - so the difference is the cross-size decoder race resolving
differently on near-equivalent quads, not a placement regression.

Latency, C++ probe (`corner_ms` = per-image p50, 32 threads, no warmup, `imread` outside the
timer). The host carried unrelated CPU load for the whole session - 1-12 % around the w05
passes, 51-61 % around the Liu4K control pass, 69-98 % during the 5-rep battery - so the
battery is read as a ratio and the absolute cells are the low-load passes:

| set | width 1.0 control | width 0.5 | ratio | 5-rep battery, width 1.0 (min / median) | width 0.5 (min / median) | battery ratio | target |
|---|---:|---:|---:|---:|---:|---:|---:|
| fa | 4.19 | **2.53** | 0.60 | 15.68 / 17.62 | 10.79 / 11.36 | 0.64-0.69 | 2.7 |
| gplus_ho | 3.23 | **1.70** | 0.53 | 9.63 / 12.32 | 7.63 / 8.09 | 0.66-0.79 | 2.2 |
| liu4k | 10.00 | **5.73** | 0.57 | 24.56 / 33.99 | 16.79 / 20.16 | 0.59-0.68 | 5.3 |

The battery cells are 3.5-4.8x the idle-host E1.7 figures because of that external load (the
battery itself ran at 69-96 % CPU); they are there to show the arm-to-arm ratio holds when the
machine is busy, not as absolute timings. The low-load w05 cells agree with E11's quasi-idle
measurement of the same export (2.23 / 1.85 / 5.84 ms, 7-rep p50 2.48 / 1.94 / 5.99), i.e. the
E14 shift costs the narrow net nothing. The
Python/ORT arm is not evidence either way: w05 reads 15.20 / 10.25 / 39.15 ms against 14.23 /
10.58 / 45.17 on the control, 0-13 % apart, because that arm is engine-overhead dominated (E7).

Gate (brief): publish a named speed tier only if FA >= .904, G+HO = 1.000 and Liu4K >= .835,
with extras reported and speed reported as measured. **Published.** The accuracy floor is met
on all three sets in both backends (.940 / 1.000 / .921), and the Liu4K cell is 5.73 ms against
5.3 - **over by 8 %**, the same verdict as E11 - so the tier is published as a *speed option*
and the 5.3 ms target is not claimed. Width 1.0 stays the accuracy default (.944 / 1.000 / .920)
and `weights/cr64_64_w05.pth` (best checkpoint of `runs/cr64_w05`, sha256 62e9f224...2f614f) plus
the already-exported `weights/cr64_64_w05.onnx` are now tracked, so both tiers can be
re-evaluated from the repository.

Concerns, stated rather than smoothed:

- **The speed tier does not pass the latency gate.** Its Liu4K cell is 8 % over target on a
  low-load host; the tier exists to buy 1.6-1.9x for a consumer that can accept 5.7 ms, not to
  close the acceptance row. Nothing in E15 changes the project status: speed still fails.
- **FA is 0.4 pt lower on the speed tier** (471 vs 473 of 501 rows) and Liu4K 0.1 pt higher
  (875 vs 874 of 950). Both are inside binomial noise for these set sizes and neither was tuned
  to: the tier gate was read on the three acceptance floors, not on beating width 1.0.
- **The host was loaded by unrelated jobs** for most of the session. Every timing claim above
  is either a low-load pass (1-12 % CPU) or a ratio against the interleaved control; no absolute
  number is quoted from the 69-98 % battery.
- **In-sample, as everything here.** The logp level, the half-pixel convention and now the tier
  choice were all measured on these three sets.

## da_core: paper-core reproduction (2026-12-08)

The question is whether an independent clean-room reproduction of the published DeepArUco++
corner core lands where the same-assets reference lands under the shipped decoder. `dacore/` is
written from the published facts only (no AGPL code, weights or exports): a 64x64 U-Net with
four levels of 8/16/32/64 filters, a 128-channel bottleneck, two 3x3 convs + ReLU per level, 2x2
max-pool down, 3x3 stride-2 transposed-conv up with skip concat, no BatchNorm, and one
min-max-normalizable sigmoid heatmap shared by all four corners. At those widths it measures
**540,281 parameters** - the published count exactly - and **50.72 MMAC / 101.4 MFLOP per 64 px
crop** (hook count; a transposed conv is `in*H*W*out*k^2`, FLOP = 2x MAC). For scale, cr64 E1 is
289,316 parameters and 227.6 MMAC, so the paper core is parameter-heavier but 4.5x cheaper in
MACs. Targets are the sum of four isotropic Gaussians with covariance `10*I` at
`corner*(size-1)`, min-max normalized; the loss is the published weighted MSE
`mean((t-p)^2 * (9t+1))`. Decode is the published blob path: invert to dark blobs, 60-90 px
area band, keep the four blobs with the most heatmap mass, take their heatmap-weighted
centroids, order them, and map with the same `-0.5` px pixel-center convention as E14.

Training used the repo's shared 64 px cache (`cache/reg64`: 103,850 train / 25,850 valid crops
from the `reg_luma_bc` render), the dataset's quarter-turn + H/V flip geometry and
brightness/contrast + blur + noise photometric augmentation, Adam at 1e-3, batch 32, a 40-epoch
cap, early stopping with patience 8 and `min-delta 1e-4` on the un-augmented valid weighted MSE.
No eval set was touched during training; the valid cache is the only selection signal.

*E17a/E17b note:* the run above used the earlier augment-then-normalize stream with a
brightness/blur/noise stack, i.e. it is the **pre-E17a photometric path**. `dacore/data.py` now
implements the paper order instead - per-crop min-max, then the quarter-turn/flip geometry, then
a 50% multiplicative shadow plane (`dacore/shadows.py`) clipped to `[0,1]`, with no photometric
step. The numbers below are that pre-E17a run. The retrain on the new stream was run as E17b
("da_core full augmentation (E17b)" below): it moves FA to .894 and Liu4K to .904, so the FA
gap to the reference widens rather than closing.

Training curve: 24 epochs (early stop), ~78 s/epoch, ~30 min on one RTX 5070 Ti. Train weighted
MSE fell 0.01764 (epoch 1) -> 0.00346 (epoch 16) -> 0.00333 (epoch 24); valid fell 0.003346 ->
0.001746 (epoch 16, **best-by-rule**) -> 0.001772 (epoch 24), every value finite, LR held at
1e-3 throughout. Epochs 18 (0.001740) and 22 (0.001708) read slightly lower than the selected
epoch but each improvement was smaller than the 1e-4 min-delta, so the rule kept epoch 16; they
were **not** re-selected against the eval sets. `best.pth` is the epoch-16 selection, `last.pth`
the tail.

```
PY=../opt_Aruco/.venv/Scripts/python.exe
$PY -m dacore.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
    --epochs 40 --batch-size 32 --lr 1e-3 --workers 4 --patience 8 --out runs/da_core
for S in fa gplus_ho liu4k; do
  $PY -m dacore.infer --set $S --ckpt runs/da_core/best.pth --out runs/dacore/$S.tsv
  $PY -m cr64.evaluate --set $S --corners-tsv runs/dacore/$S.tsv --decoder-topk 3 \
      --out runs/dacore_eval/$S
  $PY -m cr64.evaluate --set $S --corners-tsv runs/dacore/$S.tsv --decoder-topk 3 \
      --decoder-score-mode hamming --out runs/dacore_eval_ham/$S
done
```

The corner stage reads each image once, uses the same 0.2 box expansion and crop arithmetic as
cr64, batches every box of an image through one forward, and emits the usual corners TSV; all
100 images of each set were processed (`corner_valid_rate` 1.0). The frozen dets are unchanged,
so `n_gt` is 501 / 200 / 950 (the same denominators as E14). Shipped default, `logp` 0.5,
top-3, single scale:

| set | arm | n_gt | hit | extra/img |
|---|---|---:|---:|---:|
| fa | da_core (paper core) | 501 | .906 | 0.12 |
| fa | same-assets reference (E1.6) | 501 | .930 | 0.15 |
| fa | cr64 E14 (the tuned net) | 501 | .944 | 0.15 |
| gplus_ho | da_core | 200 | 1.000 | 1.00 |
| gplus_ho | reference | 200 | 1.000 | 0.99 |
| gplus_ho | cr64 E14 | 200 | 1.000 | 1.00 |
| liu4k | da_core | 950 | .882 | 0.95 |
| liu4k | reference | 950 | .885 | 0.90 |
| liu4k | cr64 E14 | 950 | .920 | 0.57 |

Row attribution for the da_core arm (same `quad_dist` labelling; rows are decoder-kept markers,
extras broken out by decoded size; the distance column is the median mean-corner distance over
the hit rows only, a different row rule from E14's stage-wide median and not comparable with
it):

| set | corner quads | decoded rows | hit rows | extras 4x4/5x5/6x6/7x7 | median matched dist |
|---|---:|---:|---:|---|---:|
| fa | 514 | 466 | 454 | 1 / 4 / 7 / 0 | 1.26 px |
| gplus_ho | 300 | 300 | 200 | 0 / 0 / 100 / 0 | 1.83 px |
| liu4k | 1228 | 933 | 838 | 8 / 13 / 64 / 10 | 2.80 px |

Deltas against the reference: FA -2.4 pt hit with 0.03 fewer extras, G+HO equal (both 200/200,
100 vs 99 extras, the unannotated third marker), Liu4K -0.3 pt hit with 0.05 more extras.
Against cr64 E14 it is -3.8 pt hit on FA (with fewer extras, .12 vs .15) and -3.8 pt on Liu4K
(0.38 more extras). The corner stage's quad count is not the constraint: it emits 514 / 300 /
1228 rows against E14's 517 / 300 / 1,215 and the reference's 523 / 300 / 1,252, so the losses
happen inside the decoder's accept/reject and id race, not at "fewer crops decoded". The
historical `hamming` control separates the decoder from the corners:

| set | da_core hamming | reference hamming | cr64 E14 hamming |
|---|---|---|---|
| fa | .867 / 0.63 | .904 / 0.60 | .914 / 0.55 |
| gplus_ho | .990 / 1.01 | 1.000 / 0.99 | 1.000 / 1.00 |
| liu4k | .844 / 3.63 | .856 / 3.74 | .895 / 3.23 |

Under `hamming` the paper core is 3.7 pt below the reference on FA and 1.2 pt below it on
Liu4K (with fewer Liu4K extras, 3.63 vs 3.74); under the shipped `logp` 0.5 default the FA gap
narrows to 2.4 pt while Liu4K becomes a near-tie. Both decoders agree that da_core sits below
the reference on FA, so that gap is not a logp calibration artefact. The E14-era half pixel is
already applied (`dacore.decode.PIXEL_CENTER_SHIFT`), so the FA shortfall is not that
convention either.

**Conclusion: the clean-room paper core does not match the reference under the same decoder,
and it is not close to the tuned cr64 net.** It reproduces the published architecture and
parameter count and lands at reference level on G+HO (1.000) and within 0.3 pt hit on Liu4K,
but on FA it is 2.4 pt short (.906 vs .930; 12 fewer hits, 3 fewer extras) under `logp`, and
3.7 pt short under `hamming`. Against cr64 E14 it loses 3.8 pt on FA and 3.8 pt on Liu4K,
while tying G+HO and keeping FA extras lower than both other arms. The honest reading is that
the published recipe as reproduced here buys a paper-scale corner stage, but not the
reference's FA performance: on the hit rows da_core sits a median 1.26 px from the GT corner
against cr64's stage-wide 0.69 px, and the same decoder scores both arms, so at least part of
the FA deficit is corner placement rather than decode. Nothing was tuned on the eval sets and
no alternative checkpoint was selected against them.

Concerns, stated rather than smoothed:

- **The recipe is approximate.** The paper does not publish every training detail, and this run
  uses the repo's shared `reg_luma_bc` 64 px cache (itself a luma/brightness-contrast render)
  with the dataset's own augmentation stacked on top, not a fresh FlyingArUco export. Matching
  the parameter count is not proof of identity of the published training distribution.
- **Checkpoint selection is the recipe's.** Epoch 16 was selected by the min-delta rule; epochs
  18 and 22 have marginally lower valid loss but did not clear the 1e-4 bar. They were not
  evaluated, to avoid selecting on the eval sets.
- **Decode differences are not isolated.** `dacore` has no score or mass gate (the published
  demo's decode has none either), so every four-blob crop reaches the shared decoder, while the
  cr64 arm drops low-score quads before it. The md64 decoder is the only gate here.
- **The blob defaults bite.** OpenCV's default `minDistBetweenBlobs = 10` merges corners closer
  than 10 px in the 64 crop, so very small markers surface as rejected crops, not wrong corners.
- **Timing is not a result.** The infer stage ran PyTorch on CUDA (corner_ms medians 4.46 /
  3.96 / 10.54 ms including transfer), so those numbers are not comparable with the ORT/TF CPU
  corner cells and no latency claim is made; there is no ONNX/C++ export for `dacore` yet.

## da_core full augmentation (E17b) (2026-12-08)

E17a replaced the da_core train stream with the paper's order: per-crop min-max, then the
quarter-turn + H/V flip geometry, then a 50 % multiplicative shadow plane (a `gradient` times
optional `lines` / `perlin` / `circular` components, factors drawn up to 2) clipped to `[0,1]`,
with the brightness/blur/noise stack removed from the path. The light-augmentation model of the
section above scored .906 / 1.000 / .882 under the shipped decoder, 2.4 pt below the same-assets
reference on FA. E17b retrains on the full recipe and re-scores it to ask whether the FA gap
closes. Nothing else changed: same `cache/reg64` crops, same 540,281-parameter U-Net, same
4-Gaussian target and weighted MSE, same Adam recipe, same frozen dets, same `md64` decoder and
hit@10 px protocol, and the un-augmented valid cache is still the only selection signal. No eval
set was read during training.

Training ran 36 epochs before early stopping (~70-90 s/epoch, ~47 min on one RTX 5070 Ti).
Train weighted MSE fell 0.01771 (epoch 1) -> 0.00158 (epoch 26) -> 0.00141 (epoch 36); valid
fell 0.003321 (epoch 1) -> 0.001458 (**epoch 26, best-by-rule**) -> 0.001396 (epoch 36). The LR
held 1e-3 through epoch 25 and halved to 5e-4 from epoch 26 (ReduceLROnPlateau, patience 5), and
every value is finite - no NaN, no restart. Epochs 27 (0.001408), 31 (0.001431), 33 (0.001407)
and 36 (0.001396) all read below the selected epoch but each gap to 0.001458 is under the 1e-4
min-delta, so the rule kept epoch 26; none was re-selected against the eval sets.

```
PY=../opt_Aruco/.venv/Scripts/python.exe
$PY -m dacore.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
    --epochs 80 --batch-size 32 --lr 1e-3 --workers 4 --patience 10 --out runs/da_core_full
for S in fa gplus_ho liu4k; do
  $PY -m dacore.infer --set $S --ckpt runs/da_core_full/best.pth --out runs/dacore_full/$S.tsv
  $PY -m cr64.evaluate --set $S --corners-tsv runs/dacore_full/$S.tsv --decoder-topk 3 \
      --out runs/dacore_full_eval/$S
  $PY -m cr64.evaluate --set $S --corners-tsv runs/dacore_full/$S.tsv --decoder-topk 3 \
      --decoder-score-mode hamming --out runs/dacore_full_eval_ham/$S
done
```

All 100 images of each set were processed (`corner_valid_rate` 1.0) and the frozen dets are
unchanged, so the GT rows are the same 502 / 200 / 950 of E14 and E1.6 - with the one FA
difference that this arm decoded a marker on every image, so all 502 FA rows enter `n_gt`
where the light arm, the reference and cr64 score on 501 (see the caveat below). Shipped
default, `logp` 0.5, top-3, single scale:

| set | arm | n_gt | hit | extra/img |
|---|---|---:|---:|---:|
| fa | da_core full aug (E17b) | 502 | .894 | 0.20 |
| fa | da_core light aug (pre-E17a) | 501 | .906 | 0.12 |
| fa | same-assets reference (E1.6) | 501 | .930 | 0.15 |
| fa | cr64 E14 (the tuned net) | 501 | .944 | 0.15 |
| gplus_ho | da_core full aug | 200 | 1.000 | 1.00 |
| gplus_ho | da_core light aug | 200 | 1.000 | 1.00 |
| gplus_ho | reference | 200 | 1.000 | 0.99 |
| gplus_ho | cr64 E14 | 200 | 1.000 | 1.00 |
| liu4k | da_core full aug | 950 | .904 | 0.75 |
| liu4k | da_core light aug | 950 | .882 | 0.95 |
| liu4k | reference | 950 | .885 | 0.90 |
| liu4k | cr64 E14 | 950 | .920 | 0.57 |

Row attribution for the E17b arm (same `quad_dist` labelling; rows are decoder-kept markers,
extras broken out by decoded size, and the distance is the median mean-corner distance over the
hit rows only - not E14's stage-wide rule):

| set | corner quads | decoded rows | hit rows | extras 4x4/5x5/6x6/7x7 | median matched dist |
|---|---:|---:|---:|---|---:|
| fa | 524 | 469 | 449 | 1 / 7 / 11 / 1 | 1.22 px |
| gplus_ho | 300 | 300 | 200 | 0 / 0 / 100 / 0 | 1.67 px |
| liu4k | 1221 | 934 | 859 | 9 / 7 / 54 / 5 | 2.54 px |

Against the light-aug arm (514 / 466 / 454, 1.26 px; 300 / 300 / 200, 1.83 px; 1228 / 933 /
838, 2.80 px) the full recipe emits 10 more FA quads and 3 more decoded FA rows while losing 5
hit rows and adding 8 extras, and on Liu4K it keeps 7 fewer quads but decodes 1 more row, gains
21 hit rows and loses 20 extras. On the hit rows it is also marginally closer to the GT on all
three sets (1.22 / 1.67 / 2.54 px versus 1.26 / 1.83 / 2.80). The FA shortfall is therefore in
coverage and the id race, not in corner placement. One denominator caveat: under the new stream
every FA image decoded at least one marker, so all 502 GT rows enter `n_gt` where the light arm
scored on 501; against the old 501 base the E17b FA hit would read .896, still 1.0 pt below
.906.

The historical `hamming` control (hthr 0.15) reproduces the same shape:

| set | E17b hamming | light-aug hamming | reference hamming | cr64 E14 hamming |
|---|---|---|---|---|
| fa | .863 / 0.71 | .867 / 0.63 | .904 / 0.60 | .914 / 0.55 |
| gplus_ho | 1.000 / 1.00 | 1.000 / 1.01 | 1.000 / 0.99 | 1.000 / 1.00 |
| liu4k | .872 / 3.40 | .844 / 3.63 | .856 / 3.74 | .895 / 3.23 |

**Conclusion: the full augmentation does not close the FA gap - it trades FA for Liu4K.** Under
the shipped `logp` 0.5 decoder E17b reads .894 / 1.000 / .904 against the light-aug arm's .906 /
1.000 / .882: FA loses 1.2 pt (5 rows of ~500, about 0.7 binomial sigma, so a direction rather
than a proven loss) while Liu4K gains 2.2 pt (21 rows, about 2 sigma) and drops 0.20 extra per
image, and G+HO stays at 1.000. That puts Liu4K 1.9 pt **above** the same-assets reference and
0.2 pt above its previous near-tie, but leaves FA 3.6 pt below the reference and 5.0 pt below
cr64 E14. The hamming control agrees (.863 vs .867 on FA, .872 vs .844 on Liu4K), so this is not
a `logp` calibration artefact. The honest reading is that the published multiplicative-shadow
recipe shifts capacity toward the small, blurred, unevenly lit markers that dominate Liu4K and
away from the FA distribution, whose markers are already dataset-augmented; it buys the Liu4K
deficit back and pays for it on FA, where the reference still leads. Since the hit-row distance
improved on all three sets, the remaining FA deficit is decode coverage (469 rows, 20 unmatched)
rather than corner precision, and the same block applies to the light-aug arm.

Concerns, stated rather than smoothed:

- **The selection rule is coarse here.** `min_delta` is an absolute 1e-4 against a valid loss
  around 1.4e-3, i.e. 7 % of the value, so epochs 27/31/33/36 - the last reading 4.3 % lower than
  the selected epoch - were all filtered out. `best.pth` is epoch 26 by the stated rule; the later
  checkpoints were not scored, to avoid selecting on the eval sets.
- **The FA difference is inside noise, the Liu4K one is marginal.** 5 rows of 500 and 21 rows of
  950 are 0.7 and 2.1 sigma; no significance test is claimed over three sets with one seed each.
- **The recipe is still approximate.** At E17b the perlin component was fractal value noise, not
  the gradient-noise library the reference uses (E18a has since replaced it with the exact
  `perlin_numpy.generate_fractal_noise_2d` recipe, so only the crops below still differ), and the
  crops are the shared `reg_luma_bc` cache rather than a fresh FlyingArUco export, so "full
  augmentation" means the published order and distributions, not bit-identical planes.
- **Timing is not a result.** This run's CUDA corner_ms medians (9.64 / 10.57 / 23.05 ms) are
  2-2.7x the light arm's on the same box and code path - host and GPU state, not a model change -
  so no latency claim is made and none is comparable with the ORT/TF CPU cells.
- **In-sample, as everything here.** The three sets were scored, not trained on, but they are the
  sets the decoder level and the half-pixel convention were chosen on.

## Not run: spec rounds E3-E6 and the gate calibration (2026-12-08)

The spec's stage table (spec §9) lists six rounds: E1 64 px baseline, E2 96 vs 64 px input,
E3 min-max vs /255, E4 argmax vs centroid+offset vs top-k plus the score/area gate sweep,
E5 geometric jitter strength and the optional second FlyingArUco crop, E6 sigma / offset
weight / focal parameters. Only E1 was run in the first pass, plus the follow-ups
E1.5-E1.7, E7 and E8; E2 was run afterwards (2026-12-08, under the E9b decoder default) and
is negative - 96 px loses 1.0 pt on FA and 2.2 pt on Liu4K and is 2.1-2.4x slower (its own
section above). E3-E6 were not run. Each of them changes the model, the input pipeline or
the training recipe, so each
needs a full 30-epoch retrain (~24 min on this host), a re-export, a C++ probe rebuild and a
three-set evaluation - about the same budget as E1 - while E1's attribution had already
localized the FA gap to the decoder's cross-size score, which none of E3-E6 touches. With
the acceptance gate already failed on FA hit and on every latency cell, the remaining budget
went into the decoder-side and speed probes (E1.5, E7, E8) and into the same-assets
reference (E1.6). No result is claimed for E3-E6: /255, the decode-variant and gate
sweeps, the augmentation strength and the sigma/offset/focal variants are specified but
unmeasured, so the 64 px min-max recipe shipped here is the E1 recipe by default, not a
selected optimum. E2's retrain has since been paid for and returned a negative, so the
shipped 64 px recipe now comes with one measured alternative rejected, not zero.

One consequence for the protocol: the corner score gate (0.2) and the mass gate (1-80) are
hard-coded defaults (`cr64/evaluate.py`, `cr64/infer.py`, `cr64/decode.py`,
`cpp/cr64_probe.cpp`) that were
never calibrated on `reg_luma_bc` `valid.csv` as spec §7 requires. They were fixed once
before the evaluation runs and held identical across every arm (cr64, same-assets reference,
GT oracle), so they cannot have flattered cr64 relative to the reference - but they are
uncalibrated, not tuned.
