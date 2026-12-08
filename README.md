# cr64: clean-room ArUco corner model

**Status: accuracy ACCEPTED, speed NOT ACCEPTED (2026-12-10, E15 two-tier weights).**
Measured against the same-assets reference, cr64 clears the accuracy acceptance gate
(.904 / 1.000 / .835) on all three sets and now leads the reference on FA and Liu4K; it still
fails the corner-latency gate on all three sets and stays +0.01 extra/img above the reference
on G+HO. This repository publishes the model, the measurements and the remaining failure; it
does not claim DeepArUco parity on speed. Two weight tiers ship: **width 1.0 is the accuracy
default** and **width 0.5 is a named speed tier** (E15) that holds the accuracy gate and is
1.6-1.9x faster, but is still over the Liu4K latency target.

Independent Apache-2.0 corner stage for ArUco markers, written from scratch. It contains
no DeepArUco code, weights, ONNX exports or post-processing: the architecture, losses,
decoder, export and evaluation are all implemented here. It is trained only on CC-BY-4.0
data (FlyingArUco v2 / `reg_luma_bc`, Zenodo 10.5281/zenodo.14053985), and DeepArUco
appears only as a measured reference score in `docs/experiments.md`. Dataset images are
not redistributed; see `NOTICE` and `assets/ASSETS.md`.

## Model

- Input: 64x64 BGR crop around a detection box, per-crop min-max normalized.
- Output: 4-channel corner heatmap at 64x64 plus 8 sub-cell offset channels.
- Crop-to-image mapping: pixel centers, `x = X1 + u*W - 0.5` (`cr64.infer.map_quad`, the same
  shift in `cpp/cr64_probe.cpp`); the missing half pixel was E14.
- Decode/corner gate: per-channel peak, mass gate, four-peaks-or-reject, geometry check.
- Size: 289,316 parameters, 227.6 MMAC (455 MFLOP) per crop, ONNX 1,160,100 B, opset 17.
- Weights: `weights/cr64_64.onnx` (OpenCV `cv::dnn` / ONNX Runtime) and
  `weights/cr64_64.pth` (PyTorch checkpoint, 1,177,717 B, best epoch 27 of 30).
- Speed tier (E15): `weights/cr64_64_w05.onnx` / `weights/cr64_64_w05.pth`,
  `Cr64Net(width=0.5)`, 72,952 parameters, 57.9 MMAC, ONNX 295,680 B - same input, same
  normalisation, same decoder; see the two-tier table below.

## Acceptance (accuracy met, speed not met)

Protocol: the frozen `assets/dets` boxes, the same `md64` C++ decoder
(`assets/decoder/md64_dict.onnx`), hit@10 px (decoded id in the GT set and mean corner
distance <= 10 px). `n_gt` counts only images with at least one decoded row (the `eval_cpp`
convention), so a failing corner stage cannot dilute the hit rate; the unconditional count
is `n_gt_all`. The reference is the DeepArUco corner stage re-scored on the same
frozen dets, decoder and protocol (E1.6); the historical `.904 / 1.000 / .835` is not the
comparison. Both columns are decoded with the shipped default, the codebook-calibrated
`logp` score at `--logp-thr 0.5` (E9b); the same-assets reference is not scored by an older
rule. cr64's corners are the E14 mapping (pixel-center `-0.5` px), the reference's are
unchanged because its own output already sits on the decoder's phase (E14).

| set | same-assets DeepArUco | cr64 (E14 corners) | verdict |
|---|---:|---:|---|
| FA hit | .930 | .944 | lead |
| G+HO hit | 1.000 | 1.000 | equal |
| Liu4K hit | .885 | .920 | lead |
| FA extra | 0.15 | 0.15 | equal |
| G+HO extra | 0.99 | 1.00 | +0.01, annotation floor |
| Liu4K extra | 0.90 | 0.57 | better |
| C++ corner_ms FA/G+/Liu | 2.7/2.2/5.3 | 3.69/2.82/9.66 | fail |

The acceptance targets are FA hit >= .904, G+HO hit >= 1.000, Liu4K hit >= .835 and the
three latency cells: every accuracy cell is met (.944 / 1.000 / .920) and every latency
cell fails. The E14 session ran on a loaded host (70-80% CPU) and the table below quotes one
run per cell, not a pick of the best repeat: C++ corner_ms 7.6 -> 7.2 / 2.8 -> 4.7 /
17.4 -> 17.8 (`runs/e14_before_cpp` -> `runs/e14_cpp`) and Python/ORT 25.4 -> 26.9 /
16.7 -> 17.1 / 65.1 -> 65.1 (`runs/e14_before_rep` -> `runs/e14_py_rep1`). The spread across
repeats of the same arm (C++ FA 4.6-7.9 ms, G+HO 2.9-5.1 ms) is wider than the before/after
difference, which is what "load noise" means here - the shift adds no work. The idle-host
figures in the acceptance table are the E1.7 / E1 measurements (`runs/py`, `runs/cpp`).

## Two tiers

Both tiers decode with the shipped `logp` 0.5 rule on the same E14 mapping and were measured
in one session (E15). **Width 1.0 stays the accuracy default**; width 0.5 is a speed option:

| tier | weights | FA hit / extra | G+HO hit / extra | Liu4K hit / extra | C++ corner_ms FA/G+/Liu |
|---|---|---:|---:|---:|---|
| accuracy (default) | `weights/cr64_64.onnx` / `.pth`, width 1.0 | .944 / 0.15 | 1.000 / 1.00 | .920 / 0.57 | 3.69 / 2.82 / 9.66 (E1.7, idle host) |
| speed | `weights/cr64_64_w05.onnx` / `.pth`, width 0.5 | .940 / 0.10 | 1.000 / 1.00 | .921 / 0.53 | 2.53 / 1.70 / 5.73 (E15) |

The speed tier holds the accuracy gate (.940 / 1.000 / .921), costs 2 hits on FA (471 vs 473
of 501) and gains 1 on Liu4K (875 vs 874 of 950), and drops 5 FA extras. It is 1.6-1.9x faster
on `cv::dnn`, but its Liu4K cell is 5.73 ms against the 5.3 ms target - over by 8 %, the same
conclusion as E11's 5.75-5.84 ms - so it is a speed *option* for a consumer that can spend the
margin, not a speed acceptance. The w05 Python/ORT arm is 0-13 % apart from the control (slower
on FA, faster on Liu4K) because that arm is engine-overhead dominated, so the tier claim is the
C++ path.

The decoder rule is not what separates the two arms under either corner convention. On the
pre-E14 corners, the historical `hamming` rule scores .904 / .60 against cr64's .797 / .99 on
FA and .856 / 3.74 against .869 / 3.28 on Liu4K. After the E14 fix only cr64 moves - the
reference's corners are unchanged, because its own output already sat on the decoder's phase -
and cr64 leads under `hamming` too (.914 / .55 on FA, .895 / 3.23 on Liu4K), while the switch
from `hamming` to `logp` lifts cr64 FA +3.0 pt (against the reference's +2.6 pt) - but the logp
level is calibrated on these three sets, so .944 is an in-sample number, not a held-out one.

The Python/ORT arm fails its latency target as well: corner_ms 21.4 / 12.8 / 50.3 against
the reference's 9.8 / 7.5 / 17.3 on an idle host. C++ hit and extra/img match the Python arm
exactly on all three sets.

## Attribution

- The FA loss was a half-pixel coordinate convention between the corner stage and the
  decoder, not the corner net. The reference's quads sat a constant (-0.48, -0.53) px from
  cr64's and from the GT (identity rotation, no scale), and shifting cr64's quads by -0.5 px
  before decode lifts FA .862 -> .944 and Liu4K .905 -> .920 while FA extras fall, under
  `logp` 0.5 *and* under the historical `hamming` rule (.797 -> .914 FA). The crop-to-image map
  now uses the pixel-center convention, `x = X1 + u*W - 0.5`, instead of `x = X1 + u*W`; the
  half pixel is either the resize inverse (the crop's border grid starts at `X1 - 0.5`
  because OpenCV puts a pixel's center at its integer index) or the decoder's fixed
  `{0..63}` destination grid - a structure analysis could not separate the two without the
  reference model, and E14 does not either. It applies the constant in the stage this project
  owns and leaves the frozen decoder untouched. The reference model absorbed the complementary
  half pixel in its own training pipeline, which is why its output already sat on the
  decoder's phase and the GT-exact oracle sat below it.
- The GT annotations are on the other side of that convention: after the fix cr64's quads are
  a median 0.69 px from GT (FA) instead of 0.34 px (every corner-stage quad against its nearest
  GT quad, `runs/e14_before` vs `runs/e14`; 0.33 px before if restricted to decoded rows matched
  by id), while the shifted GT oracle rises from .908 to .950. A half pixel is small against the
  10 px tolerance but not literally inert: a row can only flip if its distance sits in
  9.5-10.5 px, and on FA no row is above 2.21 px post-fix (2.34 pre), so none of the 42 new FA
  hits can be a translation effect, while on Liu4K 4 rows sit in (9,10] px post-fix against 3
  pre, so there the half pixel can move a handful of near-boundary rows. The gain is
  decode-side, and the same shift applied to the oracle proves the effect is the convention
  rather than cr64's corner accuracy. The reference's corners stay at .930 / .885 because they
  are already on the decoder's phase (E14).
- The decoder-side work that preceded this is still what the shipped rule rests on. The
  historical `hamming / s^2` score is compared across marker sizes with no per-size
  calibration, so a 1-2 bit 4x4 near-match could beat the correct 6x6 id (E1, E1.6, E8);
  scoring each candidate by the codebook-calibrated significance of its bit distance (E9)
  fixed the re-ranking but the a-priori `p < 1e-3` level cost 1.9 pt of FA hit. E9b calibrated
  that level to 0.5 (no 4x4 candidate short of an exact match, 6x6 out to 6 bits) and made it
  the default: FA .797 -> .862 with extras .99 -> .19, Liu4K .869 -> .905 with extras
  3.28 -> 0.54, G+HO unchanged. Those were measured on the pre-E14 corners; the rule itself is
  unchanged, and on the corrected corners it scores .944 / 1.000 / .920.
- What is left of the reference gap is now the reverse of the E1 picture: cr64 leads the
  reference by 1.4 pt on FA and 3.5 pt on Liu4K, ties on G+HO hit, matches its FA extras
  (.15) and beats its Liu4K extras (.57 vs .90). G+HO extras stay at 1.00 against 0.99, the
  annotation floor (the unannotated third marker of E1). Feeding the md64 size head's
  confidence back into the score as a prior does not move any of this: every tested weight
  loses hit on both arms (E13).
- The speed gap is compute-bound, not overhead-bound: 84-87% of C++ `corner_ms` is the
  single batched `cv::dnn` forward (86% of the pre+forward+decode split), and every
  thread/winograd/batching knob was measured - none closes it (E1.7). A width-0.5 net cuts
  the arithmetic 3.9x and is 1.6-1.9x faster, but still misses the Liu4K target under every
  reading (E7, E11, E15) - it closes all but the last 8 %, and a width-0.4 net is 1.6x
  *slower* than width 0.5 on `cv::dnn`, its 26-channel convs costing more than either 24 or 32
  channels (E12) - so the width lever is measured out at 1.6-1.9x and the shipped speed tier
  is width 0.5, not a passing speed gate.

## Not accepted: what is missing

Accuracy is met on all three sets, but the speed gate is not: C++ corner_ms 3.69 / 2.82 /
9.66 against 2.7 / 2.2 / 5.3, and the Python/ORT arm misses its targets too. The published
width-0.5 tier is 1.6-1.9x faster and holds accuracy, but still lands 8 % over the Liu4K cell
(E15); the narrower 0.4 variant is slower still on `cv::dnn` (E12), and the thread, winograd and
batching knobs were measured out in E1.7, so the remaining 8 % is not reachable with any lever
measured here - it needs quantization or a different engine, neither of which this task ran.
Two accuracy caveats stay open. First, both the logp acceptance level (E9b) and the
half-pixel convention (E14) were measured on these three sets; the convention is a geometric
argument confirmed on them, but .944 should be read as an in-sample number until a held-out
set exists. Second, the fix aligns the corner stage to the decoder's phase rather than the
other way round: the GT annotations sit 0.5 px from that phase, and the half pixel could
equally have been absorbed inside the frozen `md64` decoder - that would have moved every arm,
including the reference, so it was not taken here.

## Negative results

| experiment | what was tried | outcome |
|---|---|---|
| E1.5 | decoder size-head search width top-3 -> top-4 | FA .797 -> .743, Liu4K .869 -> .842, extras up; rejected |
| E2 | 96 px input grid, full retrain (E1 recipe, 64 px cache upscaled to 96) | FA .862 -> .852, Liu4K .905 -> .883, extras FA .19 -> .27, G+HO unchanged, corner stage 2.1-2.4x slower; corners sit slightly closer to GT, so the loss is decode- and stage-side; rejected, 64 px kept (weights not committed) |
| E7 | `Cr64Net(width=0.5)`, 57.9 MMAC | accuracy holds/improves under hamming, Liu4K corner_ms still over target; rejected as a speed tier then (weights not published) |
| E8 | 5-scale quad sweep, `best` / `vote` consensus | FA .797 -> .813 / .805, gap narrowed by 2.0 pt at 5.3x decode cost; rejected |
| E9 | codebook-calibrated `logp` score (`p < 1e-3` gate) | extras .99 -> .00 (FA) and 3.28 -> .07 (Liu4K), every re-ranked row correct, but FA hit .797 -> .778 and Liu4K .869 -> .864 (reference scored too); rejected at that level, adopted at 0.5 in E9b |
| E10 | single fixed quad scale 0.98 / 1.01 / 1.02 / 1.04, frozen corners | FA max is the 1.00 control (.862); 1.01 buys Liu4K +0.6 pt but costs FA -0.6 pt and extras rise; scale 1.00 kept |
| E11 | width-0.5 net re-scored under the adopted logp-0.5 rule, pre-E14 corners | FA .854 vs .862 (control), Liu4K .909 vs .905; speed 1.6-1.7x but Liu4K 5.75 ms still over 5.3; width 0.5 not adopted then - superseded by E15 |
| E12 | width-0.4 net (37.2 MMAC), full retrain under logp-0.5 | FA .862 -> .842, Liu4K .905 -> .893, extras up; C++ corner_ms 3.96 / 2.80 / 8.96 against 2.7 / 2.2 / 5.3 - 1.6x *slower* than width 0.5 because its 26-channel convs hit a bad kernel path in `cv::dnn`; rejected (weights not published) |
| E13 | md64 size-head prior `w * size_logit[s]` added to the logp ranking score, `w` = 0.5 / 1.0 / 2.0 | FA .862 -> .854 / .842 / .830, Liu4K .905 -> .896 / .882 / .875, reference loses the same way (.930 -> .922 / .906 / .880); extras fall only because rows are removed (0 new rows in 12 cells, 12-70 lost), so the head's confidence is not the missing decoder term; default stays `w` = 0 |
| E15 | width-0.5 net re-scored on the E14 pixel-center corners, logp 0.5 | accuracy holds (.940 / 1.000 / .921 against the same-session width-1.0 control's .944 / 1.000 / .920; -2 FA rows, +1 Liu4K row, 5 fewer FA extras), C++ corner speed 1.6-1.9x, Liu4K 5.73 ms still over 5.3 by 8 %; **published as a named speed tier**, width 1.0 stays the accuracy default |

Details, row-level attribution and commands are in `docs/experiments.md` (E1, E1.5, E1.6,
E1.7, E2, E7, E8, E9, E9b, E10, E11, E12, E13, E14, E15).

## Reproduce

The decoder is a C++ binary shared by both corner backends, so build it first. `cmake`, a
C++17 compiler and an OpenCV C++ dev package are required; dataset images are not included.
The C++ harness assumes Windows with the multi-config Visual Studio generator, so the
binaries are looked up under `cpp/build/Release/`. The numbers in this repository were
measured on OpenCV 5.1.0 installed at `C:/opencv_pkg5/opencv/build/x64/vc16/bin` (a
host-specific absolute path); OpenCV 4.13 also builds the harness. Point `CR64_OPENCV_BIN`
at the directory holding the OpenCV DLLs when they live elsewhere, and set the dataset
roots either in `configs/datasets.yaml` or with the `CR64_FA_ROOT`, `CR64_GPLUS_ROOT` and
`CR64_LIU_ROOT` environment overrides.

```bash
python -m pip install -r requirements.txt
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --config Release          # decode_bench, cr64_probe, cr64_parity
cp configs/datasets.example.yaml configs/datasets.yaml   # set local dataset roots
python -c "from cr64.evaluate import dataset_root as d; print(d('fa'), d('gplus_ho'), d('liu4k'))"

# data: FlyingArUco v2 / reg_luma_bc (CC-BY-4.0, Zenodo 10.5281/zenodo.14053985)
python tools/download_data.py --files reg_luma_bc.tar.gz
python tools/prepare_cache.py --csv data/reg_luma_bc/train.csv \
    --images data/reg_luma_bc --out cache/reg64/train
python tools/prepare_cache.py --csv data/reg_luma_bc/valid.csv \
    --images data/reg_luma_bc --out cache/reg64/valid

# train (30 epochs, ~24 min in the E1 run), export, evaluate
python -m cr64.train --train-cache cache/reg64/train --valid-cache cache/reg64/valid \
    --input-size 64 --norm minmax --epochs 30 --batch-size 64 --lr 1e-3 --workers 4 \
    --out runs/cr64_64
python -m cr64.export_onnx --ckpt runs/cr64_64/best.pth --out weights/cr64_64.onnx \
    --input-size 64
# weights/cr64_64.pth is that run's best checkpoint (sha256 f24f6e14...9986f), so the
# shipped ONNX can also be re-exported without retraining: --ckpt weights/cr64_64.pth
for s in fa gplus_ho liu4k; do
  # E14 corners (runs/e1/* held the same weights under the pre-E14 +0.5 px mapping)
  python -m cr64.evaluate --set $s --onnx weights/cr64_64.onnx --out runs/e14/$s
  python -m cr64.evaluate --set $s --onnx weights/cr64_64.onnx --backend cpp --out runs/e14_cpp/$s
  # the pre-E9b archive: add --decoder-score-mode hamming (same corners, hamming decode)
  # the diagnostic GT oracle (quads shifted -0.5 px to the decoder's pixel-center convention):
  # a fresh output dir, so the pre-E14 archive under runs/oracle stays intact
  python tools/gt_oracle_tsv.py --set $s --out runs/e14_oracle/$s.tsv   # --shift 0 = pre-E14
  python -m cr64.evaluate --set $s --corners-tsv runs/e14_oracle/$s.tsv --out runs/e14_oracle/$s
  # E15 speed tier: same convention, same decoder, the width-0.5 export
  python -m cr64.evaluate --set $s --onnx weights/cr64_64_w05.onnx --out runs/e15/$s
  python -m cr64.evaluate --set $s --onnx weights/cr64_64_w05.onnx --backend cpp --out runs/e15_cpp/$s
  # the width-1.0 control of the same session lives in runs/e15_ctl and runs/e15_ctl_cpp
done
python -m pytest -q
```

`runs/`, `data/`, `cache/` and `configs/datasets.yaml` are local-only; no run artifacts or
dataset paths are committed.

## License

Code and model weights are Apache-2.0 (see `LICENSE` and `NOTICE`). Training data is
CC-BY-4.0 and attributed in `NOTICE`; the dataset images are not redistributed. The frozen
dets and the `md64` decoder / detector ONNX files are project-owned; the GT corner JSON is
derived and filtered from the upstream CC-BY-4.0 annotations (G+ArUco, Liu4K) and stays
under their terms with attribution - see `NOTICE` and `assets/ASSETS.md`. No AGPL-3.0
artifact (DeepArUco code, `reg_hmap_8.h5`, or any derived export) is included.

See `docs/experiments.md` for every measurement and `docs/superpowers/specs/` for the design.
