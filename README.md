# cr64: clean-room ArUco corner model

**Status: NOT ACCEPTED (2026-12-09, re-measured with the E9b decoder default).** Measured
against the same-assets reference, cr64
fails the acceptance gate on the FA set and on corner latency. This repository publishes
the model, the measurements and the failures; it does not claim a replacement for
DeepArUco.

Independent Apache-2.0 corner stage for ArUco markers, written from scratch. It contains
no DeepArUco code, weights, ONNX exports or post-processing: the architecture, losses,
decoder, export and evaluation are all implemented here. It is trained only on CC-BY-4.0
data (FlyingArUco v2 / `reg_luma_bc`, Zenodo 10.5281/zenodo.14053985), and DeepArUco
appears only as a measured reference score in `docs/experiments.md`. Dataset images are
not redistributed; see `NOTICE` and `assets/ASSETS.md`.

## Model

- Input: 64x64 BGR crop around a detection box, per-crop min-max normalized.
- Output: 4-channel corner heatmap at 64x64 plus 8 sub-cell offset channels.
- Decode/corner gate: per-channel peak, mass gate, four-peaks-or-reject, geometry check.
- Size: 289,316 parameters, 227.6 MMAC (455 MFLOP) per crop, ONNX 1,160,100 B, opset 17.
- Weights: `weights/cr64_64.onnx` (OpenCV `cv::dnn` / ONNX Runtime) and
  `weights/cr64_64.pth` (PyTorch checkpoint, 1,177,717 B, best epoch 27 of 30).

## Acceptance (measured, not met)

Protocol: the frozen `assets/dets` boxes, the same `md64` C++ decoder
(`assets/decoder/md64_dict.onnx`), hit@10 px (decoded id in the GT set and mean corner
distance <= 10 px). `n_gt` counts only images with at least one decoded row (the `eval_cpp`
convention), so a failing corner stage cannot dilute the hit rate; the unconditional count
is `n_gt_all`. The reference is the DeepArUco corner stage re-scored on the same
frozen dets, decoder and protocol (E1.6); the historical `.904 / 1.000 / .835` is not the
comparison. Both columns are decoded with the shipped default, the codebook-calibrated
`logp` score at `--logp-thr 0.5` (E9b); the same-assets reference is not scored by an older
rule.

| set | same-assets DeepArUco | cr64 (E1 corners) | verdict |
|---|---:|---:|---|
| FA hit | .930 | .862 | fail |
| G+HO hit | 1.000 | 1.000 | equal |
| Liu4K hit | .885 | .905 | lead |
| FA extra | 0.15 | 0.19 | fail |
| G+HO extra | 0.99 | 1.00 | fail (+0.01, annotation floor) |
| Liu4K extra | 0.90 | 0.54 | better |
| C++ corner_ms FA/G+/Liu | 2.7/2.2/5.3 | 3.69/2.82/9.66 | fail |

The decoder rule is not what separates the two arms: under the pre-E9b `hamming` rule the
same corner sets score .904 / .60 against .797 / .99 on FA and .856 / 3.74 against
.869 / 3.28 on Liu4K. Switching the rule lifts cr64 more than the reference (FA +6.5 pt
against +2.6 pt hit), which is why the FA gap narrows from 10.8 to 6.8 pt - but it is
calibrated on these three sets, so .862 is an in-sample number, not a held-out one.

The Python/ORT arm fails its latency target as well: corner_ms 21.4 / 12.8 / 50.3 against
the reference's 9.8 / 7.5 / 17.3. C++ hit and extra/img match the Python arm (Liu4K differs
by one decoded row, 0.55 vs 0.54).

## Attribution

- The FA loss was on the decoder side, not the corners. E1's quads are closer to GT than the
  reference's (median 0.32 px vs 0.89 px, no scale bias) and under the historical `hamming`
  score GT-exact quads decode to only .867, while the reference's looser quads reach .904. The
  measured mechanism is a cross-size race: the decoder's `hamming / s^2` score is compared
  across marker sizes with no per-size calibration, so a 1-2 bit 4x4 near-match beats the
  correct 6x6 id on a sub-pixel different quad (E1, E1.6, E8).
- Searching the fourth size (E1.5) and sweeping five quad scales with a best/vote consensus
  (E8) both move the race without closing it; neither was adopted. Scoring each candidate by
  the codebook-calibrated significance of its bit distance (E9) does fix the re-ranking -
  every re-ranked row lands on the correct 6x6 - but the a-priori `p < 1e-3` level was
  stricter than `hthr` at 6x6 and cost 1.9 pt of FA hit. E9b calibrated that level to 0.5
  (no 4x4 candidate short of an exact match, 6x6 out to 6 bits) and made it the default:
  FA .797 -> .862 with extras .99 -> .19, Liu4K .869 -> .905 with extras 3.28 -> 0.54,
  G+HO unchanged. The same rule lifts the GT-exact oracle from .867 to .908 on FA, so the
  decoder now leaves ~4.6 pt of the FA gap to the corner stage instead of capping it.
- The FA hit rate still fails the reference (.862 vs .930, 6.8 pt) and FA extras still sit
  slightly above it (.19 vs .15). With the decoder settled (GT-exact oracle .908), roughly
  4.6 pt of that gap is corner-side and ~2.2 pt is decoder/annotation; the reference beating
  GT-exact quads (.930 vs .908) is still unexplained (E1.6). The E9b level was picked on these
  three sets, so .862 is an in-sample calibration, not a held-out one. Liu4K now leads the
  reference on both hit and extras. Feeding the md64 size head's confidence back into the score
  as a prior does not recover the ~2.2 pt decoder residue: every tested weight loses hit on both
  arms, so that term is closed as well (E13).
- The speed gap is compute-bound, not overhead-bound: 84-87% of C++ `corner_ms` is the
  single batched `cv::dnn` forward (86% of the pre+forward+decode split), and every
  thread/winograd/batching knob was measured - none closes it (E1.7). A width-0.5 net cuts
  the arithmetic 3.9x but still misses the Liu4K target under every reading (E7, E11), and a
  width-0.4 net is 1.6x *slower* than width 0.5 on `cv::dnn` - its 26-channel convs cost more
  than either 24 or 32 channels (E12) - so no measured width is a speed tier.

## Not accepted: what is missing

The FA gap localizes to the decoder, not to a better corner net: the per-size calibrated
decode score and its acceptance level are now settled (E9 + E9b, logp at 0.5) and lift the
GT-exact oracle to .908 on FA, so ~4.6 pt of the remaining 6.8 pt is the corner stage's own to
earn; quads optimized for decode rather
than for GT distance is still untried, and why the reference's quads land on the winning side
of the cross-size race more often is still unexplained (E1.6). The adopted threshold *is*
tuned on these evaluation sets (that is the one number here that is not a held-out result),
so .862 should be read as an upper bound until a level can be derived without them.
Speed needs a cheaper net or quantization - the measured width-0.5 variant is not enough on
Liu4K, and the narrower 0.4 variant is slower still on `cv::dnn` (E12), so the width lever is
closed on this engine.

## Negative results

| experiment | what was tried | outcome |
|---|---|---|
| E1.5 | decoder size-head search width top-3 -> top-4 | FA .797 -> .743, Liu4K .869 -> .842, extras up; rejected |
| E2 | 96 px input grid, full retrain (E1 recipe, 64 px cache upscaled to 96) | FA .862 -> .852, Liu4K .905 -> .883, extras FA .19 -> .27, G+HO unchanged, corner stage 2.1-2.4x slower; corners sit slightly closer to GT, so the loss is decode- and stage-side; rejected, 64 px kept (weights not committed) |
| E7 | `Cr64Net(width=0.5)`, 57.9 MMAC | accuracy holds/improves, Liu4K corner_ms still over target; rejected as a speed tier (variant weights not published) |
| E8 | 5-scale quad sweep, `best` / `vote` consensus | FA .797 -> .813 / .805, gap narrowed by 2.0 pt at 5.3x decode cost; rejected |
| E9 | codebook-calibrated `logp` score (`p < 1e-3` gate) | extras .99 -> .00 (FA) and 3.28 -> .07 (Liu4K), every re-ranked row correct, but FA hit .797 -> .778 and Liu4K .869 -> .864 (reference scored too); rejected at that level, adopted at 0.5 in E9b |
| E10 | single fixed quad scale 0.98 / 1.01 / 1.02 / 1.04, frozen corners | FA max is the 1.00 control (.862); 1.01 buys Liu4K +0.6 pt but costs FA -0.6 pt and extras rise; scale 1.00 kept |
| E11 | width-0.5 net re-scored under the adopted logp-0.5 rule | accuracy relative to E1 does not survive the rule switch (FA .854 vs .862, Liu4K .909 vs .905); speed 1.6-1.7x but Liu4K 5.75 ms still over 5.3 ms; width 0.5 not adopted |
| E12 | width-0.4 net (37.2 MMAC), full retrain under logp-0.5 | FA .862 -> .842, Liu4K .905 -> .893, extras up; C++ corner_ms 3.96 / 2.80 / 8.96 against 2.7 / 2.2 / 5.3 - 1.6x *slower* than width 0.5 because its 26-channel convs hit a bad kernel path in `cv::dnn`; rejected (weights not published) |
| E13 | md64 size-head prior `w * size_logit[s]` added to the logp ranking score, `w` = 0.5 / 1.0 / 2.0 | FA .862 -> .854 / .842 / .830, Liu4K .905 -> .896 / .882 / .875, reference loses the same way (.930 -> .922 / .906 / .880); extras fall only because rows are removed (0 new rows in 12 cells, 12-70 lost), so the head's confidence is not the missing decoder term; default stays `w` = 0 |

Details, row-level attribution and commands are in `docs/experiments.md` (E1, E1.5, E1.6,
E1.7, E2, E7, E8, E9, E9b, E10, E11, E12, E13).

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
  python -m cr64.evaluate --set $s --onnx weights/cr64_64.onnx --out runs/e1/$s
  python -m cr64.evaluate --set $s --onnx weights/cr64_64.onnx --backend cpp --out runs/cpp/$s
  # the pre-E9b archive: add --decoder-score-mode hamming (same corners, hamming decode)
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
