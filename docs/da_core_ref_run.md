# da_core 参考精确配方运行结果（2026-12-10）

## 配方

- 分支 `feat/da-core`，参考实现 `third_party/deeparuco` 只读对照；不复制 AGPL 代码/权重。
- 模型：4 级 U-Net，8/16/32/64 + 128 瓶颈，ConvTranspose 后 ReLU，540,281 参数。
- 数据：`hmap_gen` 的 `i % length` 子集迭代——train 3,246 个唯一样本 / 103,872 draws（3,246 batches），valid 808 / 25,856；固定一次洗牌；valid 也增广。
- target：四角高斯 cov=10I、corners×63、逐像素相加、min-max；初始化时预计算（与 `hmap_gen` 一致），增广时对 hmap 做 rot90/flip。
- 阴影：gradient/lines/circular 按参考数学独立实现 + `perlin_numpy` 精确分形噪声；增长式 shadow cache（p_num 1..100000）。
- 训练：Adam 1e-3、batch 32、1000 epoch 上限、`EarlyStopping(patience=10, min_delta=1e-4)`、`ReduceLROnPlateau(5, 0.5)`；预计算后 74 s/epoch（4 workers）。

## 结果

早停于 epoch 36，best epoch 26，augmented-valid weighted MSE 0.002540（与干净 valid 的 0.0014 不可比）。

| 解码规则 | FA hit / extra | G+HO hit / extra | Liu4K hit / extra |
|---|---:|---:|---:|
| logp 0.5（本 run） | .914 / 0.10 | .990 / 1.00 | .899 / 0.84 |
| hamming（本 run） | .890 / 0.59 | .990 / 1.01 | .866 / 3.60 |
| 同资产参考 logp | .930 / 0.01 | 1.000 / 0.99 | .885 / — |
| 同资产参考 hamming | .904 / 0.60 | 1.000 / 1.00 | .856 / 3.74 |
| cr64（独立线，logp） | .944 / 0.15 | 1.000 / 1.00 | .920 / 0.57 |

注：本 run logp FA 的 `n_gt=501`（一张图失去唯一 decode），参考的 FA 为 502；G+ 为 198/200。

## 结论

- 参考精确配方把 FA 从之前 da_core 的 .894（完整增广）/ .906（轻量）提高到 **.914**，但仍比同资产参考 .930 低 **1.6 pt**（8 个 marker）；G+ 从 1.000 掉到 **.990**；Liu 比参考高 1.4 pt。
- FA 差 1.6 pt 在单 seed 的二项噪声范围内（约 1–1.5σ），不足以单独判定“配方仍不对”；但也不能声称复现了 .930。
- 仍未逐像素对齐的项：gradient/lines 的独立实现（lines 的 3D 透视用四角单应近似）、固定置换/seed 与参考全局 random 流不同、参考模型可能的训练版本差异；第 5 步 32×32 神经解码器未做（两臂都用 md64）。
- 参考的 `EarlyStopping(patience=10)` 在第 36 epoch 停止；**“跑满 1000 且不早停”不是参考配方**。此前全量/无早停的 1000-run 在 FA .88–.89 附近，没有回到 .93 的证据。

## 下一步建议

1. 同一精确配方跑 3 个 seed（每个约 45 min），估计 FA 方差，判断 1.6 pt 是否是 seed 噪声；
2. 若仍差，逐像素对齐 gradient/lines（尤其 lines 的 3D 透视）与置换/seed 流；
3. 或接受 da_core ≈ .914 作为参考核心的 clean-room 近似，转第 5 步神经解码器。
