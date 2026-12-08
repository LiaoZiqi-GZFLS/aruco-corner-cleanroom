# da_core 与 DeepArUco++ 训练配方的逐项对照

- 日期：2026-12-10
- 分支：`feat/da-core`
- 参考实现：本地 `third_party/deeparuco`（AGPL，只读对照；不复制代码/权重）
- 结论先行：da_core 的**模型骨架、目标、损失、blob 后处理**基本对齐；但**数据迭代、valid 选择、上采样激活、阴影实现**与参考不一致。当前 da_core 的 FA .882–.906 不能作为“论文核心不可复现”的证据，因为训练配方还不是参考那一套。

## 1. 数据迭代：参考每 epoch 只取前 ceil(N/batch) 个样本（Critical）

- 参考 `impl/datagen.py:175`：`self.length = ceil(len(self.crops) / self.batch_size)`。
- 参考 `impl/datagen.py:182-184`：`for i in range(iterator, iterator+batch_size): crop = self.crops[i % self.length]`。
- 因 `self.length` 是**批次数**（train 103,850/32 → 3,246），不是样本数，每个 epoch 的 3,246 个 batch、共 103,872 次抽样都落在**前 3,246 个唯一样本**上（每个样本约被抽 32 次）；valid 同理只在前 **808** 个唯一样本上，也是 808 个 batch、25,856 次抽样。
- da_core：`DaCoreDataset` 使用全部 103,850/25,850，`DataLoader(shuffle=True)` 每 epoch 重新洗牌。
- 影响：参考的 1000 epoch 是对一个固定随机子集（约 3.1%）重复 1000 次；da_core 是每 epoch 全量。两者不是同一个优化问题，模型选择/正则化完全不同。
- 待定：官方 `reg_hmap_8.h5` 是否就是用这份代码训练（若是，必须复现这个子集迭代；若作者用修正版，则不应复现 bug）。由于模型名与 `train_corners.py` 的 `-f 8` 路径一致，优先按“复现子集迭代”做对照实验。

## 2. valid 也增广、且只在前 808 个样本上选模（Important）

- 参考 `train_corners.py:68-69`：
  `train_generator = hmap_gen(train_df, ..., True, True)`；
  `valid_generator = hmap_gen(valid_df, ..., True, True)`。
  两个位置参数是 `normalize=True, augment=True`。
- 参考 `impl/datagen.py:177-220` 的 valid 与 train 走同一增广路径（旋转/翻转/阴影）。
- da_core：valid `augment=False`，且在全部 25,850 上算 weighted MSE。
- 影响：参考的 EarlyStopping/ReduceLROnPlateau 监视的是**增广子集**的 loss，选模噪声更大；da_core 选的是干净全量 valid。best epoch 与最终 FA 可能因此不同。

## 3. 洗牌策略（Medium）

- 参考 `impl/datagen.py:171-173`：初始化时 `shuffle(temp)` 一次，之后每个 epoch 顺序固定。
- da_core：`DataLoader(shuffle=True)`，每 epoch 重新洗牌。
- 影响：随机梯度轨迹/正则化不同；不如第 1、2 项关键，但复现时应固定一次置换。

## 4. U-Net 上采样缺 ReLU（Important）

- 参考 `impl/architectures.py:41-58` 的 `unet_upsample`：
  `Conv2DTranspose(..., activation='relu')` → concat → Conv+ReLU → Conv+ReLU。
- da_core `dacore/model.py`：四个 `ConvTranspose2d` **没有激活**，随后才进 `dec*` 的 Conv+ReLU。
- 参数数量相同（540,281），但计算图不同；这是明确的架构差异，应先修正再谈复现。

## 5. 阴影实现与缓存（Important）

参考 `impl/datagen.py:205-220` + `impl/shadows.py`：
- 50% 概率；
- `gradient`：2×max 尺寸的线性 ramp，随机旋转 0–360°，取中心裁剪，min-max（`shadows.py:14-37`）；
- `lines`：随机 paint/skip 的横向条带（值 U(0,2)）×3 次，随机旋转，再做 `rotate3d` 的 ±30° 透视，中心裁剪（`shadows.py:39-77`）；
- `circular`：**线性**径向衰减 `max(1 - d/r, 0)`（`shadows.py:79-95`）；
- `perlin`：`perlin_numpy.generate_fractal_noise_2d`，octaves=4，lcm 尺寸（`shadows.py:97-...`）；
- 阴影缓存 `lpattern_cache` 随 `randint(1, 100000)` 增长，最多约 10 万个不同图案，跨 epoch 复用。

da_core：
- `perlin` 已用 `perlin_numpy` 精确实现；
- `gradient` 是 dot-product ramp（角度参数化不同）；
- `lines` 是 n=4–9 条带 + 可选 homography，不是参考的 paint/skip + rotate3d；
- `circular` 是 `(1-d)^2`（平方），参考是线性；
- 阴影池固定 512 张，不是参考的增长式大缓存。

影响：阴影分布/多样性不同；perlin 已对齐，但另外三种不是。复现时应按参考算法独立实现（同样的数学，不复制代码），并把缓存扩大到接近参考的多样性。

## 6. 已对齐的部分

- 模型宽度/层数：4 级、8/16/32/64、瓶颈 128、无 BN，540,281 参数（除第 4 项的 ReLU）。
- 目标：`corner × 63`，四角各向同性高斯 `cov=10·I`，四图逐像素相加，min-max 到 [0,1]（`dacore/targets.py`）。
- 损失：`mean((y-ŷ)^2 · (9·y_norm + 1))`；target 已逐样本 min-max，因此与参考的 batch 全局 min/max 在数值上等价。
- 归一化顺序：先逐 crop min-max，再几何/阴影；阴影后 clip 到 [0,1]。
- 几何增广：0–3 次 90° 旋转 + 各 50% 水平/垂直翻转；用角点变换重建 target，与直接旋转热图等价。
- blob 后处理：面积 60–90、OpenCV 默认其余参数、top-4 质量、加权质心、`-0.5px` 像素中心映射。
- 解码：两臂都用 md64 logp 0.5；角点段比较公平，但不是论文完整三段式（第 5 步未做）。

## 7. 训练循环差异

- 参考 `train_corners.py:76-77`：`EarlyStopping(patience=10, min_delta=1e-4, restore_best_weights=True)`；`ReduceLROnPlateau(patience=5, factor=0.5)`；`epochs=1000`。
- da_core：`ReduceLROnPlateau(5, 0.5)` 一致；但 1000-run 用了 `--patience 1000`（不早停），与此前 8/10 的短跑也不同。复现时应恢复 `patience=10, min_delta=1e-4`，让参考的早停逻辑生效。
- 另：进程列表里出现两个同命令行 `dacore.train` 是**主进程 + Windows spawn 的 DataLoader worker**（worker 继承命令行），不是两个训练循环；`state.pt`/log 只由主进程写。此前把两者当成重复进程并停掉；epoch 50/100 的观测值是主进程结果，未被第二训练循环污染。

## 8. 建议的“参考精确复现”实验

在不复制 AGPL 代码/权重的前提下：

1. 修 U-Net：每个 ConvTranspose 后加 ReLU。
2. 增加 `--reference-iteration` 模式：
   - 固定一次置换；
   - 每 epoch 只迭代前 `ceil(N/batch)` 个样本（train 3,246；valid 808）；
   - valid 也走增广；
   - 负采样/顺序与参考一致（不逐 epoch 重洗）。
3. 阴影按参考数学重写 gradient/lines/circular，perlin 保持 `perlin_numpy`；缓存改为增长式或足够大的池（如 4,096+）。
4. 训练 1000 epoch，`patience=10, min_delta=1e-4`，batch 32，Adam 1e-3，ReduceLROnPlateau 5/0.5。
5. 用同一冻结 dets + md64 logp 0.5/hamming 评测；与参考 .930 / 1.000 / .885 对照。

预计耗时：每个 epoch 仍是 3,246 步（103,872 次抽样，唯一样本 3,246 个），与全量同量级；参考 EarlyStopping `patience=10` 若在 ~50–60 epoch 停止则约 1–2 小时，若持续改进才会接近 20 小时。

## 9. 当前结论

- da_core 的“论文核心骨架”成立，但**训练配方尚未对齐**；此前的 FA .882–.906 不应解读为论文核心无法达到 .930。
- 最关键的未对齐项是：数据子集迭代（Critical）、valid 增广选模（Important）、ConvTranspose ReLU（Important）、阴影 gradient/lines/circular 与缓存（Important）。
- 先做第 8 项的参考精确复现；如果 FA 仍不到 .93，再转向第 5 步神经解码器或数据集级增广链。
