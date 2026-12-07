# cr64：独立仓库的 clean-room ArUco 角点模型设计

- 日期：2026-12-07
- 状态：待评审
- 仓库：`aruco-corner-cleanroom`（独立于 `opt_Aruco`，Apache-2.0）
- 上游动机：`opt_Aruco` 最终 E2E 的角点仍来自 AGPL-3.0 的 DeepArUco `reg_hmap_8.h5`，不能随 Apache OpenCV 分发；kps2h 多版均明显低于其精度。

## 1. 背景与问题

现有最终链路（`opt_Aruco/work_dirs/final_e2e/final_config.json`）：

- 检测：`yunet_aruco_n_v62_mixreal3.onnx`（本项目权重）
- 角点：DeepArUco `reg_hmap_8.h5`（AGPL，需替换）
- 解码：md64 多字典 C++ 解码器（本项目自研）
- 协议：同一 detector 框 → 角点 → C++ 解码 → hit@10px

DeepArUco 角点阶段的可观察行为：

- 框四周各扩 20% → 裁片 resize 到 64×64 → 逐 crop min-max 归一化
- 输出四角热图 → Blob（面积 60–90）取峰，凑不齐 4 峰就放弃该框
- 参考：FA .904 / G+HO 1.000 / Liu4K .835；corner_ms 8.6 / 7.1 / 14.9（Python TF）

本项目旧 clean-room 尝试 kps2h：256 裁片、/255 归一化、逐通道 argmax、无面积门控，E2E 仅 FA .747 / Liu .753。差距来自训练域/配方与解码鲁棒性，而不是“热图形态不成立”。

## 2. 目标与非目标

**目标**

1. 从零训练一个独立角点模型 `cr64`，不复制、不依赖 AGPL 代码或权重。
2. 在同一 `final_e2e` 协议下达到或超过 DeepArUco 角点的三集 hit，且 extra/img 不升。
3. 角点阶段速度不超过参考（Python 与 C++ 两条路径分别验收）。
4. 训练数据只用 CC-BY-4.0 数据；代码 Apache-2.0；权重可公开发布并署名。
5. 以独立公开仓库交付：代码、测试、权重、评测资产、可复现文档。

**非目标**

- 不改检测器、解码器、路由策略。
- 不用 G+ArUco / Liu4K / FA / FlyingArUco 冻结 test 参与训练或调参。
- 不做 INT8/量化提速；不做多尺度小码分支（作为 Liu4K 未达标时的后续阶段）。
- 不追求上游 OpenCV PR 的最终集成形态；本仓库先证明模型与速度。

## 3. 验收

协议固定为 `opt_Aruco/work_dirs/final_e2e`：同一 dets、同一 md64 C++ 解码器、hit@10px（解码 ID 在 GT 集合内且四角平均距离 ≤10px）。

| 指标 | DeepArUco 参考 | cr64 目标 |
|---|---:|---:|
| FA hit | .904 | ≥ .904 |
| G+HO hit | 1.000 | = 1.000 |
| Liu4K hit | .835 | ≥ .835 |
| extra/img（FA/G+HO/Liu） | 0.6 / 0.99 / 2.08 | 不高于参考 |
| corner_ms Python（三集） | 8.6 / 7.1 / 14.9 | ≤ 参考 |
| corner_ms C++ 批处理（三集） | 2.7 / 2.2 / 5.3 | ≤ 参考 |

附加归因指标（每轮必报）：

- 四角有效峰率：四通道都得到合格峰的框占比。
- GT 框角点中位误差（归一化）：在 GT 框上直接推理，隔离解码影响。
- 失败分层：GT-quad oracle 解码上限，区分“角点不达标”与“解码模糊墙”。
- 三集总耗时（检测 + 角点 + 解码）不超过参考。

达标门槛：三集 hit 全部满足、extra 不升、两条速度路径全部满足；否则不替换参考。

## 4. 许可证与 clean-room 边界

- 代码：Apache-2.0。
- 训练数据：`reg_luma_bc` 与 `FlyingArUco v2` 均为 CC-BY-4.0；README/NOTICE 逐项署名。
- 训练代码、模型结构、解码、导出、评测全部本仓库独立实现；不复制 DeepArUco 的代码、权重、后处理实现。
- DeepArUco 仅作为“参考成绩”出现在文档与评测对照中，仓库不包含其模型、ONNX 或代码。
- 评测资产（检测器、解码器、dets）为本项目自产；在 `assets/ASSETS.md` 标注来源，并由仓库作者以 Apache-2.0 授权随仓库分发。
- 公开仓库不含数据集图片、不含个人绝对路径、不含个人邮箱；dets 中的图片路径在入库前改写为数据集相对键。
- 权重由 CC-BY 数据训练得到，随代码以 Apache-2.0 发布，NOTICE 保留数据署名。

## 5. 数据

**主训练集：`reg_luma_bc`（Zenodo 10.5281/zenodo.14053985）**

- 129,700 张 64×64 裁片：train 103,850 / valid 25,850。
- CSV 字段：`pic,c1_x,c1_y,...,c4_x,c4_y,rot,id`，角点为裁片内归一化坐标。
- 官方切分按源图分组：train 19,980 个前缀 / valid 4,980 个，重叠 0（已核验），valid 可安全用于选模。
- 角点顺序逐样本一致（抽检四边叉积同号，顺时针），因此 4 通道固定语义成立：通道 k 永远对应 c_k。
- 下载：`tools/download_data.py`，按官方 MD5 校验后解压；数据不提交。

**可选补充：FlyingArUco v2 原图**

- 本地 2,500 张（700 train / 800 valid / 1,000 test 冻结切分），仅用于在线几何抖动的二次裁片，不单独成主训练集。
- 不使用 800 valid 与 1,000 test 训练；不使用任何评测集。

**预处理与增广**

- 推理与训练同构：框四周各扩 20% → resize 64×64（A/B 96）→ 逐 crop min-max 归一化。
- `reg_luma_bc` 已是按该策略生成的 64×64 裁片，直接使用；只有从 FlyingArUco 原图二次裁片或未来新增数据时才重新执行上述裁片策略。
- 训练增广：
  - 光度：亮度/对比度、模糊、高斯噪声、JPEG，覆盖 `det_luma_bc` 风格；
  - 几何：±10% 框中心偏移、0.85–1.15× 尺度抖动，用仿射 warp 同步变换四角；
  - 翻转/旋转：默认关闭（通道语义会变）；若启用必须同步重排通道并做消融。
- 角点落在裁片外的样本直接丢弃，不喂部分目标。
- 选模只用 `reg_luma_bc/valid.csv`；FA/G+HO/Liu 只在阶段验收时打开。

## 6. 模型

**输入**：64×64×3（默认）；A/B 96×96。

**结构（约 25 万参数）**

- stem：Conv3×3 s2，24 通道，BN+ReLU
- stage2：Conv3×3 s2，48 通道，BN+ReLU
- stage3：Conv3×3 s2，64 通道，BN+ReLU
- stage3 后：2× Conv3×3 64 通道
- 上采样 /8→/4：`Resize`（双线性，opset 17）+ Conv3×3
- 与 stage2（/4，48 通道）skip 拼接（Concat，112→64）+ Conv3×3
- 上采样 /4→/2：`Resize` + Conv3×3
- 上采样 /2→/1：`Resize` + Conv3×3
- 双头 1×1：4 通道热图 logits；8 通道亚像素偏移 logits（解码侧 sigmoid）

不使用 ConvTranspose，规避 OpenCV 4.13 导入器限制，并保持 `cv::dnn` CPU 路径稳定。热图分辨率与输入同尺寸（64→64；96→96）。

**训练目标**

- 每角一张高斯热图，σ = clamp(marker_side_px / 6, 1, ∞)；峰值格强制为 1。
- 峰值格监督偏移 (x−cell, y−cell)。
- 损失 = penalty-reduced focal + 2.0 × 峰值格偏移 L1。
- AdamW 1e-3、cosine、batch 64、20–30 epoch、按 valid 角点归一化误差早停。
- 记录种子与完整配置（`configs/*.yaml` 或等价 dataclass），保证可复现。

## 7. 解码（独立实现）

1. 热图 sigmoid。
2. 每通道局部极大（5×5 NMS，阈值初值 0.2），峰值用 5×5 概率加权质心 + 偏移图修正到亚像素。
3. 面积/得分门控：热图连通块面积或积分得分落在 valid 集标定的区间才接受该峰。
4. 四通道必须各有一个合格峰，否则整框放弃（宁缺勿假）。
5. 角点身份由通道固定，无需排序；几何校验只做合法性：凸性、边长比 ≤4、四边面积/框面积 ∈ [0.25, 4]。
6. 归一化角点映射回原图：`x = X + u·W, y = Y + v·H`。
7. 阈值/面积门限只在 `valid.csv` 标定；若真实域漂移明显，最多用屏幕实拍小集校准，不碰三集。

A/B 顺序：argmax 基线 → 质心+偏移 → 面积门控 → top-k 组合；只有实测增益才保留复杂档。

## 8. 推理与速度

- 导出：NCHW、opset 17、动态 batch；只用 Conv/BN/ReLU/Resize/Concat/1×1。
- 开训前先做 `cv::dnn`（OpenCV 5.1）加载与前向 parity 冒烟；不通过就调整算子。
- C++ 探针：按图打包所有框一次前向，复用缓冲区；后处理在 C++ 内完成，不经过 numpy。
- 测量：三集同 dets、同解码器；报 corner_ms p50 与总耗时。
- 提速只在实测后启用；不量化、不裁通道，除非目标未达且其余手段用尽。

## 9. 评测与迭代

固定链路：

```
assets/dets/<set>.json
  -> dump_corners.py（torch 或 ONNX）
  -> corners.json
  -> corners_to_tsv
  -> md64 decode_bench.exe
  -> hit@10px + extra/img + corner_ms
```

阶段实验（每轮可独立出数）：

| 轮次 | 变量 | 通过条件 |
|---|---|---|
| E1 | 64 输入、min-max、focal+偏移、质心解码、面积门控 | 三集 hit 达标或给出差距归因 |
| E2 | 输入 64 vs 96 | 96 有稳定增益且速度仍达标才采用 |
| E3 | 归一化 min-max vs /255 | 择优 |
| E4 | argmax vs 质心+偏移 vs top-k；面积/得分门限 | 择优 |
| E5 | 几何抖动强度；是否加 FlyingArUco 二次裁片 | 择优 |
| E6 | σ、偏移权重、focal 参数 | 择优 |

公平性：

- 参考成绩在同 dets、同解码器、同构建上重跑或引用已有结果，不跨后端横比延迟。
- 所有轮次固定随机种子集合（至少 2 个）复测，报均值/最差值。
- 评测集不参与选模；每轮只在结束时开三集。

失败归因：

- 角点问题：GT 框角点误差高、有效峰率低。
- 解码问题：GT-quad oracle 也解不出，属图像因素，角点侧不背锅。
- 门控问题：有效峰率高但 extra 高，调面积/几何门限。

## 10. 仓库结构

```
aruco-corner-cleanroom/
  README.md                 # 独立声明、验收表、复现命令、数据署名
  LICENSE                   # Apache-2.0
  NOTICE                    # CC-BY-4.0 数据署名
  cr64/
    data.py                 # reg_luma_bc/FlyingArUco 读取、增广、目标编码
    model.py                # Cr64Net
    loss.py                 # focal + offset
    decode.py               # 独立解码 + 几何门控
    train.py                # 训练入口
    export_onnx.py          # NCHW opset17 动态 batch
    evaluate.py             # 角点 dump + hit@10 + 归因指标
  tools/
    download_data.py        # Zenodo 下载 + MD5 校验 + 解压
    corners_to_tsv.py       # 角点 JSON -> C++ 解码 TSV
    run_eval.py             # 端到端三集评测
  cpp/
    cr64_probe.cpp          # OpenCV 5.1 DNN 角点推理
    CMakeLists.txt
  configs/
    cr64_64.yaml
    cr64_96.yaml
  assets/
    ASSETS.md               # 检测器/解码器/dets 来源与授权
    detector/yunet_aruco_v62_mixreal3.onnx
    decoder/md64_dict.onnx
    dets/{fa,gplus_ho,liu4k}.json   # 路径已改写为数据集相对键
  configs/datasets.yaml     # 数据集根目录映射（本机路径不入库）
  weights/                  # 达标后放入权重与 ONNX
  tests/
    test_targets.py         # 热图/偏移编码解码往返
    test_model_io.py        # 输出形状、ONNX parity
    test_decode.py          # 四峰门控、几何拒绝、亚像素
    test_hit_metric.py      # hit/extra 计算
  docs/
    superpowers/specs/2026-12-07-cr64-cleanroom-corner-design.md
    experiments.md          # 每轮结果与裁决
```

## 11. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 半合成训练到真实域泛化不足 | Liu/G+ 落后 | min-max 归一化、光度增广、面积门控；用 GT-quad oracle 分层归因；必要时上 128 小码分支 |
| extra/img 与 hit 冲突 | 伪读上升 | 门限只在 valid 标定；真实域最多用屏幕小集校准 |
| `cv::dnn` 算子不兼容 | 无法部署 | 开训前 parity 冒烟；只用基础算子；研究侧可临时 ORT |
| 4 通道固定语义对旋转敏感 | 角点身份错配 | 数据已一致顺时针；不做未验证的翻转/旋转增广 |
| 追赶上限 | FA/Liu 难超参考 | G+HO 只求持平；FA/Liu 允许持平即达标，超出算收益 |
| 公开仓库合规 | 许可证风险 | 不含 AGPL 代码/权重；数据署名；资产来源表；路径脱敏 |

## 12. 交付与里程碑

1. 仓库与数据管道：目录、Apache-2.0、下载脚本、dets 脱敏、有效峰率诊断。
2. E1 基线：训练、ONNX、C++ 探针、三集评测表。
3. 消融 E2–E6：按轮次记录，不达标不替换。
4. 达标后：权重与 ONNX 入 `weights/`，README 汇总表，`docs/experiments.md` 归档。
5. 远程：spec 获批后即创建公开 GitHub 仓库并推送首批内容（spec + 脚手架）；此后按里程碑推送；每次推送前做个人路径/邮箱扫描。

## 13. 决策记录

- **用 64 裁片而非 256**：参考模型在 64 上达到 .904/.835；kps2h 的 256 同域角点误差更低但 E2E 更差，说明信息通路与门控比裁片尺寸更关键。
- **逐 crop min-max**：与参考推理一致，抑制光照域差；/255 仅作消融。
- **4 通道固定语义**：数据角点顺序一致，避免 blob 定序与身份错配。
- **面积门控 + 四峰齐备才输出**：直接压 extra/img 与离群角。
- **不用 ConvTranspose**：规避导入器限制，保持 `cv::dnn` 路径稳定。
- **同源 CC-BY 数据、独立实现**：合规且把变量收敛到配方与解码，替代“换数据碰运气”。
