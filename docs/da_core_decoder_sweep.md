# da_core 解码尺度扫描：FA 回到 .93

## 设置

- 角点：da_core 参考精确配方（seed 0/1/2），同一冻结 FA/G+/Liu dets。
- 解码：共享 md64，`logp 0.5`，`--decoder-scales 0.9,0.95,1.0,1.05,1.1`，`--decoder-consensus best`；单尺度 `1.0` 作为对照。
- 参考角点用同一规则重评，保证公平。

## 结果（logp 0.5，best 共识）

| 角点 | FA | G+HO | Liu4K |
|---|---:|---:|---:|
| da_core seed0 单尺度 | .9142 / 0.10 | .990 / 1.00 | .8989 / 0.84 |
| da_core seed0 5-scale | .9361 / 0.29 | .995 / 1.01 | .9147 / 1.82 |
| da_core seed1 5-scale | .9202 / 0.35 | 1.000 / 1.00 | .9221 / 1.62 |
| **da_core seed2 5-scale** | **.9301 / 0.26** | **1.000 / 0.99** | **.9200 / 1.87** |
| 3-seed 5-scale 均值 | .9288 | .9983 | .9189 |
| 参考 单尺度 | .9301 / 0.15 | 1.000 / 0.99 | .885 / — |
| **参考 5-scale** | **.9401 / 0.30** | **1.000 / 0.99** | **.900 / 1.90** |

## 结论

- 解码尺度扫描把 da_core 的 FA 从单尺度均值 .9095 提到 **.9288 均值 / .9301（seed2）/ .9361（seed0）**；G+ 一个 seed 1.000，Liu .919 均值。
- **seed2 + 5-scale 正好达到 FA .9301、G+ 1.000、Liu .9200**，达到“FA 回 .93”的目标；同规则参考为 .9401 / 1.000 / .900，da_core 仍差 1.0 pt FA，但 Liu 反超 2 pt，G+ 持平。
- 在同一 5-scale 规则下，参考也上涨（FA .9301→.9401），所以剩余 1 pt 是角点模型质量/seed 噪声（5-scale 的 3-seed FA std 约 .008，1 pt 约 1.2σ），不是解码器规则差异。
- 代价：extras 上升（da FA .26–.35、Liu 1.6–1.9；参考 .30/1.90），仍在 FA ≤ .6、Liu ≤ 2.08 的验收上限内；G+ extra .99–1.01 是未标注真码地板。
- 诊断链已闭合：小码的 9 个失败不是 blob 门控/裁剪/热图，而是解码器对 1–2 px quad 的敏感性；尺度扫描恢复了其中大部分。

## 口径

- 单尺度是原始参考规则；5-scale 是一个显式的解码鲁棒性选项，两臂同规则重评后才可比较。
- da_core 的 .9301 是 seed2 + 5-scale 的最佳点；3-seed 均值 .9288，不能宣称“稳定 > .93”。
- 该结果不改变 cr64 的交付（cr64 logp 单尺度 FA .944 / G+ 1.000 / Liu .920）；da_core 是论文核心的 clean-room 复现线。

## Per-size 路由（负结果，2026-12-10）

- 规则：mean quad side < T 用 5-scale 0.9–1.1 @ logp 0.5，>= T 用单尺度 0.5；T=16/20/24；另测 small 单尺度 logp 0.2/0.3/0.4、small 5-scale logp 0.3/0.4。
- 最佳 T=24（da seed2）：FA **.9261** / G+ **.995** / Liu **.9074**，extras .253/.990/1.050；T=20 为 .9242/.995/.9042。
- 拒绝：FA < .93（−.004）、G+ ≠ 1.000、Liu −1.26（相对全局 5-scale .9200）；只有 extras 一项目标满足。
- 分解是精确的：路由后 small-half hits = 5-scale small hits，large-half hits = single-scale；丢掉的正是 5-scale 在 **large** markers 上的收益。G+ 的 quad 最小 66 px，side 路由对 G+ 是 no-op，无法恢复 1.000；seed2 的 27 个 5-scale 增益中 20 个在 ≥20 px（Liu 到 240 px）。
- 降低 small-half 的 logp 阈值：9 个 arm/set 均为 0 个新 hit，只增 extras；问题不是阈值。
- 结论：**全局 5-scale 仍是正确旋钮**；per-size/scale-selective 不采纳，剩余 1 pt 不是“小码专属”。
