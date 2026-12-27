# ACMMP v5 室内精度配置

[`indoor_p1_apd_v5_accuracy.yaml`](../config/indoor_p1_apd_v5_accuracy.yaml) 适合已经有对齐先验、希望保留小尺度表面细节的场景。与 [v4 核心版](ACMMP_v4.md) 共用先验、配对图和 CUDA 匹配设置。变化集中在 CPU 融合。既有 v4 配置和 SDK 初始化入口保持原来的行为。

## 从已有深度图开始

准备场景目录 `SCENE`、v4 核心版或[兼容加速版](ACMMP_v5_speed.md#运行)的完整输出目录 `MAPS`、同次运行的先验目录 `PRIORS` 和一个不存在的输出目录 `OUT`。`BIN` 为编译或安装后的可执行程序目录。以下命令不重新估计深度。

```bash
"$BIN/acmmp_replay_fusion" --input "$SCENE" --maps "$MAPS" --priors "$PRIORS" \
  --output "$OUT" --config config/indoor_p1_apd_v5_accuracy.yaml \
  --cpu-threads 6 --host-memory-mb 6144
```

缓存应包含 `views.csv`、`input_pairs.txt` 及各视图的 `depths_geom.dmb`、`normals.dmb`、`costs.dmb`。先验按原始视图 ID 命名，例如 `00000007_depth.dmb` 和 `00000007_conf.dmb`。缺少其中一项或无法对齐时，程序在创建结果目录前报错。已有的 `_edge.png` 用于限制跨边界插值。仅做深度复核时，回放不加载先验法向图。

从原图重建时，沿用 [v4 先验生成方法](ACMMP_v4.md#选定配置)，保持 `--max-edge` 与 `--max-size` 一致。下面用 1600 像素长边为例。

```bash
"$BIN/acmmp_reconstruct" --input "$SCENE" --output "$OUT" --priors "$PRIORS" \
  --config config/indoor_p1_apd_v5_accuracy.yaml --max-size 1600 \
  --save-cost 1 --cpu-threads 6 --host-memory-mb 6144 --gpu-memory-mb 6144
```

## 融合设置

| `fusion` 字段 | 默认 | v5 | 作用 |
|---|---:|---:|---|
| `subpixel_match` | false | true | 在连续的源图表面插值逆深度和法向。遇到分层或空洞时，只能使用真实采样射线 |
| `joint_prior_penalty` | 0 | 0.8 | 只有一两张源图支持时，根据先验和实测深度的分歧提高验收门限，范围为 0 至 2 |
| `adaptive_joint_score` | false | true | 抽查几何一致的多视图观测。联合分大面积拒绝这类观测时，按支持数放宽门限 |
| `high_coverage_conflict_depth_ratio` | 0 | 0.005 | 实测覆盖充分的相机可以独立否决同一深度层内的弱纹理候选。0 关闭，取值须小于 `free_space_ratio` |

三项新设置要求 `fusion_mode: 1` 且 `joint_consistency: true`。覆盖率复核另需 `visibility_conflicts: true` 和 `visibility_all_views: true`。重建和回放均接受 `--joint-prior-penalty`、`--adaptive-joint-score` 和 `--high-coverage-conflict-depth-ratio` 覆盖 YAML。回放还可用 `--subpixel-match` 单独切换采样。以 0 或 1 表示布尔值。

v5 保持普通区域门限 0.17，将弱纹理门限从 0.22 调至 0.23。每张配对源图最多贡献一票。重投影、相对深度、法向、自由空间和全视角弱纹理冲突检查仍有效。非配对相机只参与冲突判定。保留原有像素占用去重，不需要外部排序。两个先验补全开关均关闭。

### 用先验复核少量支持的点

用 `n` 表示当前仍可用的源相机数，不含参考相机。仅当 `n` 为 1 或 2 时，计算参考图和各源图的分歧。每次比较都在同一相机的 Z 深度单位下完成。每张图用当前观测的颜色和占用像素索引读取先验。

```text
单图分歧 = min(1, |先验 Z / 实测 Z - 1| / 0.04) × min(1, 3 × 置信度)
门限 = 原门限 × (1 + joint_prior_penalty × 平均分歧 / n)
```

对参考图和源图取平均，分母是 `n + 1`。无效深度或无效置信度的分歧按零计算。该规则不增加支持票数，不把先验坐标写入点云，也不覆盖原始深度图。回放时，以往单独传入 `--priors` 会默认开启先验补全。在复核系数大于零时，补全必须单独明确开启。

### 恢复实拍中的多视图支持

先对各图均匀分配约 16,384 个抽样位置，在占用去重、亚像素插值和先验复核前，用最近像素测量原始联合分通过率。仅统计通过基础几何、法向、支持数和基础自由空间要求且至少有三张源图支持的候选。这里统计的是全视角冲突复核之前的结果。

令 `N` 为合格样本数，`P` 为其中原始联合分通过数。少于 128 个合格样本或少于 16 个通过样本时，不放宽门限。其余情况按以下公式计算。关闭开关时，系数恒为 1。

```text
有效支持上限 = clamp((N - P) / (2 × P), 1, 4)
联合分倍率 = sqrt(min(n, 有效支持上限))
```

通过率至少三分之一时，倍率保持 1。单源观测也始终保持 1。最终用各源得分的算术平均乘以倍率，要求严格高于门限。融合先应用倍率，再用两种纹理门限中的较小值提前排除低分候选。像素占用发生变化时，按剩下的源图重算。回放的 `fusion.json` 记录 `joint_sample_eligible`、`joint_sample_passed` 和 `joint_support_cap`，便于确认是否触发。

### 哪些相机可以单独否决

沿用同一批抽样，按相机分别统计。每张图至少抽到 64 个位置，其中至少三分之一有三张以上源图支持且通过原始评分，才允许它单独否决。这里分母包含无深度和支持不足的位置。只在一小片纹理上取得高分的相机很难满足这项要求。

将弱纹理参考点投影到检查相机，用最近像素的实测 Z 计算 `(实测 Z − 投影 Z) / 实测 Z`。在预设中，差值大于 0.5% 且不超过 4% 才能单票否决。上界采用已有的 `free_space_ratio`。深度跳变较大时，最近像素可能落在遮挡边界的另一层，此时仍需多张相机确认冲突。

视线夹角不得超过 80°。检查像素也处于弱纹理区时，必须两边都有代价图且检查图代价更低。孔洞和被近物体遮挡的投影不计冲突。普通的多票否决规则继续生效。全视图投影按相机最远深度预筛。对允许单票否决的相机，预筛取普通冲突比例与单票比例的较小值，保留可能触发任一规则的射线。

回放记录抽样总位置数 `joint_sample_positions` 和满足覆盖要求的相机数 `high_coverage_views`。如要单独评估该项，保持其余参数不变并传入 `--high-coverage-conflict-depth-ratio 0`。

## SDK 3.0

原有 `Initialize(options)` 和 `Initialize(options, performance)` 均关闭新增能力。使用三参数重载时，调用方为 `options.fusion.priors` 按 `Scene::views` 顺序提供最终深度图分辨率的相机 Z 和置信度，保持缓冲区有效直至 `Reconstruct` 返回。仅开启自适应联合分时无需提供融合先验。

```cpp
// scene 的图像和先验已经对齐到最终深度图尺寸。
options.fusion_mode = 1;
options.min_consistent_views = 1;
options.fusion.joint_consistency = true;
options.fusion.subpixel_match = true;
options.fusion.visibility_conflicts = true;
options.fusion.visibility_all_views = true;
options.fusion.priors.clear();
for (const auto& view : scene.views) options.fusion.priors.push_back(view.prior);
acmmp::AccuracyOptions accuracy;
accuracy.joint_prior_penalty = 0.8f;
accuracy.adaptive_joint_score = true;
accuracy.high_coverage_conflict_depth_ratio = 0.005f;
auto status = engine.Initialize(options, performance, accuracy);
```

上例展示如何传递新增选项。复现预设时，匹配参数、联合门限和冲突门限也应采用同一份 YAML 中的值。重新调用原有初始化入口会清除上次的精度选项。

## 如何判断收益

固定深度、法向、代价、视图顺序和先验后再比较。1 厘米与 2 厘米应分别检查准确率、完整率和 F1。整屋网格中可能包含从未进入视野的区域。实拍无真值时，应同时比较占用体素、相同参考平面的漂移和局部厚度，单凭点数无法判断质量。
