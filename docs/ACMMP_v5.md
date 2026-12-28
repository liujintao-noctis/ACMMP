# ACMMP V5 室内重建

准备好场景和模型后，先生成先验，再运行一次重建。传入 `--priors` 且没有指定 `--config` 时，重建和回放都使用构建时嵌入的 [室内 V5 配置](../config/indoor_p1_apd_v5_accuracy.yaml)。它保留四层以内的完整迭代，在匹配和融合中直接应用速度与精度改进。

## 运行

`SCENE` 包含图像、相机和 `pair.txt`。`COLMAP` 指向对应的稀疏模型，图像 ID 由 `selection/mapping.csv` 或 `scene.json` 对齐。没有稀疏轨迹时可将 `--colmap-dir "$COLMAP"` 替换为 `--master-run "$ANCHORS"`，读取同场景的深度和代价地图。锚点可以用 `--fusion-mode 0 --save-cost 1` 单独准备。

`DA3_MODEL` 指向本地 DA3-LARGE-1.1 目录，`MOGE_MODEL` 为第一代 MoGe ViT-L 的模型文件。`DA3_REPO`、`MOGE_REPO` 是相应的 Python 工程。`PRIORS` 和 `OUT` 使用新的目录。以下在源码根目录运行。

```bash
BIN=install/bin
python3 tools/generate_priors.py --scene "$SCENE" --out "$PRIORS" \
  --colmap-dir "$COLMAP" --mode da3_moge_fast --fast-local --align-windows \
  --da3-repo "$DA3_REPO" --da3-model "$DA3_MODEL" \
  --moge-repo "$MOGE_REPO" --moge-model "$MOGE_MODEL" \
  --max-edge 1600 --moge-max-edge 640

"$BIN/acmmp_reconstruct" --input "$SCENE" --priors "$PRIORS" --output "$OUT"
```

本地快速组合默认使用 4 帧窗口、步长 2、504 推理尺寸、4×3 局部仿射网格和 512 个 MoGe tokens。改变重建长边时让 `--max-edge` 与 `--max-size` 一致。可直接使用安装包内的 `share/acmmp/tools/generate_priors.py`。自动加速的适用条件、运行计数和逐文件校验见 [V5 速度说明](ACMMP_v5_speed.md)。

| 输入 | 重建与回放行为 |
|---|---|
| 提供先验，省略配置 | 使用室内 V5 预设，重建长边上限 1600，启用九点 APD 和加权融合 |
| 明确指定 `--config` | 读取指定 YAML，再应用显式命令行参数。自定义 YAML 只覆盖其中列出的 SDK 默认字段 |
| 使用室内配置，未提供先验 | 跳过依赖先验的匹配与复核。实测射线仍使用亚像素采样、联合评分与可见性检查 |
| 未提供配置与先验 | 通用入口保留原图大小和 F0。显式选择 `--fusion-mode 1` 时启用加权融合的 V5 默认参数 |
| `--fusion-mode 0` | 只从参考射线输出点，不计算联合分或先验复核 |

提供了先验目录时，联合复核要求每张图的深度和置信度齐全且对齐。错误的尺寸、文件长度和缺失文件都会报错。复核只影响已有观测的取舍。若明确请求先验补全，还必须提供每张图的法向和边缘掩码。默认关闭外部匹配补全与融合补全。

## 从已有深度图开始

保留原始场景、同次运行的先验，以及重建的相机表、配对表、深度、法向和代价图。用新的 `REPLAY` 目录运行 CPU 融合，无需再次匹配。

```bash
"$BIN/acmmp_replay_fusion" --input "$SCENE" --maps "$OUT" --priors "$PRIORS" \
  --output "$REPLAY"
```

回放核对视图编号、相机内外参、地图尺寸和已有配对清单。实测地图按 `2333_00000007/depths_geom.dmb`、`normals.dmb`、`costs.dmb` 命名，先验按原始 ID 使用 `00000007_depth.dmb` 和 `00000007_conf.dmb`。已有的 `_edge.png` 限制跨边缘插值。复核不读取先验法向，补全时才读取。没有代价图的相机不能以更低代价否决另一个弱纹理点。

## 融合设置

下列字段位于 YAML 的 `fusion` 节。重建与回放均写出 `fusion.json`，记录实际采用的门限、输入有效像素数、输出点数及抽样结果。未提供先验时，实际复核系数为 0。

| 字段 | 室内默认值 | 用途 |
|---|---:|---|
| `subpixel_match` | true | 只在连续表面插值，遇到分层或空洞时使用真实采样射线 |
| `joint_min_score` / `joint_weak_min_score` | 0.17 / 0.23 | 普通和弱纹理区域的联合分下限 |
| `joint_prior_penalty` | 0.8 | 在只有一两张源图时，依据先验与实测深度的分歧提高门限，范围为 0 至 2 |
| `adaptive_joint_score` | true | 抽查多视图观测，在原始联合分通过率低时按支持数放宽门限 |
| `high_coverage_conflict_depth_ratio` | 0.005 | 高覆盖相机单票否决的深度差下限，须小于 `free_space_ratio` |

每张配对源图最多贡献一票，非配对相机只参与可见性检查。联合分在加权融合且启用 `joint_consistency` 时计算。单票否决还需要 `visibility_conflicts` 和 `visibility_all_views`。默认按光栅顺序提交并按像素占用去重。更多几何约束见[多视角筛选](ACMMP_v4.md#多视角几何筛选)。

### 用先验复核少量支持的点

用 `n` 表示当前仍可用的源相机数，不含参考相机。仅当 `n` 为 1 或 2 时，计算参考图和各源图的分歧。每次比较都在同一相机的 Z 深度单位下完成。每张图用当前观测的颜色和占用像素索引读取先验。

```text
单图分歧 = min(1, |先验 Z / 实测 Z - 1| / 0.04) × min(1, 3 × 置信度)
门限 = 原门限 × (1 + joint_prior_penalty × 平均分歧 / n)
```

对参考图和源图取平均，分母是 `n + 1`。无效深度或无效置信度的分歧按零计算。该规则不增加支持票数，不把先验坐标写入点云，也不覆盖原始深度图。补全需要显式设置 `prior_completion: true`。

### 恢复实拍中的多视图支持

先对各图均匀分配约 16,384 个抽样位置，在占用去重、亚像素插值和先验复核前，用最近像素测量原始联合分通过率。仅统计通过基础几何、法向、支持数和基础自由空间要求且至少有三张源图支持的候选。这里统计的是全视角冲突复核之前的结果。

令 `N` 为合格样本数，`P` 为其中原始联合分通过数。少于 128 个合格样本或少于 16 个通过样本时，不放宽门限。其余情况按以下公式计算。关闭开关时，系数恒为 1。

```text
有效支持上限 = clamp((N - P) / (2 × P), 1, 4)
联合分倍率 = sqrt(min(n, 有效支持上限))
```

通过率至少三分之一时，倍率保持 1。单源观测也始终保持 1。最终用各源得分的算术平均乘以倍率，要求严格高于门限。融合先应用倍率，再用两种纹理门限中的较小值提前排除低分候选。像素占用发生变化时，按剩下的源图重算。重建和回放的 `fusion.json` 记录 `joint_sample_eligible`、`joint_sample_passed` 和 `joint_support_cap`，便于确认是否触发。

### 哪些相机可以单独否决

沿用同一批抽样，按相机分别统计。每张图至少抽到 64 个位置，其中至少三分之一有三张以上源图支持且通过原始评分，才允许它单独否决。这里分母包含无深度和支持不足的位置。只在一小片纹理上取得高分的相机很难满足这项要求。

将弱纹理参考点投影到检查相机，用最近像素的实测 Z 计算 `(实测 Z − 投影 Z) / 实测 Z`。在预设中，差值大于 0.5% 且不超过 4% 才能单票否决。上界采用已有的 `free_space_ratio`。深度跳变较大时，最近像素可能落在遮挡边界的另一层，此时仍需多张相机确认冲突。

视线夹角不得超过 80°。检查像素也处于弱纹理区时，必须两边都有代价图且检查图代价更低。孔洞和被近物体遮挡的投影不计冲突。普通的多票否决规则继续生效。全视图投影按相机最远深度预筛。对允许单票否决的相机，预筛取普通冲突比例与单票比例的较小值，保留可能触发任一规则的射线。

重建和回放还会记录抽样总位置数 `joint_sample_positions` 和覆盖达标相机数 `high_coverage_views`。后者可以为零，表示没有相机达标。

## SDK 3.0

通用 `Options` 的 `fusion_mode` 保持 0。选择加权融合后，三个 `Initialize` 重载共享 V5 默认参数。第三个参数 `AccuracyOptions` 用于自定义评分。旧程序传入的显式参数仍按值处理，使用新头文件编译即可得到新的成员默认值。

```cpp
acmmp::Options options;
options.fusion_mode = 1;
options.min_consistent_views = 1;
options.free_space_ratio = 0.04f;
acmmp::Reconstructor engine;
auto status = engine.Initialize(options);
```

上述示例仅设置融合。匹配的 APD 参数、线程、显存预算和分辨率由 SDK 调用方设置，参考室内 YAML。每个 `View::prior` 都含已对齐到最终深度图的相机 Z 和置信度时，融合可直接借用这批缓冲区。只为部分视图提供的匹配先验、缺少置信度的匹配先验或与最终分辨率不同的匹配先验不构成整套融合先验。

也可按 `Scene::views` 顺序显式填写 `options.fusion.priors`，该列表优先且必须完整对齐。保持缓冲区有效直至 `Reconstruct` 返回。没有融合先验时，实测评分与可见性检查仍然可用。

## 如何判断收益

固定深度、法向、代价、视图顺序和先验后再比较。1 厘米与 2 厘米应分别检查准确率、完整率和 F1。整屋网格中可能包含从未进入视野的区域。实拍无真值时，应同时比较占用体素、相同参考平面的漂移和局部厚度，单凭点数无法判断质量。
