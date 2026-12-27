# ACMMP v4 密集点云实验

v4 仍输出 `ACMMP_model.ply`。新增算法默认关闭。启用前先确定输入图像、相机、配对图和先验分辨率，分别记录先验、深度估计、融合、评测的时间。历史配置保留原有匹配策略，跨版本的 CUDA 浮点结果可能有差异。从 SDK 2.x 升级的应用需使用配套的 `View` 和 `Options` 头文件重新编译。

## 选定配置

核心版使用 DA3-LARGE-1.1 与 MoGe-1 ViT-L。DA3 按每块 4 帧、步长 2 运行，先独立对齐再融合。匹配开启中心补采和自适应扩展，保留原局部精修。融合至少需要参考相机与一台源相机，所有相机参加低纹理冲突检查。稳健版使用相同深度图，增加亚像素采样、表面距离约束、稳健位置估计和空间去重。

以下示例中的 `SCENE` 为已有场景，`COLMAP_DIR` 为对应的稀疏模型，`OUT` 为独立的新实验目录，`BIN` 指向安装后的可执行程序目录。需要先配置模型代码和权重路径。没有稀疏模型时可改用 `--master-run` 指向同场景的原版深度和代价缓存。先验生成独立于 C++ YAML，必须保留对应参数。

```bash
python3 tools/generate_priors.py --scene "$SCENE" --out "$OUT/priors" \
  --mode da3_moge_fast --align local_affine --align-windows --local-grid 4x3 \
  --process-res 504 --chunk-size 4 --stride 2 --max-edge 1600 \
  --da3-model "$DA3_LARGE" --da3-repo "$DA3_REPO" \
  --moge-model "$MOGE_V1" --moge-repo "$MOGE_REPO" --moge-version 1 \
  --moge-max-edge 640 --moge-tokens 512 --colmap-dir "$COLMAP_DIR"

"$BIN/acmmp_reconstruct" --input "$SCENE" --output "$OUT/core" \
  --config config/indoor_p1_apd_v4_core.yaml --priors "$OUT/priors" \
  --max-size 1600 --save-cost 1 --host-memory-mb 6144 --gpu-memory-mb 6144

"$BIN/acmmp_replay_fusion" --input "$SCENE" --maps "$OUT/core" --output "$OUT/robust" \
  --config config/indoor_p1_apd_v4_fusion.yaml --cpu-threads 6 --host-memory-mb 6144
```

调整长边时同时修改 `--max-edge` 和 `--max-size`。3200 像素的稳健融合重放可以将主机内存预算改为 12288 MiB。共享设备上按本机约定设置缓存与 GPU 互斥锁。独立去重的外部排序可能需要较大的临时文件，优先使用 SDK 的 `scratch_directory`，未指定时使用 `TMPDIR`，两者都未设置时使用系统临时目录。指定的目录不可写会报错。

## 多视角几何筛选

以下字段属于 `fusion`，仅作用于 `fusion_mode: 1` 的实测深度。重放时下划线换成连字符，开关用 0 或 1。直接重建使用 YAML。支持视图数不包含参考相机。

| 字段 | 默认值 | 用途 |
|---|---:|---|
| `joint_consistency` | false | 对通过基础几何门限的不同源相机取联合得分均值 |
| `joint_normal_deg` | 10 | 法向夹角须小于该值，也须满足原有法向门限 |
| `joint_min_score` | 0.30 | 普通区域均值须高于该值 |
| `joint_weak_min_score` | 0.45 | 弱纹理区域均值须高于该值 |
| `reliability_max_var` | 16 | 原始图像 3×3 灰度方差低于该值视为弱纹理，灰度范围 0 至 255 |
| `visibility_conflicts` | false | 检查弱纹理点是否侵入配对相机已观测的自由空间 |
| `visibility_all_views` | false | 在冲突检查已打开时，允许额外相机否决弱纹理候选。非配对相机不增加支持票数 |
| `conflict_depth_ratio` | 0.01 | 投影深度小于源观测深度的 99% 时记为冲突候选 |
| `strong_conflict_views` | 2 | 达到该数目的有纹理冲突时拒绝 |
| `weak_conflict_views` | 4 | 达到该数目的更低代价弱纹理冲突时拒绝 |

对源相机 j，令 e 为往返像素误差，r 为回投到参考相机后的相对 Z 误差，θ 为单位世界法向夹角（弧度）。每票得分为 `exp(-e - 200*r - 10*θ)`。在使用占用掩码的路径，评分发生在重查占用之后。独立去重路径按稳健估计保留的观测证据排序。

冲突判定读取最近的原始测量射线，排除孔洞、被更近物体遮挡的投影及视线夹角超过 80° 的相机。没有代价图时无法确立两个弱纹理观测的可靠性顺序。传统自由空间检查在原有阶段继续生效。若使用 `min_consistent_views: 1`，每个输出点仍至少需要两台相机，建议与联合评分一起使用。

## CUDA 匹配

以下开关放在 `reconstruction`，也可通过对应的连字符命令行参数覆盖。

| 字段 | 作用 |
|---|---|
| `center_cross` | 在 11×11、步长 2 的原始 36 点窗口上加入中心和四个距离为 2 的轴向点。参考统计、初始化、共享内存、传播、精修与扩散使用同一套采样位置 |
| `adaptive_propagation` | 对缺乏匹配证据的方向扩展搜索，保护已收敛像素，读取冻结快照，受外部边缘与深度跳变约束，保持八个候选槽位 |
| `spherical_refinement` | 在法向切平面上选择扰动方向。根据源相机投影对参考深度的导数缩小局部深度搜索范围，最大仍为深度的 2% |

## 基础模型先验

`tools/generate_priors.py` 的 `--da3-model` 可指定本地 DA3 权重目录。使用 MoGe-2 时需同时指定 `--moge-version 2` 和含原生法向头的 `--moge-model`。组合模式沿用 DA3 深度与置信度，MoGe-2 输出相机坐标法向和辅助边缘。单独使用 MoGe 时仍按相机 Z 深度对齐稀疏点。

通过 `--colmap-dir` 加载稀疏点时，优先按 `selection/mapping.csv` 中选中的图像 ID 匹配，否则按 `scene.json` 中的文件名匹配。COLMAP 读取阶段每个视图至少需要 20 个有效前方观测。缺少该视图的稀疏记录时，可提供 `--master-run` 作为锚点来源。先验工具不会覆盖同名输出，请为每次运行选择独立目录。

`--align-windows` 对同一帧的各窗口预测分别对齐稀疏点，再按局部置信度、拟合残差与深度一致性进行合并。不同表面的冲突观测不会被等权平均。每个窗口至少需要 10 个有效锚点，缺乏锚点的预测不会投票。所有窗口均无锚点时，输出无效深度和零置信度，并在 `prior_report.json` 记录空的 `window_fits`。

用 `--holdout-fraction 0.2 --holdout-seed 42` 独立验证拟合。各窗口使用相同的留出编号，验证时不会用留出深度估计权重。最终生产先验重新使用全部有效锚点。报告中的跨视图百分位统计对象是每张图的误差中位数。

## 评测注意事项

比较融合时固定深度、法向、代价、相机和配对文件。比较模型时固定分块大小、步长、推理尺寸和融合策略。大模型的显存需求随分块变化，可先从长边 504、每块 4 帧、步长 2 开始测量。平面漂移和局部厚度应使用相同的参考平面与场景单位。无米制真值的实拍数据仅报告几何代理量。
