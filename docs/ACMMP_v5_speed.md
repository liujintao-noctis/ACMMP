# 室内 v5 无损加速

沿用 `indoor_p1_apd_v4_fast.yaml`。两个可选开关分别控制先验特征复用和 CUDA 特化。对照时，保留相同的相机、配对、稀疏锚点、模型权重、分辨率、随机种子和所有迭代。深度、法向、代价和点云全部写出。

## 运行

下面以 DA3-LARGE-1.1、第一代 MoGe、COLMAP 锚点和 1600 像素长边为例。使用两个新的输出目录。1200 像素输入可将 `EDGE` 设置为 1200。使用已有 MVS 锚点时，把 `--colmap-dir "$COLMAP"` 换成 `--master-run "$ANCHORS"`，两次使用同一套锚点。

```bash
EDGE=1600
python3 install/share/acmmp/tools/generate_priors.py \
  --scene "$SCENE" --out "$PRIORS" --colmap-dir "$COLMAP" \
  --mode da3_moge_fast --align local_affine --align-windows --local-grid 4x3 \
  --da3-repo "$DA3_REPO" --da3-model "$DA3_MODEL" \
  --moge-repo "$MOGE_REPO" --moge-model "$MOGE_MODEL" --moge-version 1 \
  --max-edge "$EDGE" --process-res 504 --chunk-size 4 --stride 2 \
  --moge-max-edge 640 --moge-tokens 512 --fast-local --reuse-da3-features

install/bin/acmmp_reconstruct --input "$SCENE" --priors "$PRIORS" --output "$OUTPUT" \
  --config install/share/acmmp/config/indoor_p1_apd_v4_fast.yaml --max-size "$EDGE" \
  --host-memory-mb 6144 --gpu-memory-mb 6144 --compact-protected-apd-update 1
```

## 开关、适用范围和回退

| 项目 | 启用条件 | 保持的计算与边界 |
|---|---|---|
| 复用 DA3 局部特征 | `--reuse-da3-features`，本地 DA3-LARGE DINOv2，四帧窗口、步长二 | 只处理前八个独立图像块。逐块核对 FP32 输入的位模式，重叠的两帧完全相同时复用缓存。相机条件、多视图注意力、深度头和逐窗口对齐仍收到完整窗口 |
| 缓存相机并展开采样 | `--compact-protected-apd-update 1` 或 `PerformanceOptions::compact_protected_apd_update = true` | 扩展路径限定 SM61、256 线程、共享参考图、九点 APD、收敛保护、十字采样和自适应传播同时开启，关闭球面精修。最多八张源图，逐视图区分先验是否存在和 Delaunay 轮次 |
| 先验后处理 | 自动 | 分块计算仿射网格和重叠区域，保持原插值端点、权重和归约顺序。在 `da3_moge_fast --fast-local` 下，MoGe 的 CPU 导入和装载与 DA3 推理重叠 |
| CPU 融合 | 自动，重建和回放共用 | 按行紧凑存放候选。已占用观测仍参与必要的自由空间和可见性判断。按原光栅顺序提交，源观测被取走后重新评分。全视图否决使用原始测量射线 |

去掉 `--reuse-da3-features` 即可恢复整窗推理。短尾窗、非 FP32 输入或带额外位置、掩码的块始终执行原计算。缓存按场景释放，命中数记在 `prior_report.json` 的 `da3_reused_block_views`，以“块数 × 复用视图数”计。该模式需要额外显存，实际峰值见 `peak_allocated_mib`。

CUDA 开关默认关闭，显式传 0 可覆盖 YAML。未满足扩展特化条件时，仍按原路径执行。原先的非扩展特化保持独立。两条路径均保留红黑半步的完整快照、41 个中心采样点和原始伪随机数序列。只对 6×6 采样的坐标乘加固定取整顺序，防止展开循环改变投影。

## 逐文件回归

使用基线提交 `6f4703f` 和待验提交分别编译安装。两侧均使用 v4 速度配置和 `--fast-local`。基线省略 `--reuse-da3-features` 和 `--compact-protected-apd-update 1`。先验和重建分别独立运行，再从待验源码目录执行下列命令。

```bash
python3 tests/compare_lossless.py "$BASE_OUTPUT" "$OUTPUT" \
  --reference-priors "$BASE_PRIORS" --candidate-priors "$PRIORS" > comparison.json
```

脚本按配对表核对每帧尺寸和 DMB 文件长度，对每份先验、边缘图、重建地图、相机表、配对表及二进制点云计算 SHA-256。缺失或多余的地图、错误的尺寸、任何字节差异都会返回非零退出码。仅重放已有先验时可同时省略两个先验目录。计时和机器信息随运行变化，单独保留。

匹配墙钟时间取 `levels.csv` 各层 `wall_ms` 之和减去 `stats.json` 的 `pyramid_ms`。融合和输出分别取 `fusion_ms` 和 `output_ms`。端到端时间取先验与重建两个进程的墙钟之和。双流事件可能互相覆盖，不能直接加总。跨显卡、工具链或模型版本时，请重新核对文件。

## 复用同一批地图评估精度

完成 v4 逐文件校验后，保留 `PRIORS`，将 `MAPS` 指向 `OUTPUT`，按 [v5 精度配置](ACMMP_v5.md#从已有深度图开始)回放到新目录。回放沿用紧凑观测和投影预筛，按自适应倍率评分，并为高覆盖相机保留单票否决所需的射线。此时点云会变化，分别比较准确率、完整率和 F1。回放耗时单列，避免重复计算先验和匹配耗时。
