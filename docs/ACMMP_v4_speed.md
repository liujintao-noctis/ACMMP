# 室内 v4 的速度配置

推荐使用 `indoor_p1_apd_v4_fast.yaml` 搭配先验生成器的 `--fast-local`。它保留 v4 核心版的原始更新内核、全部迭代、视图配对、联合评分和全视图冲突检查。配置相对 `indoor_p1_apd_v4_core.yaml` 只启用分层参考缓存。深度、法向和代价图仍然落盘，可以重放融合。

在 TITAN Xp 上用 DA3-LARGE-1.1、第一代 MoGe 和四帧窗口测试时：

- **与当前冻结配置对齐的新增 8 场**（启用 `center_cross: true`、`adaptive_propagation: true` 及逐窗口对齐，包含 ETH3D `delivery_area`/`relief`/`relief_2`/`terrains` 与 Replica 4 场）：总内部耗时从 `1198.42s` 降至 `1032.93s`（**−13.81%，1.16×**；ETH3D 4 场 1.19×、Replica 4 场 1.14×），**8/8** 最终点云 SHA-256 与正式版完全一致（含受显存预算限制仅缓存前缀视图的 `delivery_area 37/44` 与 `terrains 37/42`）。
- **早期 3 场对照**（ETH3D `office`/`pipes`/`kicker`，当时 `center_cross`、`adaptive_propagation` 与逐窗口对齐均关闭）：284 个先验文件、213 个地图文件及 3 份点云均与对应旧配置基线逐字节一致。

其他设备、编译器和数据需要独立验证。缓存用更多显存换取更少的重复计算。

## 运行

下面的 `DA3_MODEL` 指向 DA3-LARGE-1.1 权重目录，`MOGE_MODEL` 指向第一代 MoGe 的 `model.pt`。场景需有能将图像名映射到视图编号的 `scene.json` 或 `selection/mapping.csv`。用独立的新目录接收先验和重建结果。

```bash
python3 tools/generate_priors.py --scene "$SCENE" --out "$PRIORS" \
  --colmap-dir "$COLMAP" --mode da3_moge_fast --align local_affine --align-windows --local-grid 4x3 \
  --da3-repo "$DA3_REPO" --da3-model "$DA3_MODEL" \
  --moge-repo "$MOGE_REPO" --moge-model "$MOGE_MODEL" --moge-version 1 \
  --max-edge 1600 --process-res 504 --chunk-size 4 --stride 2 \
  --moge-max-edge 640 --moge-tokens 512 --fast-local
install/bin/acmmp_reconstruct --input "$SCENE" --priors "$PRIORS" --output "$OUTPUT" \
  --config config/indoor_p1_apd_v4_fast.yaml --host-memory-mb 6144 --gpu-memory-mb 6144
```

## 哪些设置会改变重建

| `reconstruction` 字段 | 不指定时 | 作用 |
|---|---|---|
| `final_patchmatch_iterations` | 0 | 0 沿用各层公共次数。正值指定最细层每轮的传播和精修次数，可能改变点云 |
| `final_geometric_iterations` | -1 | -1 沿用各层公共次数。非负值指定最细层的几何轮数，0 只做光度匹配。可能改变点云 |
| `cache_apd_references` | false | 对有几何轮的紧凑 APD，在显存预算内保留每层的先验、窗口统计与锚点，不缓存正在优化的平面 |
| `compact_protected_apd_update` | false | 对开启收敛保护、使用共享内存的九点 APD，减少更新内核中重复展开的几何评分指令。仅用于至多八张源图的非 Delaunay 更新。`center_cross`、`adaptive_propagation`、`spherical_refinement` 任一开启时不生效 |

最细层覆盖也适用于只有一层的场景。每层重建结束时释放参考缓存，先保留原有工作区、纹理槽和安全余量，再按输入顺序装入能容纳的参考视图。首轮完成后才允许跨流复用。没有缓存空间时仍可用原有流内工作区计算。

融合按条带并行估计，按原扫描顺序提交。若前面的像素取走了某个源观测，重新对剩余观测做完整判定，包括此前评分未达标的候选。全视图冲突仍使用原始测量射线，非配对相机只能否决。

## 极速版仅供快验

`indoor_p1_apd_v4_turbo.yaml` 与正式版对齐 `center_cross: true` 和 `adaptive_propagation: true`，将最细层每轮的传播精修次数和几何轮数分别降到 1（`compact_protected_apd_update` 保持 `false`，因为扩展匹配开启时不生效）：

- **与当前冻结配置对齐的新增 8 场**：总耗时从 `1198.42s` 降至 `674.75s`（**−43.70%，1.78×**），2 厘米综合分均值从 `83.244%` 降至 `82.391%`（**−0.853 个百分点**），7/8 场降幅超过 0.3 个百分点（最差为 ETH3D `terrains` 的 **−1.824 个百分点**，Replica 4 场降幅为 −0.300 ~ −0.630 个百分点）。
- **早期 3 场对照**（关闭 `center_cross`/`adaptive_propagation` 且当时启用特化更新）：相对当时旧基线分别变化 +1.1427、−1.8063、−1.5324 个百分点，均超过双向 0.3 个百分点容差。

极速版还将 `output.save_depth`、`save_normal` 和 `save_cost` 全部关闭。融合直接使用内存中的深度、法向和代价，仍写 `views.csv`、统计文件和 `ACMMP_model.ply`。若需要 CPU 重放，请在重建前将三项全部打开。生成先验的文件单独管理。

## 先验选择

- `--fast-local` 需要 PyTorch 2.1 或以上、本地 DA3 的 `config.json` 与 `model.safetensors`，以及可内存映射的 MoGe 检查点。按模型定义恢复共享参数，严格核验权重并跳过可视化图像转换。默认保持原有模型加载方法。
- `--moge-min-weak-fraction` 仅用于 `da3_moge_fast` 的可选快验。每幅图在长宽各缩至约四分之一的灰度图上，统计 3×3 方差小于 16 的像素占比。达到门限的视图用 MoGe，其余视图用 DA3 深度求法向和边缘。默认 0 表示全部使用 MoGe。非零时 `prior_report.json` 会列出每帧的弱纹理占比、法向来源和全场实际推理帧数。此选项可能改变几何质量。
- 改动分块大小、步长或 `--align-windows` 会改变深度上下文或标定方式。做速度对照时固定这些参数，单独评测变动的影响。

## SDK 与计时

旧调用 `Initialize(options)` 使用原始迭代策略。新重载 `Initialize(options, performance)` 接收 `acmmp::PerformanceOptions`。使用内存接口时默认返回全部深度图。显式设置 `depth_metadata_only = true` 时，每次 `OnDepth` 仍提供视图编号和相机，三个像素数组为空。两条接口都保留点云回调。

`runtime.profile_path` 读取硬件调优配置。实际计时见 `stats.json` 和 `levels.csv`。各层墙钟时间之和减去 `pyramid_ms` 可用于比较匹配流水线。双流的 `photo_ms`、`geom_ms` 和传输事件可能重叠。先验和重建分别计进程墙钟时间，才能覆盖 Python 导入、图像读取和文件收尾。
