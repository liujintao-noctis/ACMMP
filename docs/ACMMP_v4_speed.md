# 室内 APD 参数迁移

原来分开的核心、提速、稳健融合和预览预设已统一为 [室内 V5 配置](../config/indoor_p1_apd_v5_accuracy.yaml)。旧实验所用的精确参数可以从对应提交的配置文件查阅。新任务使用[同一条重建命令](ACMMP_v5.md#运行)。手动选择紧致内核、分层缓存或 DA3 特征复用的步骤已移除，见[自动加速条件](ACMMP_v5_speed.md)。

## 如何保留不同的实验目的

- **完整重建**　默认各层两次传播精修、两轮几何一致性，保留深度、法向、代价及点云。精度设置直接参与本次融合。
- **快速预览**　可在自定义 YAML 的 `reconstruction` 中将 `final_patchmatch_iterations` 和 `final_geometric_iterations` 设为 1。这会改变最细层求解次数，点云可能不同。前者为 0、后者为 -1 时沿用各层公共设置。
- **独立表面去重**　按需要在 `fusion` 中设置 `robust_3d_fusion`、`decouple_support_dedup`、`max_plane_dist_ratio` 等几何约束。这类实验会改变输出和内存需求，可通过回放比较。独立去重可能使用临时文件，优先使用 SDK 的 `scratch_directory`，未指定时使用 `TMPDIR`。
- **输出预算**　`output` 中的 `save_depth`、`save_normal`、`save_cost` 控制写盘。全部关闭时仍用完整的内存地图融合，之后无法从该输出回放。
- **其他输入**　`indoor_p0.yaml` 处理无外部先验的平面场景，`indoor_p1.yaml` 和 `indoor_p1_completion.yaml` 提供不使用 APD 的先验匹配和补全。通用配置及稀疏选帧入口各自保留。

算法参数仍可在 YAML 中指定。先验补全需要显式请求，传入先验目录本身只提供观测。旧程序使用 SDK 3.0 的结构体布局可以继续链接同一主版本的库。
