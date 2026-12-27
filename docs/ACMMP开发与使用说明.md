# ACMMP 2.1 开发与使用

## 1. 输入约定

使用已经校正的针孔图像。每个时间点的图像都需要在同一世界坐标系中的位姿。多相机设备的相对外参只描述同一时刻的相机关系，不能单独推算设备的运动轨迹。SDK 不估计轨迹、不读取 IMU，也不会从畸变模型中直接丢掉系数。

每个参考图与它有序的源图列表构成一个 Problem。六张源图可以来自同一个物理相机的六个时刻。每个源图必须也有参考视图记录。每幅图的邻图最少满足融合支持数，最多 32 张。外部 ID 可不连续。输入顺序决定后续几何优化读取哪一代深度。

- 相机内参使用行优先 K，焦距为正，主点按左上角像素中心 (0,0) 表示，暂不支持 skew。
- T_cw 为行优先 4×4 刚体变换，采用列向量，X_camera = R × X_world + t，相机中心为 −Rᵀt。
- Depth 是相机光轴方向的 Z。世界坐标点与深度沿用输入平移的单位。单目 SfM 没有米制尺度时不能直接将误差换算成毫米。
- SDK 中 depth_min、depth_max 是最终搜索上下限。旧 cam.txt 的区间会在读取时乘以 0.6 和 1.2，工具写入时已经反算。使用旧格式时注意避免重复扩展。
- 图像缩放同步更新焦距和主点。主点按 (c + 0.5) × s − 0.5 转换，s 使用最终整数宽高对应的缩放比例。

## 2. 构建和安装

见仓库 README。默认编译 CUDA 库、两个重建入口、选帧程序和 CPU 融合回放程序。在有 CUDA 的机器上通过 CMAKE_CUDA_ARCHITECTURES 指定对应型号。OpenCV 只需要 core、imgproc、imgcodecs。默认动态链接，部署时保留匹配的 OpenCV 和 CUDA 运行环境。编译测试时开启 ACMMP_BUILD_TESTS，使用 CTest 运行，GPU 测试需可用设备。

独立下游工程使用以下 CMake，配置时传入 -DCMAKE_PREFIX_PATH=/path/to/install。

```cmake
cmake_minimum_required(VERSION 3.18)
project(acmmp_demo LANGUAGES CXX)
find_package(ACMMP CONFIG REQUIRED)
add_executable(acmmp_demo reconstruct_from_memory.cc)
target_link_libraries(acmmp_demo PRIVATE ACMMP::acmmp)
```

## 3. 转换已有数据

转换工具使用 Python 3.10+、NumPy 和 OpenCV Python。数据转换和正式重建使用独立的新目录。文件结构如下。

```text
scene/
  images/00000000.jpg
  cams/00000000_cam.txt
  pair.txt
  scene.json
```

pair.txt 首项是视图数。随后按顺序写参考 ID、源视图数以及每一对源 ID 和正分数。分数非正的源图沿用旧逻辑忽略。cam 文件按 extrinsic、4×4 矩阵、intrinsic、3×3 矩阵、深度下限/步长/层数/上限排列。读取时优先同名 JPG，也支持 PNG。scene.json 由转换工具记录输入文件名、内外参和邻接关系，CLI 直接读取 pair.txt 和 cams。

### COLMAP

```bash
python3 tools/convert_colmap.py /data/rectified_scene /data/mvs_input \
  --sources 6 --limit 96
```

要求目录内已有 images 和 sparse/0 中的 cameras.bin、images.bin、points3D.bin。支持 SIMPLE_PINHOLE、PINHOLE，转换时将 COLMAP 半像素原点统一到 SDK。使用有效稀疏点深度的 1% 和 99% 分位值估计范围，保留原有扩展系数。共视评分按共享点数，剔除三角化角度第 75 百分位小于 1° 的候选。可通过 --selection 加载含 name、sources_by_ref_id 的 CSV，通过 --split 传入带 training 名单的 JSON。--edge 用于提前生成小图。工具默认转 JPG，编码变化在 A/B 前完成。旧脚本名称仍支持传入独立的模型文件路径。

### Nova

```bash
python3 tools/prepare_nova.py /data/nova/head006 /data/mvs_head006 --count 48 --sources 6
```

这里输入已准备的 1024×720 中间左目校正图。目录中需要 images 和 geometry.npz，后者包含 K、poses、names、train、held。只读取训练列表内图像和相机矩阵，排除留出帧，不使用预制三维种子。每张图的 16×12 个射线分别在 0.4、0.8、1.6、3.2 米采样。保留源图可见且交角 1°～30° 的样本，按有效样本数选择邻图。该转换针对本批米制 Nova 输入，默认搜索 0.2～4.0 米。

## 4. 调用 SDK 与命令行

```bash
./install/bin/acmmp_reconstruct --input /data/mvs_input \
  --output /data/3DMVS/results/run_01 \
  --config config/acmmp_config.yaml --cpu-threads 4 --gpu-streams 2 \
  --gpu-memory-mb 4096 --save-cost 1
```

旧入口 ./install/bin/ACMMP /data/mvs_input 默认输出到输入目录的 ACMMP 子目录，已存在则报错。新版 CLI 先读配置，再覆盖命令行显式参数。输出目录须不存在。失败时可能留下部分诊断数据，自动化应检查返回值和 stats.json。

SDK 内存入口示例见 examples/reconstruct_from_memory.cc。先用 Options 初始化，随后构建 Scene。图像缓冲区归调用方所有，支持 Gray8、RGB8、BGR8 和带行间距的内存，请保持有效直至同步调用返回。

```cpp
acmmp::Reconstructor engine;
acmmp::Options options;
options.cpu_threads = 4;
options.gpu_streams = 2;
auto status = engine.Initialize(options);
acmmp::Result result;
if (status) status = engine.Reconstruct(scene, result);
```

大场景使用 Reconstruct(scene, sink, statistics)，由调用方实现 ResultSink。OnDepth 在调用线程按输入顺序逐图交付结果，OnPoints 每块最多 65536 个点。需要长期保存时在回调返回前复制。返回非成功 Status 可停止后续交付。小场景的 Result 接口会将结果全部保留在内存中。回调中不可对同一实例再次初始化或重入重建，可从另一线程调用 Cancel 进行协作取消。正在执行的 CUDA Kernel 会先完成。错误返回包括 code、stage、view_id 和 message。

## 5. 资源与调度

同一尺度各 Problem 的可变状态相互独立。GPU 上初次匹配完成后交由 CPU 工作池进行 Delaunay 三角剖分和先验生成，空闲流继续处理后面的图。第二轮起，位于当前参考图之前的邻图使用已算完的新深度，之后的邻图使用上一轮保留的深度。融合在行块上并行做投影和误差检查，再按原始顺序确认占用状态。

- cpu_threads 和 gpu_streams 为正数时指定并发上限。两者为 0 时优先读取匹配的离线调优配置。没有匹配的配置时，在每个金字塔层级重新测量剩余显存，结合 CPU 亲和集合、参考图数、当前层尺寸、最大源图数和主机内存预算确定线程与流的数量。
- gpu_memory_budget_mb 是本任务的显存上限，值为 0 时使用当前空闲显存扣除预留后的余额。gpu_memory_reserve_mb 用于给其他程序保留可用显存。真实整卡用量还包含驱动、上下文及其他用户进程。显存充足也不代表 GPU 算力空闲。
- host_memory_budget_mb 用于估算内部缓存及并发工作区，不能限制进程总 RSS。输入、完整 Result、系统文件缓存和第三方临时缓冲会另占内存。工作区无法容纳时返回资源错误。两代深度缓存不足时，指定 scratch_directory 允许使用自动释放的临时映射文件。CLI 使用输出目录作为临时目录。
- 默认两次 PatchMatch 迭代、两轮几何一致性、启用平面先验。融合默认至少 2 张源图通过重投影小于 2 像素、相对深度误差小于 1% 的联合检查。

### 输出分辨率与层数

从 2.1.1 开始，`Options::max_image_size` 与 YAML 中的 `reconstruction.max_image_size` 默认为 0，保留每张输入图的宽高和内参。命令行 `--max-size 0` 也可覆盖旧配置中的正数。2 至 65535 的整数指定最长边上限，小图不会被放大。

每张图从最终长边开始，按整数除以 2 生成各层长边。长边不超过 `min_scale_size`（默认 200）或已缩小 3 次时停止。金字塔包含最终层，总共最多 4 层。各层由输入图直接缩放，按实际宽高比重算像素中心及焦距。混合尺寸时按场景最大层数调度，较小的图达到目标尺寸后保持该尺寸。

### 离线调优

```bash
./install/bin/acmmp_benchmark --input /data/mvs_input --output /data/tune_01 \
  --config config/acmmp_config.yaml --repeat 3
./install/bin/acmmp_reconstruct --input /data/mvs_input \
  --output /data/3DMVS/results/run_02 --profile /data/tune_01/profile.json
```

每轮单进程依次测试 CPU 和流配置。首轮预热，正式计时取中位数。输出签名不同直接中止，耗时距最快不超过 5% 时优先较少流、较少 CPU 线程。工具默认只保留各次统计与签名，--keep-trials 保留各次完整结果。未传 `--max-size` 时沿用重建配置。调优文件的 `edge` 为最终层实际最大长边。硬件、分辨率或输入模式改变后建议重新调优。

## 6. 输出与评价

- ACMMP_model.ply 是小端二进制。每点 27 字节，依次为 XYZ、世界法向 XYZ 的 float32 与 RGB 的 uint8。
- views.csv 按实际输出尺寸记录 ID、K 和按行展开的 T_cw。原图名称见输入的 scene.json。
- 2333_XXXXXXXX 下的 depths_geom.dmb、normals.dmb、costs.dmb 为四个小端 32 位整数头和行优先 float32 数据。头字段依次为 1、高、宽、通道数。法线为三通道，其他为单通道。深度 0 表示无效。代价不是概率，未经融合的深度不能当作几何真值。
- save_intermediate 会在 intermediate 下逐层逐轮写出深度、代价和法线。round_0 表示光度及先验处理后，后续轮次对应几何优化。save_triangulation 开启三角剖分图。SDK 使用这两个选项时需提供新的 diagnostics_directory。
- stats.json 的 total_ms 包括 SDK 计算及回调耗时，文件输入解码、进程启动和最终关闭文件额外计时。各流与 CPU 任务重叠，累计阶段时间不能相加代替总耗时。gpu_bytes 是显式分配的保守估算。gpu_wait_ms 和 cpu_wait_ms 是调度器未取得进展而等待对应任务的时间。

```bash
python3 tools/evaluate_reconstruction.py /data/3DMVS/results/run_02 /data/quality_02 \
    --baseline /data/3DMVS/results/run_01
```

需启用深度、法线、点云输出。基准比较额外依赖 SciPy。报告统计共同有效像素相对深度差和两方向各最多 10 万点到另一完整点集的最近邻距离。可添加 --board 检验本次 Nova 的 Z=0 板面，采用世界 X、Y 绝对值小于 0.95、0.70 米的内部区域。评测用输入射线与已知板面的交点划定范围，同时报告有效覆盖率和离群点。标定板参与过相机位姿估计，板面结果只能用于条件一致性检查。

## 自动选帧和融合回放

### 从 COLMAP 输入

模型目录为 `images/` 和 `sparse/0/{cameras,images,points3D}.bin`。必须保留点 ID 和二维观测。XYZ 点云单独投影无法确定遮挡。支持的模型为已校正的 PINHOLE 和 SIMPLE_PINHOLE。输入图和模型像素方向应相同，转换时忽略 EXIF 方向。以安装包为例执行以下命令。

```bash
SDK="$HOME/ACMMP/install"
CFG="$SDK/share/acmmp/config/selection.yaml"
python3 "$SDK/share/acmmp/tools/convert_colmap.py" /path/to/model /path/to/selected \
  --config "$CFG" --timestamps /path/to/timestamps.csv
"$SDK/bin/acmmp_reconstruct" --input /path/to/selected --output /path/to/dense \
  --config "$CFG" --save-cost 1
"$SDK/bin/acmmp_replay_fusion" --input /path/to/selected --maps /path/to/dense \
  --output /path/to/replayed --cpu-threads 4
```

无时间信息时省略 `--timestamps`。CSV 表头为 `name,timestamp_us`，name 与稀疏模型中的文件名完全相同。用源码目录运行时显式传 `--selector /path/to/build/acmmp_select_views`。使用 `--split` 可指定包含 training 列表的 JSON。自动模式不混用旧 `--sources`、`--selection` 或 `--limit`。Python 做二进制模型适配，acmmp_select_views 从标准输入接收适配后的几何和影像路径，调用 C++ PrepareScene。每次使用新的输出目录。若选图未通过，查看同名 .failed 目录中的诊断和标准错误。

CLI 按文件名排序并为输入分配从 0 开始的 ID。选图后按入选图的相对顺序重新连续编号，mapping.csv 保留输入索引、COLMAP image_id、原文件名和输出编号。重建随机种子包含 view_id，CLI 与内存对比要统一最终编号和像素。图像质量计算使用编码前的校正灰度图。CLI 以旧版的正深度分位数区间作为固定搜索范围，以便在相同输入上比较不同选图方法。

### 内存 SDK

```cpp
#include <acmmp/acmmp.h>
#include <acmmp/view_selection.h>

acmmp::Status Build(const acmmp::SparseScene& input, acmmp::ResultSink& sink,
                    acmmp::SelectionReport& audit, acmmp::Statistics& stats) {
  acmmp::SelectionOptions selection;
  acmmp::Scene scene;
  auto status = acmmp::PrepareScene(input, selection, scene, audit);
  if (!status) return status;
  acmmp::Options options;
  options.top_k = 0;
  acmmp::Reconstructor engine;
  status = engine.Initialize(options);
  if (!status) return status;
  return engine.Reconstruct(scene, sink, stats);
}
```

示例 examples/select_from_memory.cc 演示稀疏点、影像 ID、二维观测和可选时间戳。调用方持有图像缓冲区直至重建结束。PrepareScene 保留原始 ID 和相对顺序，两个深度边界均为 0 时由有效轨迹推导。无 GPU 时仍可运行选帧和融合回放。旧 Reconstruct(Scene) 可直接接收指定源图列表，最大 32 张。SDK 的 Options 默认 top_k 为 4，自动选帧示例和 selection.yaml 设置为 0。CLI 检测到 selection/selection.json 时默认 0，显式的配置值优先。

### 帧和图对资格

* 单帧逐点检查正深度、图内投影和重投影误差 ≤2 像素。一个点在同一帧有多次观测，只要一条合格就计一次。初始门槛是 80 个有效点，覆盖 8×6 网格中的至少 8 格。点数和格数依赖特征密度，换数据源时先查 frames.csv。
* 图对至少共享 20 个有效点，在两张图中分别覆盖至少 4 格，三角化角 P75 至少 1°。按照 min_pair_score 过滤基础分。默认 valid_shared_points 采用有效共视点数 M。combined 分数为 M × (0.80 + 0.05 O + 0.05 P + 0.05 A + 0.03 D + 0.02 T)。O 为 2M/(Ni+Nj)，P 为 4 个深度层双向视野投影重叠率的几何平均，D 为光轴夹角余弦的非负部分。A 是逐点角度梯形权重的均值，转折点为 1°、5°、18°、45°。T 为 exp(−时间差/τ)，τ 是正间隔中位数的 3 倍。时间项关闭、缺失或时间回退时去掉该项，剩余权重除以 0.98。无硬时间窗口。
* 逐轮按基础分与覆盖增益选取邻图。未有支持、恰好一张支持、已有至少两张支持的观测分别记 1、1.5、0.1。每轮基础分乘 (1−w)+w×G/max(1,Gmax)，w 默认 0.5，Gmax 取本轮原候选集合的最大值，已选图不重复入选。若局部选择使图断开，保留必要合格连接并标记 bridge。少于 2 个邻图的影像被逐轮排除，剩余图不连通时返回错误。
* frame_selection.mode 为 all、fixed 或 auto。all 使用合格图集合。fixed 要求配置 max_reference_views。auto 在保持连通性和最低支持数的前提下，按清晰度、曝光、网格密度、新增覆盖及相近位姿冗余排序尝试缩减视图。以全量合格图内可获得至少两张入选邻图支持的轨迹为分母，分子要求同一轨迹在子图也获得两张支持。默认目标 0.90，max_reference_views=0 表示无上限。预算无法满足时明确报错。
* selection/frames.csv、pairs.csv、sources.csv 分别记录单帧、共享有效点的无向图对和逐轮入选的有向边。pair.txt 保存入选基础分，源图顺序遵循选择轮次。SDK 仍按像素 NCC 评价局部匹配。matching.csv 记录提交的邻图数量、初始化 K 上限、最终有效深度像素及各轮 GPU 核心累计毫秒数。不同流的耗时可能重叠，不能将总和当作墙钟。

### 融合

保留同一输入目录和重建产生的 views.csv、深度及法线 DMB。acmmp_replay_fusion 验证尺寸、内外参以及编号，存在 input_pairs.txt 时还核对邻图 ID 和顺序。旧缓存需由调用方核实邻图来源。未指定配置或先验时默认使用 F0。提供 `--priors` 且省略 `--config` 时，重建和回放均采用[室内 V5 配置](ACMMP_v5.md)，只需一张配对源图通过联合检查。每个候选深度在邻图中取样再投回参考图。通用 F0 默认至少 2 张未占用的邻图同时满足回投误差小于 2 像素、相对深度差小于 1%。使用 --config 可更改这三项门槛。离线回放与在线重建共用同一个 CPU 函数。

回放命令无需指定阶段。旧 YAML 中的阶段字段只接受 0。回放按 views.csv 的相机与编号核对输入，并在有 input_pairs.txt 时核对邻图 ID 和顺序。重建和回放的 `fusion.json` 记录几何门槛、非零深度、输出点数和实际评分参数。回放会加载整批缓存，若超出主机预算，按实际可用内存调整 --host-memory-mb。

### 逐层调度与性能复核

`cpu_threads: 0`、`gpu_streams: 0` 为自动配置，设置明确的正数可复现固定上限。selection.yaml 采用自动配置。旧普通配置的显存预算仍为 4096 MiB，新选图配置的预算为 0，默认预留 3072 MiB。共享机器上应视需求提高预留量。单独的 CPU 选图不分配 CUDA 显存。

1. 以本层最大分辨率估计每条 CUDA 流的平面、代价、随机状态、掩码、颜色参考缓存，另为每条并发任务保留参考图、源图以及关联深度的纹理空间。GPU 预算留出 32 MiB 管理余量，剩余显存允许复用更多纹理。
2. 自动配置优先为每条流配置两名 CPU 工作线程，受当前进程可用逻辑处理器数量和参考图数量限制。CPU 工作线程准备影像和平面先验，CUDA 流负责异步提交各参考图的问题。后续几何轮次遵守已选邻图的依赖顺序，实际同时运行的任务数可能小于流数量。
3. 主机预算同时覆盖跨层保留的深度、双代深度、临时浮点图、在途先验、锁页传输缓冲区和融合掩码。优先减少并发以避免磁盘映射，仅在内存内方案均放不下且配置了 scratch_directory 时使用映射。调用者保存的输入和返回结果、第三方临时分配不计入该估算。
4. `levels.csv` 逐层记录分辨率、实际线程与流数、探测到的空闲显存、可用预算、单流工作区、纹理数量上限、估算主机缓冲、是否映射及该层墙钟毫秒。stats.json 的 threads、streams 对应最终层。对比性能时仅比较相同输入、无其他 GPU 任务的总耗时。离线调优不把每次都会变化的计时字段作为结果指纹。
