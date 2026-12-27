# ACMMP

Linux C++17 / CUDA 多视图稠密重建库。输入是已去畸变的针孔影像、逐帧位姿、深度范围和共视邻图。输出是深度、法线、匹配代价和带颜色及法线的世界坐标点云。

通用入口默认保留每张输入图的原始尺寸，金字塔最多 4 层，包含原图层。需要限制资源时，可用 `--max-size 1000` 或 `reconstruction.max_image_size: 1000` 把长边限制为 1000 像素。值为 0 时按原图处理。大图请先核对主机内存与 GPU 预算。

## SDK 目录

- [公开接口](include/acmmp/acmmp.h)和[视图选择](include/acmmp/view_selection.h)对外提供内存 API，[src/sdk/](src/sdk/) 实现 SDK 入口和错误转换。
- [sdk/](sdk/README.md) 提供打包规则、外部工程接入说明和本地生成的 CPU、CUDA 两套安装目录。构建目标和安装组件统一使用 `acmmp_sdk`。
- [室内 V5 重建](docs/ACMMP_v5.md)直接使用亚像素融合、先验复核和自适应评分。详见[自动加速与校验](docs/ACMMP_v5_speed.md)、[几何参数](docs/ACMMP_v4.md)和[旧预设迁移](docs/ACMMP_v4_speed.md)。

## 室内 V5 重建

准备好[已对齐的先验](docs/ACMMP_v5.md#运行)后，执行一次重建即可得到最终点云。指定 `--priors` 且省略配置时，两条工具命令共用内置的 [V5 配置](config/indoor_p1_apd_v5_accuracy.yaml)，长边上限 1600 像素。输出目录必须是新目录。

```bash
install/bin/acmmp_reconstruct --input "$SCENE" --priors "$PRIORS" --output "$OUT"
```

运行后查看 `stats.json` 中的紧致核启动次数和 APD 缓存命中数，以及 `fusion.json` 中的联合评分和高覆盖相机数。需要调整融合参数时，`acmmp_replay_fusion` 可复用已有地图。没有先验时，可用 `--config config/indoor_p1_apd_v5_accuracy.yaml` 运行实测加权融合，也可用 `--fusion-mode 0` 准备锚点。

## 使用稀疏轨迹自动选帧

给定已去畸变的 COLMAP 针孔模型，CPU 读取观测关系，筛选参考图和最多 8 张邻图。每个参考图的全部入选邻图送入 CUDA，逐像素处理无效投影和遮挡。先按下文构建、安装，再执行以下命令。新建输出目录须尚未存在。

```bash
python3 install/share/acmmp/tools/convert_colmap.py /path/to/rectified /path/to/selected \
  --config install/share/acmmp/config/selection.yaml
install/bin/acmmp_reconstruct --input /path/to/selected --output /path/to/dense \
  --config install/share/acmmp/config/selection.yaml
```

旧版目录输入和 `Initialize(options)` 仍可使用。SDK 3.0 扩展了 `View` 和 `Options`，2.x 客户端需要配套头文件重新编译并链接 `libacmmp.so.3`。详见[选帧和融合说明](docs/ACMMP开发与使用说明.md#自动选帧和融合回放)及[稀疏输入示例](examples/select_from_memory.cc)。

## 快速开始

需要 CMake 3.18+、OpenCV 4 的 core、imgproc、imgcodecs、CUDA Toolkit 和支持目标显卡的编译器。启用测试时还需 GoogleTest。下面以 TITAN Xp 为例。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CUDA_ARCHITECTURES=61 -DACMMP_BUILD_TESTS=ON -DACMMP_BUILD_EXAMPLES=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/install"
./install/bin/acmmp_reconstruct --input /path/to/scene --output /path/to/new-output \
  --config config/acmmp_config.yaml
```

无 CUDA 的开发机可设置 `-DACMMP_ENABLE_CUDA=OFF` 构建 CPU 模块及其测试。该配置调用完整重建会返回 `kNoDevice`。

发布多架构 SDK 时用显式的 `CMAKE_CUDA_ARCHITECTURES` 清单。比如 `61-real;75-real;86-real;89-real;61-virtual;86-virtual` 会为所列设备生成 cubin 和 PTX。发行前用所选 Toolkit 的 `nvcc --list-gpu-code` 和 `nvcc --list-gpu-arch` 核对清单。构建目标 `acmmp_verify_cuda_sdk` 在 `build/sdk-package` 组包，并用同一工具链的 `cuobjdump` 检查实际架构。包内的 `share/acmmp/cuda-build.txt` 记录构建参数。

可按实际场景调优 CUDA 流数和棋盘更新块，例如运行 `install/bin/acmmp_benchmark --input /path/to/scene --config config/acmmp_config.yaml --output /path/to/new-profile --grid 4x1 4x2 4x4 --tiles 16x16 32x8 16x8 32x4`。工具逐次核对输出摘要，生成版本化的 `profile.json`，随后通过 `acmmp_reconstruct --profile /path/to/new-profile/profile.json` 应用。将 `cpu_threads` 和 `gpu_streams` 设为 0 时采用匹配的调优建议，正数配置优先。运行时按 GPU、驱动、构建指纹和场景特征核对配置，每层重新计算可用显存。旧版调优文件仍可提供线程和流数。

调优时附加 `--shared-gray 0 1` 可比较纹理路径和紧凑共享灰度块。共享块适用于 11×11 窗口、采样步长 2、至多 8 张源图的更新作业，并受实际内核资源限制。SM61 默认选择已验证的共享块，其他架构可以通过对应设备的调优结果启用。

见 [开发与使用说明](docs/ACMMP开发与使用说明.md)、[版本记录](RELEASE.md) 和 [内存示例](examples/reconstruct_from_memory.cc)。

## 原始工作与许可证

基于 Qingshan Xu、Weihang Kong、Wenbing Tao 和 Marc Pollefeys 的 [Multi-Scale Geometric Consistency Guided and Planar Prior Assisted Multi-View Stereo](https://ieeexplore.ieee.org/document/9863705)，IEEE TPAMI, 2022。感谢原作者和相关的 [ACMH](https://github.com/GhiXu/ACMH)、[ACMM](https://github.com/GhiXu/ACMM)、[ACMP](https://github.com/GhiXu/ACMP)、Gipuma 与 COLMAP 项目。保留原 [MIT 许可证](LICENSE) 和转换器的作者声明。
