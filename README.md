# ACMMP

Linux C++17 / CUDA 多视图稠密重建库。输入是已去畸变的针孔影像、逐帧位姿、深度范围和共视邻图。输出是深度、法线、匹配代价和带颜色及法线的世界坐标点云。

默认保留每张输入图的原始尺寸，金字塔最多 4 层，包含原图层。需要限制资源时，可用 `--max-size 1000` 或 `reconstruction.max_image_size: 1000` 把长边限制为 1000 像素。值为 0 时按原图处理。大图请先核对主机内存与 GPU 预算。

## SDK 目录

- [公开接口](include/acmmp/acmmp.h)和[视图选择](include/acmmp/view_selection.h)对外提供内存 API，[src/sdk/](src/sdk/) 实现 SDK 入口和错误转换。
- [sdk/](sdk/README.md) 提供打包规则、外部工程接入说明和本地生成的 CPU、CUDA 两套安装目录。构建目标和安装组件统一使用 `acmmp_sdk`。
- 2.1 只提供原始 F0 融合。从 2.0 更新的 C++ 调用方请删除 `Options::fusion_stage` 并使用配套头文件重新构建。

## 使用稀疏轨迹自动选帧

给定已去畸变的 COLMAP 针孔模型，CPU 读取观测关系，筛选参考图和最多 8 张邻图。每个参考图的全部入选邻图送入 CUDA，逐像素处理无效投影和遮挡。先按下文构建、安装，再执行以下命令。新建输出目录须尚未存在。

```bash
python3 install/share/acmmp/tools/convert_colmap.py /path/to/rectified /path/to/selected \
  --config install/share/acmmp/config/selection.yaml
install/bin/acmmp_reconstruct --input /path/to/selected --output /path/to/dense \
  --config install/share/acmmp/config/selection.yaml
```

旧版目录输入和内存接口仍可使用。2.1.1 客户端在原接口上可继续使用。详见[选帧和融合说明](docs/ACMMP开发与使用说明.md#自动选帧和融合回放)及[稀疏输入示例](examples/select_from_memory.cc)。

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

见 [开发与使用说明](docs/ACMMP开发与使用说明.md)、[版本记录](RELEASE.md) 和 [内存示例](examples/reconstruct_from_memory.cc)。

## 原始工作与许可证

基于 Qingshan Xu、Weihang Kong、Wenbing Tao 和 Marc Pollefeys 的 [Multi-Scale Geometric Consistency Guided and Planar Prior Assisted Multi-View Stereo](https://ieeexplore.ieee.org/document/9863705)，IEEE TPAMI, 2022。感谢原作者和相关的 [ACMH](https://github.com/GhiXu/ACMH)、[ACMM](https://github.com/GhiXu/ACMM)、[ACMP](https://github.com/GhiXu/ACMP)、Gipuma 与 COLMAP 项目。保留原 [MIT 许可证](LICENSE) 和转换器的作者声明。
