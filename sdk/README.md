# ACMMP SDK

公开头文件在 `include/acmmp/`，SDK 入口实现在 `src/sdk/`，本目录管理安装与分发。应用通过 `ACMMP::acmmp` 连接共享库，无需包含仓库的内部头文件。

## 选择安装包

|工作区目录|用途|
|---|---|
|`sdk/linux-x86_64-cuda-sm61/`|为 TITAN Xp 编译的 CUDA 版本。支持完整重建、选帧与融合回放|
|`sdk/linux-x86_64-cpu/`|主机 CPU 版本。支持选帧和融合回放，完整重建返回 kNoDevice|

上述目录和压缩包是本机生成的二进制交付件，不跟踪进 Git。新检出仓库后按下文构建。安装包保留库文件的符号链接，拷贝时使用 `cp -a` 或直接解压对应 tar.gz。执行前须提供匹配的 OpenCV 运行库，CUDA 版还需要兼容的 NVIDIA 驱动及运行环境。

## 从源码生成

在 ACMMP 仓库根目录运行。开发机没有 CUDA 时使用第一组命令。

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=RelWithDebInfo -DACMMP_ENABLE_CUDA=OFF
cmake --build build-cpu --target acmmp_sdk --parallel 4
cmake --install build-cpu --component acmmp_sdk --prefix "$PWD/sdk/linux-x86_64-cpu"
```

GPU 机器按显卡设置架构。以下命令面向 sm_61。

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-cuda --target acmmp_sdk --parallel 4
cmake --install build-cuda --component acmmp_sdk --prefix "$PWD/sdk/linux-x86_64-cuda-sm61"
```

`acmmp_sdk` 构建目标生成 `<构建目录>/sdk-package`。最后的安装命令将同一份结果安装到指定目录。关闭 `ACMMP_BUILD_TOOLS` 可只安装开发库、公开头文件、配置和文档。

## 外部工程

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_app LANGUAGES CXX)
find_package(ACMMP 3 CONFIG REQUIRED)
add_executable(my_app main.cc)
target_link_libraries(my_app PRIVATE ACMMP::acmmp)
```

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/ACMMP/sdk/linux-x86_64-cpu"
cmake --build build --parallel 4
```

- 入口为 `#include <acmmp/acmmp.h>`。单独引入选帧声明可使用 `#include <acmmp/view_selection.h>`，旧 `selection.h` 仍可用。
- 通过 `PrepareScene` 从带观测轨迹的稀疏模型生成视图列表。已有配对场景可直接传给 `Reconstructor`。
- SDK 3.0 扩展了 `View` 和 `Options`。从 2.x 升级时请使用新头文件重新编译，保留 `Initialize(options)` 即可使用默认性能设置。
- `fusion_mode=1` 采用室内 V5 融合默认值，全部 `Initialize` 重载都支持。三参数重载可用 `AccuracyOptions` 自定义评分。无先验时只跳过先验复核。SDK 3.0 布局与已有重载保留，旧头文件编译出的字段值不会被新头文件追溯改变。详见 `share/acmmp/docs/ACMMP_v5.md`。
- 匹配自动选择适用的 APD 内核和引用缓存。旧版 `PerformanceOptions` 的两个提速字段仅保留布局，设置这些字段不会影响调度。
- 设置 `Options::top_k=0` 使初始化使用所有有效邻图，按需显式指定 K。默认使用原始 F0，`fusion_mode=1` 启用加权融合。旧代码中设置 `Options::fusion_stage` 的语句需要移除。
- 2.1.1 起，`Options::max_image_size` 默认为 0。最终深度图与每张输入图同尺寸，金字塔总计最多 4 层。使用 2.1.1 之前的头文件编译的 C++ 程序需重新编译才能采用该分辨率默认值。
- 选帧工具为 `bin/acmmp_select_views`，通常由 `share/acmmp/tools/convert_colmap.py` 调用。重建工具为 `bin/acmmp_reconstruct`，融合回放工具为 `bin/acmmp_replay_fusion`。旧的 acmmp_select、ACMMP、acmmp_refuse 仍可调用。

完整命令、输入约定及内存示例位于已安装的 `share/acmmp/docs/` 和 `share/acmmp/examples/`。
