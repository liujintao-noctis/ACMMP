#pragma once
#include <cstdint>
#include <filesystem>
#include <opencv2/core.hpp>

#include "acmmp/acmmp_types.h"

namespace acmmp::detail {
void WriteMap(const std::filesystem::path&, const Camera&, int channels, const float*);
void DumpStage(const std::filesystem::path&, int level, int round, uint32_t id, const Camera&,
               const cv::Mat& packed, const cv::Mat& cost);
void DumpMesh(const std::filesystem::path&, int level, uint32_t id, const cv::Mat&);
}  // namespace acmmp::detail
