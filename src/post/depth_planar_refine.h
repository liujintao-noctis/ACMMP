#pragma once

#include <cstdint>
#include <filesystem>
#include <opencv2/core.hpp>

#include "acmmp/acmmp_types.h"

namespace acmmp::post {
struct DepthRefineOptions {
  int bilateral_iters = 2;
  float sigma_normal = .02f;  // In units of 1 - cos(theta).
  float sigma_cost = .35f;
  float plane_alpha = .55f;
};

struct DepthRefineStats {
  uint64_t views = 0, with_cost = 0, with_edge = 0;
  uint64_t valid = 0, regions = 0, accepted = 0, pulled = 0;
};

// Camera Z and world-frame normals, as stored by ACMMP. Both images are optional, single
// channel uint8, at the map resolution. Nonzero edges and missing depths are immutable.
DepthRefineStats RefineDepth(DepthMap& map, const cv::Mat& edge, const cv::Mat& gray,
                             const DepthRefineOptions& options = {});

// Load the exact pose, depth and world normal arrays of a completed dense run.
std::vector<DepthMap> ReadDenseMaps(const std::filesystem::path& input);

// Write a new replay directory. Scene provides texture and, for older caches without
// views.csv, camera calibration. Priors contains the optional <view_id>_edge.png files.
DepthRefineStats RefineDepthDirectory(const std::filesystem::path& input,
                                      const std::filesystem::path& output,
                                      const std::filesystem::path& scene,
                                      const std::filesystem::path& priors, int threads,
                                      const DepthRefineOptions& options = {});
}  // namespace acmmp::post
