#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

#include "acmmp/acmmp_types.h"

namespace acmmp::post {
struct CloudCleanOptions {
  int mls_iters = 1;
  float sor_sigma = 3.f;
  float normal_angle = 35.f;  // Degrees from a coherent neighborhood normal.
  int min_cluster = 150;
  int threads = 6;
};

struct CloudCleanStats {
  size_t input = 0, removed_radius = 0, removed_statistical = 0, removed_normal = 0;
  size_t removed_cluster = 0, moved = 0, output = 0;
  float median_spacing = 0;
};

std::vector<Point> ReadCloud(const std::filesystem::path& path);
void WriteCloud(const std::filesystem::path& path, const std::vector<Point>& points);

// Distances are in scene units. Keeps original order and color of retained samples.
CloudCleanStats CleanCloud(std::vector<Point>& points, const CloudCleanOptions& options = {});
}  // namespace acmmp::post
