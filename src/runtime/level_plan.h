#pragma once
#include <cstddef>

#include "acmmp/acmmp_types.h"

namespace acmmp::detail {
struct LevelPlan {
  int threads = 0, streams = 0;
  size_t available = 0, workspace = 0, texture = 0, texture_limit = 0, host_bytes = 0;
  bool spill = false;
};

LevelPlan PlanLevel(const Options& o, size_t free_bytes, size_t bytes_per_pixel, int width,
                    int height, int sources, int count, size_t total_pixels,
                    size_t max_input_pixels, int hardware_threads,
                    size_t previous_resident_bytes = 0);
}  // namespace acmmp::detail
