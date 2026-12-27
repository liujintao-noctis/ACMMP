#pragma once
#include <cstddef>
#include <optional>

#include "acmmp/acmmp_types.h"

namespace acmmp::detail {
inline constexpr int kPriorSupportCell = 5;

struct ImagePyramid {
  static constexpr int kMaxLevels = 4;
  int edge;
  int levels = 1;
  // Smaller images can reach their final resolution before the rest of the scene.
  int EdgeAt(int level) const { return level >= levels - 1 ? edge : edge >> (levels - 1 - level); }
};

ImagePyramid PlanImagePyramid(const Camera& camera, const Options& options);

struct CudaLaunchLimits {
  int threads_per_block, block_width, block_height;
  int grid_width, grid_height;
  size_t shared_bytes_per_block;
};

struct CudaTile {
  int width, height;
  constexpr bool operator==(CudaTile tile) const {
    return width == tile.width && height == tile.height;
  }
  int GridWidth(int pixels) const { return (pixels - 1) / width + 1; }
  int GridHeight(int pixels, int rows_per_thread = 1) const {
    return (pixels - 1) / (height * rows_per_thread) + 1;
  }
  int Threads() const { return width * height; }
};

inline constexpr CudaTile kDefaultUpdateTile{16, 16};
inline constexpr CudaTile kUpdateTiles[] = {kDefaultUpdateTile, {32, 8}, {16, 8}, {32, 4}};

struct CudaUpdateConfig {
  CudaTile tile = kDefaultUpdateTile;
  std::optional<bool> shared_gray;
  bool compact_protected_apd_update = false;
};

bool FitsCudaLaunch(const CudaLaunchLimits&, CudaTile, int width, int height, int rows_per_thread,
                    size_t shared_bytes);

struct LevelPlan {
  int threads = 0, streams = 0;
  size_t available = 0, workspace = 0, texture = 0, texture_limit = 0, host_bytes = 0;
  bool spill = false;
  CudaUpdateConfig update;
  bool cache_apd_references = false;
};

// Keep all planned texture slots and the allocation margin. Only a bounded
// prefix of the immutable references may use the remaining device budget.
size_t ReferenceCacheCount(size_t available, size_t reserved, size_t textures,
                           size_t reference_bytes, size_t views);

LevelPlan PlanLevel(const Options& o, size_t free_bytes, size_t bytes_per_pixel, int width,
                    int height, int sources, int count, size_t total_pixels,
                    size_t max_input_pixels, int hardware_threads,
                    size_t previous_resident_bytes = 0);

// Every APD workspace has one short2 per anchor. Compact patterns also keep
// a count plane, even when only a prefix of views fits the reference cache.
inline int ApdAnchorSlots(const Options& o) {
  return o.use_external_prior && o.external_prior_apd ? o.apd_num_anchors + (o.apd_taps != 25) : 0;
}
}  // namespace acmmp::detail
