#include "runtime/level_plan.h"

#include <algorithm>

namespace acmmp::detail {
size_t ReferenceCacheCount(size_t available, size_t reserved, size_t textures,
                           size_t reference_bytes, size_t views) {
  if (!reference_bytes || reserved >= available || textures >= available - reserved) return 0;
  return std::min(views, (available - reserved - textures) / reference_bytes);
}

ImagePyramid PlanImagePyramid(const Camera& camera, const Options& options) {
  const int native = int(std::max(camera.width, camera.height));
  ImagePyramid p{options.max_image_size ? std::min(native, options.max_image_size) : native};
  while (p.levels < ImagePyramid::kMaxLevels && p.EdgeAt(0) > options.min_scale_size) ++p.levels;
  return p;
}

bool FitsCudaLaunch(const CudaLaunchLimits& limits, CudaTile tile, int width, int height,
                    int rows_per_thread, size_t shared_bytes) {
  return tile.width > 0 && tile.height > 0 && width > 0 && height > 0 && rows_per_thread > 0 &&
         tile.width <= limits.block_width && tile.height <= limits.block_height &&
         tile.Threads() <= limits.threads_per_block &&
         shared_bytes <= limits.shared_bytes_per_block &&
         tile.GridWidth(width) <= limits.grid_width &&
         tile.GridHeight(height, rows_per_thread) <= limits.grid_height;
}

LevelPlan PlanLevel(const Options& o, size_t free_bytes, size_t bytes_per_pixel, int width,
                    int height, int sources, int count, size_t total_pixels,
                    size_t max_input_pixels, int hardware_threads, size_t previous_resident_bytes) {
  constexpr size_t MiB = 1024 * 1024;
  constexpr size_t margin = 32 * MiB;
  LevelPlan p;
  const size_t pixels = size_t(width) * height;
  const size_t reserve = size_t(o.gpu_memory_reserve_mb) * MiB;
  p.available = free_bytes > reserve ? free_bytes - reserve : 0;
  if (o.gpu_memory_budget_mb)
    p.available = std::min(p.available, size_t(o.gpu_memory_budget_mb) * MiB);
  const size_t anchor_bytes = ApdAnchorSlots(o) * 2 * sizeof(int16_t);
  p.workspace = pixels * (bytes_per_pixel + anchor_bytes) + 2 * MiB;
  p.texture = size_t((width + 127) / 128) * 512 * ((height + 31) / 32) * 32 + 65536;
  // Budget disjoint reference/source textures and both depth generations conservatively.
  const size_t streams_bytes = p.workspace + 2 * (sources + 1) * p.texture;
  if (p.available < margin + streams_bytes)
    throw Status{Error::kResource,
                 "one GPU workspace requires " + std::to_string(margin + streams_bytes) +
                     " bytes, available budget " + std::to_string(p.available) + " bytes",
                 "allocate"};
  const int cpu_limit = std::min(count, std::max(1, hardware_threads));
  const int workers = o.cpu_threads ? std::min(o.cpu_threads, cpu_limit) : cpu_limit;
  const int request = o.gpu_streams ? o.gpu_streams : std::max(1, workers / 2);
  const int max_streams =
      int(std::min<size_t>(std::min(count, request), (p.available - margin) / streams_bytes));
  const size_t host_budget = size_t(o.host_memory_budget_mb) * MiB;
  const size_t support_cells =
      size_t((width - 1) / kPriorSupportCell + 1) * ((height - 1) / kPriorSupportCell + 1);
  // A planar worker holds one owner ID per pixel, two ray tables, and at
  // most two four-float planes per support point.
  const size_t prior_scratch =
      o.planar_prior ? pixels * sizeof(int) + (width + height + 8 * support_cells) * sizeof(float)
                     : 0;
  // Try every feasible in-memory plan before considering disk-backed depth.
  for (bool spill : {false, true}) {
    if (spill && o.scratch_directory.empty()) break;
    for (int streams = max_streams; streams >= 1; --streams) {
      int max_threads = o.cpu_threads ? workers : std::min(workers, 2 * streams);
      for (int threads = max_threads; threads > 0; --threads) {
        const size_t prepare = size_t(threads) * max_input_pixels * 8;
        const size_t working =
            pixels * (size_t(20) * (threads + streams) +
                      streams * ((o.use_external_prior ? 18 : 10) + 2 * (sources + 1)) * 4 + 24) +
            threads * prior_scratch;
        const size_t buffers = total_pixels * 8 + std::max(prepare, working);
        // The first fine pass still reads the preceding level. Mapping only the
        // new generation cannot free a coarse store already resident in RAM.
        const size_t memory = buffers + (spill ? previous_resident_bytes : total_pixels * 48);
        if (memory > host_budget) continue;
        p.threads = threads;
        p.streams = streams;
        p.spill = spill;
        p.host_bytes = memory;
        p.texture_limit =
            std::min(size_t(count) * 3, (p.available - margin - streams * p.workspace) / p.texture);
        return p;
      }
    }
  }
  throw Status{Error::kResource, "host budget insufficient for level; check scratch_directory",
               "prepare"};
}
}  // namespace acmmp::detail
