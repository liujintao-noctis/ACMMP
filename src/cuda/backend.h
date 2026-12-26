#pragma once
#include <memory>

#include "acmmp/acmmp_types.h"
#include "runtime/level_plan.h"

namespace acmmp::detail {
struct Lens {
  float K[9], R[9], t[3];
  int width, height;
  float depth_min, depth_max;
};
struct TextureInput {
  const float* pixels;
  int w, h;
};
struct Prior {
  std::vector<float> planes;
  std::vector<unsigned> mask;
};
enum class Pass { Photo, Prior, Geometry };
inline int InitialTopK(int configured, int sources) {
  return configured == 0 || configured > sources ? sources : configured;
}
inline int ApdAnchorLimit(const Options& o, bool final_level) {
  if (!final_level && o.apd_taps != 25 && o.apd_num_anchors > 4) return 4;
  return o.apd_num_anchors;
}
struct Job {
  size_t view_index = 0;
  int level, round;
  bool final_level;
  uint32_t id;
  Pass pass;
  std::vector<Lens> lenses;
  std::vector<TextureInput> images, depths;
  const float* initial = nullptr;  // normal.xyz and depth packed
  const float* cost = nullptr;
  int prev_w = 0, prev_h = 0;
  const Prior* prior = nullptr;
  const float* ext_prior = nullptr;  // camera-frame plane (nx, ny, nz, d)
  const float* ext_meta = nullptr;   // (conf, edge, depth_z, 0)
  bool run_delaunay = true;
};
struct Device {
  std::string name, uuid;
  int major, minor, multiprocessors, warp_size, driver_version, runtime_version;
  int threads_per_sm, registers_per_block, registers_per_sm;
  int max_texture_width, max_texture_height, async_engines;
  bool concurrent_kernels;
  size_t total_bytes, bytes_per_pixel, shared_bytes_per_sm;
  CudaLaunchLimits launch;
};
Device Probe(int device);
size_t FreeDeviceMemory();
class Backend {
 public:
  virtual ~Backend() = default;
  virtual void Submit(int slot, const Job& job) = 0;
  virtual bool Complete(int slot, float* packed, float* cost) = 0;
  virtual void ResetCache() = 0;
};
std::unique_ptr<Backend> CreateBackend(const Options&, Statistics&, int width, int height,
                                       int min_sources, int max_views, const Device&,
                                       const LevelPlan& plan);
}  // namespace acmmp::detail
