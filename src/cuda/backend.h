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
};
struct Device {
  std::string name;
  size_t free_bytes, bytes_per_pixel;
};
Device Probe(int device);
class Backend {
 public:
  virtual ~Backend() = default;
  virtual void Submit(int slot, const Job& job) = 0;
  virtual bool Complete(int slot, float* packed, float* cost) = 0;
  virtual void ResetCache() = 0;
};
std::unique_ptr<Backend> CreateBackend(const Options&, Statistics&, int width, int height,
                                       int max_views, const LevelPlan& plan);
}  // namespace acmmp::detail
