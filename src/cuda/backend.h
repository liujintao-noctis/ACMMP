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
inline bool ProtectConverged(const Options& o) {
  return o.ext_protect_converged &&
         (o.ext_protect_legacy || (o.external_prior_apd && o.apd_taps < 25));
}
// The launch planner separately checks shared memory and the per-view
// dispatch excludes Delaunay, missing priors and more than eight sources.
inline bool SupportsCompactUpdate(const Options& o, int major, int minor) {
  if (!o.use_external_prior || !o.external_prior_apd || o.apd_taps != 9 || !ProtectConverged(o))
    return false;
  if (o.spherical_refinement) return false;
  if (!o.center_cross && !o.adaptive_propagation) return true;
  return major == 6 && minor == 1 && o.center_cross && o.adaptive_propagation;
}

#ifdef __CUDACC__
#define ACMMP_MATCH_POLICY __host__ __device__
#else
#define ACMMP_MATCH_POLICY
#endif
ACMMP_MATCH_POLICY constexpr bool PreferExternalSeed(bool weak, bool protect, bool has_cost,
                                                     float previous, float threshold) {
  // A previous geometry score is not a photometric failure. Protected valid
  // planes compete with the prior in refinement, irrespective of that score.
  return weak || (!protect && has_cost && previous > threshold);
}

ACMMP_MATCH_POLICY constexpr bool ImprovesDataCost(float candidate, float incumbent) {
  return candidate < incumbent - (1e-5f + 1e-4f * incumbent);
}

// The original 6x6 samples are odd in both axes. Even-even additions are
// accessible in the SAME checkerboard tile, without loading alternate rows.
constexpr int kCrossTaps = 5;
ACMMP_MATCH_POLICY constexpr int CrossDx(int k) { return k == 1 ? -2 : k == 2 ? 2 : 0; }
ACMMP_MATCH_POLICY constexpr int CrossDy(int k) { return k == 3 ? -2 : k == 4 ? 2 : 0; }

ACMMP_MATCH_POLICY constexpr bool NeedsExtension(int good, int bad) { return good == 0 || bad > 2; }
#undef ACMMP_MATCH_POLICY

struct PackedExternalPrior {
  std::vector<float> planes, meta;
};
// One instance per level. The validated scene index is a dense key for the view ID.
// A miss borrows scratch only until Submit copies it into the slot's pinned staging area.
class LevelPriorCache {
 public:
  static constexpr size_t PackedBytes(size_t pixels) { return 8 * sizeof(float) * pixels; }
  LevelPriorCache(size_t views, size_t max_pixels, size_t total_pixels, size_t available);
  const PackedExternalPrior& Get(size_t index, const PriorView&, const Lens&, const Options&);
  size_t Bytes() const { return bytes_; }

 private:
  std::vector<PackedExternalPrior> entries_;
  PackedExternalPrior scratch_;
  size_t bytes_ = 0, remaining_ = 0;
};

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
  const PriorView* external = nullptr;
  LevelPriorCache* prior_cache = nullptr;
  bool run_delaunay = true;
  bool protect_converged = false, reuse_reference = false;

  bool HasInitialCost(bool use_ext) const { return initial && cost && (prior || use_ext); }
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
struct ApdStatistics {
  uint64_t compact_update_launches = 0;
  uint64_t reference_cache_hits = 0;
};
class Backend {
 public:
  ApdStatistics apd;
  virtual ~Backend() = default;
  virtual void Submit(int slot, Job job) = 0;
  virtual bool Complete(int slot, float* packed, float* cost) = 0;
  virtual void ResetCache() = 0;
};
std::unique_ptr<Backend> CreateBackend(const Options&, Statistics&, int width, int height,
                                       int min_sources, int max_views, const Device&,
                                       const LevelPlan& plan);
}  // namespace acmmp::detail
