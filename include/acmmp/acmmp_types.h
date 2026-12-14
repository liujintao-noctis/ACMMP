#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace acmmp {
enum class Error {
  kOk,
  kInvalidArgument,
  kNotInitialized,
  kBusy,
  kCancelled,
  kIo,
  kResource,
  kCuda,
  kNoDevice,
  kInternal
};
struct Status {
  Error code = Error::kOk;
  std::string message;
  std::string stage;
  int64_t view_id = -1;
  explicit operator bool() const { return code == Error::kOk; }
};

enum class PixelFormat { kGray8, kBgr8, kRgb8 };
// Caller owns the buffer through the end of Reconstruct. Stride is measured in bytes.
struct ImageView {
  const uint8_t* data = nullptr;
  uint32_t width = 0, height = 0, stride = 0;
  PixelFormat format = PixelFormat::kGray8;
};
// Rectified pinhole, row-major. Integer pixel centers. T_cw maps world to camera.
struct Camera {
  uint32_t width = 0, height = 0;
  std::array<double, 9> intrinsic{};
  std::array<double, 16> T_cw{};
  double depth_min = 0, depth_max = 0;
};
struct View {
  uint32_t view_id = 0;
  Camera camera;
  ImageView image;
  std::vector<uint32_t> source_view_ids;
};
struct Scene {
  // Input order determines geometric update order. IDs need not be contiguous.
  std::vector<View> views;
};

struct Options {
  int device_id = 0, cpu_threads = 0, gpu_streams = 0;
  int gpu_memory_budget_mb = 4096, gpu_memory_reserve_mb = 3072;
  int host_memory_budget_mb = 8192;
  std::string profile_path, scratch_directory;
  // Zero preserves each input's resolution. A positive cap never upsamples.
  // Halve the long edge until it fits min_scale_size or there are four levels.
  int max_image_size = 0, min_scale_size = 200;
  int patch_size = 11, radius_increment = 2;
  float sigma_spatial = 5, sigma_color = 3;
  // Zero uses every available source during the per-pixel initialization.
  int top_k = 4, patchmatch_iterations = 2, geometric_iterations = 2;
  bool planar_prior = true;
  // Debug only. Supply a new directory if dumping stages from the SDK.
  std::string diagnostics_directory;
  bool save_intermediate = false, save_triangulation = false;
  uint32_t random_seed = 42;
  int min_consistent_views = 2;
  float max_reprojection_error_px = 2, max_relative_depth_error = .01f;
};

struct ViewStatistics {
  uint32_t view_id = 0;
  int source_count = 0, initial_top_k = 0;
  uint64_t valid_pixels = 0;
  double kernel_ms = 0;
};

struct LevelStatistics {
  int level = 0, width = 0, height = 0, threads = 0, streams = 0;
  uint64_t free_bytes = 0, budget_bytes = 0, workspace_bytes = 0, texture_limit = 0, host_bytes = 0;
  bool spill = false;
  double wall_ms = 0;
};

struct Statistics {
  double total_ms = 0, prepare_ms = 0, pyramid_ms = 0, planar_ms = 0;
  double upload_ms = 0, download_ms = 0, photo_ms = 0, prior_ms = 0, geom_ms = 0, jbu_ms = 0;
  double fusion_ms = 0, output_ms = 0, gpu_wait_ms = 0, cpu_wait_ms = 0;
  uint64_t problems = 0, pixels = 0, valid_pixels = 0, points = 0;
  uint64_t gpu_bytes = 0, texture_uploads = 0, scratch_bytes = 0;
  int threads = 0, streams = 0;
  bool tuned = false;
  std::string hardware;
  std::vector<ViewStatistics> views;
  std::vector<LevelStatistics> levels;
};

struct Point {
  std::array<float, 3> xyz, normal;
  std::array<uint8_t, 3> rgb;
};
struct DepthMap {
  uint32_t view_id = 0;
  Camera camera;
  std::vector<float> depth, normal, cost;
};
struct Result {
  std::vector<DepthMap> maps;
  std::vector<Point> points;
  Statistics statistics;
};
}  // namespace acmmp
