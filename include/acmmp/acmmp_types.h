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
// Optional per-view aligned geometric prior (camera Z depth > 0, camera-frame unit normal xyz,
// confidence in [0, 1], optional edge mask > 0 on depth discontinuities).
// Caller owns buffers through the end of Reconstruct. Dimensions must match View::image.
struct PriorView {
  const float* depth = nullptr;
  const float* normal = nullptr;
  const float* confidence = nullptr;
  const uint8_t* edge = nullptr;
  uint32_t width = 0, height = 0;
};
struct View {
  uint32_t view_id = 0;
  Camera camera;
  ImageView image;
  std::vector<uint32_t> source_view_ids;
  PriorView prior{};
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
  // P0 optional upgrades (defaults preserve master 2.1.1 / F0 behavior).
  bool edge_aware_planar_prior = false;
  float planar_max_normal_angle_deg = 45.f;
  float planar_max_plane_residual_rel = 0.08f;
  float planar_max_edge_grad = 40.f;
  bool low_light_clahe = false;
  float low_light_clahe_clip = 2.0f;
  int fusion_mode = 0;  // 0 = reference rays (e.g. anchors), 1 = weighted indoor fusion.
  float max_normal_angle_deg = 25.f;
  int min_free_space_violations = 2;
  float free_space_ratio = 0.05f;
  // P1 optional external prior options (no-op unless View::prior is provided).
  bool use_external_prior = false;
  bool external_prior_edge_mask = true;
  bool external_prior_completion = false;
  bool external_prior_skip_delaunay = true;
  float external_prior_weight = 0.65f;
  float external_prior_low_tex_var = 16.f;
  float external_prior_cost_thresh = 0.35f;
  float external_prior_depth_sigma_rel = 0.06f;
  float external_prior_angle_sigma_deg = 12.f;
  float external_prior_depth_edge_rel = 0.08f;
  float external_prior_completion_conf = 0.70f;
  // Weak-texture-gated Adaptive Patch Deformation (APD-MVS, MIT-licensed idea) with prior guidance.
  bool external_prior_apd = false;
  int apd_max_radius = 48;
  int apd_num_anchors = 4;
  float apd_strong_var = 45.f;
  float apd_center_weight = 0.25f;
  float apd_plane_rel = 0.04f;
  // 25 preserves the original APD path. 9 and 13 enable verified, soft-gated anchors.
  int apd_taps = 25;
  float apd_trigger_cost = 0.18f;       // Minimum center NCC cost for compact APD.
  float apd_min_conf = 0.35f;           // Minimum prior confidence of a donor.
  bool external_prior_diffuse = false;  // Edge-locked plane proposals after the photo pass.

  // Optional weighted fusion (mode 1) refinements. View counts exclude the reference.
  struct FusionOptions {
    float min_view_cos = 0.f;        // Zero disables incidence filtering.
    float max_depth_grad_rel = 0.f;  // Zero disables the strict-pass edge guard.
    int edge_min_consistent_views = 3;
    float edge_max_cost = 0.25f;
    float high_cost_thresh = 0.f;  // Zero disables cost-adaptive support.
    int high_cost_min_views = 3;
    // Zero preserves the original absolute + support-count free-space rule.
    float max_free_space_violation_ratio = 0.f;
    float weak_tex_max_rel_depth_error = 0.f;  // Zero disables relaxed fusion.
    float weak_tex_max_normal_angle_deg = 15.f;
    int weak_tex_min_views = 3;
    bool prior_completion = false;
    float prior_min_conf = 0.40f;
    float prior_max_rel_depth_error = 0.015f;
    float prior_max_normal_angle_deg = 12.f;
    int prior_min_views = 2;
    // Optional borrowed priors in frame order, aligned to the final depth maps.
    // If empty, joint scoring can use Scene views when every view provides
    // depth and confidence at the final resolution.
    // Camera-space normals, confidence and edges are required for completion.
    std::vector<PriorView> priors;

    // Optional refinements for fusion_mode == 1. Distances use the input scale.
    bool subpixel_match = true;
    float max_plane_dist_ratio = 0.f;  // Fraction of predicted source Z. Zero disables this cap.
    float max_plane_dist_m = 0.f;      // Only set for metric scenes. Both caps apply if enabled.
    float weak_tex_max_var = 0.f;      // 3x3 grayscale variance, [0,255] intensity units squared.
    bool robust_3d_fusion = false;
    bool decouple_support_dedup = false;
    float dedup_cell_scale = 0.f;   // Radius in pixel footprints. Zero selects one footprint.
    float dedup_normal_deg = 35.f;  // Only merge surfaces with more closely aligned normals.

    // Average the surviving source scores without counting the reference.
    bool joint_consistency = true;
    float joint_normal_deg = 15.f;
    float joint_min_score = 0.17f;
    float joint_weak_min_score = 0.23f;
    float reliability_max_var = 16.f;  // 3x3 gray variance for score and visibility checks.
    bool visibility_conflicts = true;
    bool visibility_all_views = true;  // Unpaired cameras can veto but never vote.
    float conflict_depth_ratio = 0.01f;
    int strong_conflict_views = 2;
    int weak_conflict_views = 4;
  } fusion{};

  // Protect converged planes by default for compact APD. Set the second flag as
  // well to opt into the same policy with legacy 25-tap APD or without APD.
  bool ext_protect_converged = true;
  bool ext_protect_legacy = false;

  // With an 11x11 stride-two stencil add the center and four axial taps.
  bool center_cross = false;
  // Extend unpromising support sectors on the frozen photometric cost map.
  bool adaptive_propagation = false;
  // Tangent-space normal proposals and a source-pixel based depth interval.
  bool spherical_refinement = false;
};

// The one-argument Initialize uses these defaults. View and Options grew
// in SDK 3.0. Rebuild 2.x clients against the matching headers and library.
struct PerformanceOptions {
  // Only the finest pyramid level. Zero inherits patchmatch_iterations.
  // Geometry can be disabled explicitly, so -1 is its inheritance sentinel.
  int final_patchmatch_iterations = 0;
  int final_geometric_iterations = -1;
  // Still deliver camera metadata to OnDepth but omit all three sample arrays.
  bool depth_metadata_only = false;
  // Deprecated SDK 3.0 layout slots. Both optimizations are automatic.
  // These values are ignored, including false from previously built clients.
  bool compact_protected_apd_update = true;
  bool cache_apd_references = true;
};

// Passed separately so applications built against SDK 3.0 keep their original layouts.
struct AccuracyOptions {
  // Raise the measured joint-score threshold for one or two sources when their
  // depths disagree with confident, aligned priors. No prior means no penalty.
  float joint_prior_penalty = 0.8f;
  // Estimate joint-score rejection on well-supported measurements. Allow a
  // bounded multi-view bonus only if the joint test rejects over two thirds.
  bool adaptive_joint_score = true;
  // A high-coverage camera may veto weak texture for a depth gap above
  // this fraction of measured Z, up to free_space_ratio. Zero disables.
  float high_coverage_conflict_depth_ratio = 0.005f;

  bool NeedsJointSample() const {
    return adaptive_joint_score || high_coverage_conflict_depth_ratio > 0.f;
  }
  bool Enabled() const { return joint_prior_penalty > 0.f || NeedsJointSample(); }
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
// Seed export is opt-in. Keep the SDK Point and Options layouts intact.
enum class ReconstructionProfile { kDense, kGsSeed };
struct SeedPoint {
  Point point;
  float scale_t = 0;
  uint8_t flat_flag = 0;
  uint16_t support_views = 0;
  float confidence = 0;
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
