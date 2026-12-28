#pragma once

#include <optional>

#include "acmmp/acmmp_types.h"

namespace acmmp {
// XYZ and T_cw translations use the same units. Image coordinates use integer pixel centers.
struct SparsePoint {
  uint64_t point_id = 0;
  std::array<double, 3> xyz{};
};

struct Observation {
  uint32_t view_id = 0;
  uint64_t point_id = 0;
  double u = 0, v = 0;
};

struct RegisteredView {
  uint32_t view_id = 0;
  Camera camera;  // Leave both depth limits zero to derive them from tracks.
  ImageView image;
  std::optional<int64_t> timestamp_us;
};

struct SparseScene {
  std::vector<RegisteredView> views;
  std::vector<SparsePoint> points;
  std::vector<Observation> observations;
};

enum class SelectionMode { kAll, kFixed, kAuto };
enum class PairScoring { kValidSharedPoints, kCombined };

struct SelectionOptions {
  SelectionMode mode = SelectionMode::kAuto;
  PairScoring scoring_mode = PairScoring::kValidSharedPoints;
  int cpu_threads = 0;
  int max_reference_views = 0;  // Required for kFixed. Zero means no cap for kAuto.
  double target_supported_track_ratio = 0.90;
  int min_valid_points = 80;
  double max_reprojection_error_px = 2.0;
  int grid_cols = 8, grid_rows = 6, min_occupied_cells = 8;
  int min_source_views = 2, max_source_views = 8;
  int min_shared_points = 20, min_shared_cells = 4;
  double min_pair_score = 20;
  double min_triangulation_angle_p75_deg = 1;
  double preferred_angle_min_deg = 5, preferred_angle_max_deg = 18;
  double max_weighted_angle_deg = 45;
  bool use_timestamp = false;
  bool complementary_selection = true;
  double first_support_weight = 1, second_support_weight = 1.5, redundant_support_weight = 0.1;
  double coverage_gain_weight = 0.5;
};

struct ViewDecision {
  uint32_t view_id = 0;
  int valid_points = 0, occupied_cells = 0, eligible_neighbors = 0;
  double sharpness = 0, exposure = 0, quality = 0;
  int component = -1;  // Connected component in the eligible graph, -1 if rejected.
  bool selected = false;
  std::string reason;
};

// Pairs after single-frame filtering, before recursive removal of weakly connected views.
struct PairDecision {
  uint32_t view_id = 0, other_id = 0;
  int shared_points = 0, cells_i = 0, cells_j = 0;
  double p75_deg = 0, median_deg = 0, axis_deg = 0, observed_overlap = 0, pose_overlap = 0;
  double angle_factor = 0, score = 0;
  std::optional<double> dt_s;
  std::string reason;  // Empty for eligible pairs.
};

// Directed edges in selection order. A bridge reconnects components after the local ranking.
struct SourceDecision {
  uint32_t view_id = 0, source_id = 0;
  int round = 0, first = 0, second = 0, redundant = 0;
  double base_score = 0, gain = 0, score = 0;
  bool bridge = false;
};

struct SelectionReport {
  std::vector<ViewDecision> views;
  std::vector<PairDecision> pairs;
  std::vector<SourceDecision> sources;
  int eligible_views = 0, selected_views = 0, components = 0;
  int full_supported_tracks = 0, supported_tracks = 0;
  int retained_tracks = 0;           // Supported in both the selected graph and the full graph.
  double supported_track_ratio = 0;  // retained_tracks / full_supported_tracks
};

// CPU-only. Output preserves original IDs, relative input order and borrowed image lifetimes.
// A supported track appears in a reference and at least two of its selected sources.
Status PrepareScene(const SparseScene& input, const SelectionOptions& options, Scene& output,
                    SelectionReport& report);

// CPU-only geometric selection for rectified, train-only scenes. Does not read pixels.
// A zero budget keeps up to 60 views or selects 56 from a longer sequence.
// Output preserves input IDs, order, camera metadata and borrowed image lifetimes.
Status SelectSeedKeyframes(const SparseScene& input, int budget, Scene& output);
}  // namespace acmmp
