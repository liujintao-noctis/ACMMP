#pragma once

#include "io/config_reader.h"
#include "io/scene_io.h"

namespace acmmp::io {
// One list keeps YAML names, command-line overrides and replay metadata in sync.
template <typename Fusion, typename Visitor>
void FusionFields(Fusion& f, Visitor visit, bool include_v3 = true, bool include_v4 = true) {
#define FIELD(name) visit(#name, f.name)
  FIELD(min_view_cos);
  FIELD(max_depth_grad_rel);
  FIELD(edge_min_consistent_views);
  FIELD(edge_max_cost);
  FIELD(high_cost_thresh);
  FIELD(high_cost_min_views);
  FIELD(max_free_space_violation_ratio);
  FIELD(weak_tex_max_rel_depth_error);
  FIELD(weak_tex_max_normal_angle_deg);
  FIELD(weak_tex_min_views);
  FIELD(prior_completion);
  FIELD(prior_min_conf);
  FIELD(prior_max_rel_depth_error);
  FIELD(prior_max_normal_angle_deg);
  FIELD(prior_min_views);
  if (include_v3) {
    FIELD(subpixel_match);
    FIELD(max_plane_dist_ratio);
    FIELD(max_plane_dist_m);
    FIELD(weak_tex_max_var);
    FIELD(robust_3d_fusion);
    FIELD(decouple_support_dedup);
    FIELD(dedup_cell_scale);
    FIELD(dedup_normal_deg);
  }
  if (include_v4) {
    FIELD(joint_consistency);
    FIELD(joint_normal_deg);
    FIELD(joint_min_score);
    FIELD(joint_weak_min_score);
    FIELD(reliability_max_var);
    FIELD(visibility_conflicts);
    FIELD(visibility_all_views);
    FIELD(conflict_depth_ratio);
    FIELD(strong_conflict_views);
    FIELD(weak_conflict_views);
  }
#undef FIELD
}

template <typename Accuracy, typename Visitor>
void FusionAccuracyFields(Accuracy& a, Visitor visit) {
  visit("joint_prior_penalty", a.joint_prior_penalty);
  visit("adaptive_joint_score", a.adaptive_joint_score);
  visit("high_coverage_conflict_depth_ratio", a.high_coverage_conflict_depth_ratio);
}

inline void ReadFusionConfig(cv::FileNode node, Options::FusionOptions& f,
                             AccuracyOptions* accuracy = nullptr) {
  FusionFields(f, [&](const char* key, auto& field) { ReadConfigValue(node, key, field); });
  if (accuracy)
    FusionAccuracyFields(*accuracy,
                         [&](const char* key, auto& field) { ReadConfigValue(node, key, field); });
}

inline void SetPriorProtection(Options& o, bool enabled) {
  // An explicit setting also applies if the CLI changes the YAML tap count later.
  o.ext_protect_converged = o.ext_protect_legacy = enabled;
}

// Keep the reconstruction-only extension separate from the shared replay reader.
inline void LoadPatchMatchConfig(const fs::path& path, Options& o, OutputOptions& output,
                                 PerformanceOptions* performance = nullptr,
                                 AccuracyOptions* accuracy = nullptr) {
  LoadReconstructionConfig(path, o, output);
  cv::FileStorage file(path.string(), cv::FileStorage::READ);
  if (!file.isOpened()) throw std::runtime_error("cannot open config " + path.string());
  const auto mvs = file["reconstruction"];
  if (performance) {
    ReadConfigValue(mvs, "final_patchmatch_iterations", performance->final_patchmatch_iterations);
    ReadConfigValue(mvs, "final_geometric_iterations", performance->final_geometric_iterations);
    ReadConfigValue(mvs, "compact_protected_apd_update", performance->compact_protected_apd_update);
    ReadConfigValue(mvs, "cache_apd_references", performance->cache_apd_references);
  }
  ReadConfigValue(mvs, "apd_taps", o.apd_taps);
  ReadConfigValue(mvs, "apd_trigger_cost", o.apd_trigger_cost);
  ReadConfigValue(mvs, "apd_min_conf", o.apd_min_conf);
  ReadConfigValue(mvs, "external_prior_diffuse", o.external_prior_diffuse);
  if (!mvs["external_prior_protect_converged"].empty()) {
    bool enabled = false;
    ReadConfigValue(mvs, "external_prior_protect_converged", enabled);
    SetPriorProtection(o, enabled);
  }
  ReadFusionConfig(file["fusion"], o.fusion, accuracy);
}
}  // namespace acmmp::io
