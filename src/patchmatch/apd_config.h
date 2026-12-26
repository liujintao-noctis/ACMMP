#pragma once

#include "io/config_reader.h"
#include "io/scene_io.h"

namespace acmmp::io {
inline void SetPriorProtection(Options& o, bool enabled) {
  // An explicit setting also applies if the CLI changes the YAML tap count later.
  o.ext_protect_converged = o.ext_protect_legacy = enabled;
}

// Keep the reconstruction-only extension separate from the shared replay reader.
inline void LoadPatchMatchConfig(const fs::path& path, Options& o, OutputOptions& output) {
  LoadReconstructionConfig(path, o, output);
  cv::FileStorage file(path.string(), cv::FileStorage::READ);
  if (!file.isOpened()) throw std::runtime_error("cannot open config " + path.string());
  const auto mvs = file["reconstruction"];
  ReadConfigValue(mvs, "apd_taps", o.apd_taps);
  ReadConfigValue(mvs, "apd_trigger_cost", o.apd_trigger_cost);
  ReadConfigValue(mvs, "apd_min_conf", o.apd_min_conf);
  ReadConfigValue(mvs, "external_prior_diffuse", o.external_prior_diffuse);
  if (!mvs["external_prior_protect_converged"].empty()) {
    bool enabled = false;
    ReadConfigValue(mvs, "external_prior_protect_converged", enabled);
    SetPriorProtection(o, enabled);
  }
  const auto fus = file["fusion"];
  ReadConfigValue(fus, "min_view_cos", o.fusion.min_view_cos);
  ReadConfigValue(fus, "max_depth_grad_rel", o.fusion.max_depth_grad_rel);
  ReadConfigValue(fus, "edge_min_consistent_views", o.fusion.edge_min_consistent_views);
  ReadConfigValue(fus, "edge_max_cost", o.fusion.edge_max_cost);
  ReadConfigValue(fus, "high_cost_thresh", o.fusion.high_cost_thresh);
  ReadConfigValue(fus, "high_cost_min_views", o.fusion.high_cost_min_views);
  ReadConfigValue(fus, "max_free_space_violation_ratio", o.fusion.max_free_space_violation_ratio);
  ReadConfigValue(fus, "weak_tex_max_rel_depth_error", o.fusion.weak_tex_max_rel_depth_error);
  ReadConfigValue(fus, "weak_tex_max_normal_angle_deg", o.fusion.weak_tex_max_normal_angle_deg);
  ReadConfigValue(fus, "weak_tex_min_views", o.fusion.weak_tex_min_views);
  ReadConfigValue(fus, "prior_completion", o.fusion.prior_completion);
  ReadConfigValue(fus, "prior_min_conf", o.fusion.prior_min_conf);
  ReadConfigValue(fus, "prior_max_rel_depth_error", o.fusion.prior_max_rel_depth_error);
  ReadConfigValue(fus, "prior_max_normal_angle_deg", o.fusion.prior_max_normal_angle_deg);
  ReadConfigValue(fus, "prior_min_views", o.fusion.prior_min_views);
}
}  // namespace acmmp::io
