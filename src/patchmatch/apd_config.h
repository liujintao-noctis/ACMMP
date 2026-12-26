#pragma once

#include "io/config_reader.h"
#include "io/scene_io.h"

namespace acmmp::io {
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
}
}  // namespace acmmp::io
