#pragma once

#include <map>
#include <string>

#include "io/config_reader.h"
#include "io/seed_bundle.h"

namespace acmmp::seed {
inline Settings TakeSettings(std::map<std::string, std::string>& args) {
  Settings settings;
  auto take = [&](const char* key) {
    auto arg = args.extract(key);
    if (arg.empty() || arg.mapped().empty()) throw std::invalid_argument(key);
    return arg.mapped();
  };
  if (args.count("--gs-seed-keyframes")) {
    settings.keyframes = io::ParseInteger(take("--gs-seed-keyframes"));
    if (settings.keyframes < 3) throw std::invalid_argument("--gs-seed-keyframes must be >= 3");
  }
  if (args.count("--gs-seed-sfm")) settings.sfm = take("--gs-seed-sfm");
  if (args.count("--gs-seed-split")) settings.split = take("--gs-seed-split");
  return settings;
}
}  // namespace acmmp::seed
