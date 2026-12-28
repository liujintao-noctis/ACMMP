#include "io/config_reader.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <opencv2/core.hpp>

#include "patchmatch/apd_config.h"

namespace {
TEST(Config, CommandLineDoesNotSilentlyTruncateValues) {
  EXPECT_EQ(acmmp::io::ParseInteger("7"), 7);
  EXPECT_EQ(acmmp::io::ParseInteger<int64_t>("1341847980822978"), 1341847980822978LL);
  EXPECT_THROW(acmmp::io::ParseInteger("3.9"), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ParseInteger("64px"), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ParseInteger(""), std::invalid_argument);
  EXPECT_FLOAT_EQ(acmmp::io::ParseFloat("1e-2"), .01f);
  for (const char* bad : {"", "1.5deg", "0.2%", "inf", "nan", "1e100"})
    EXPECT_THROW(acmmp::io::ParseFloat(bad), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ParseFlag("2"), std::invalid_argument);
  EXPECT_FALSE(acmmp::io::ParseFlag("0"));
  EXPECT_TRUE(acmmp::io::ParseFlag("1"));
}
TEST(Config, NumericAndBool) {
  cv::FileStorage file(
      "%YAML:1.0\n---\nthreads: 4\ndisabled: false\nauto_k: 0\nfrac: 0.9\nnegative: -2\n",
      cv::FileStorage::READ | cv::FileStorage::MEMORY);
  int threads = 1, k = 6;
  bool enabled = true;
  acmmp::io::ReadConfigValue(file.root(), "threads", threads);
  acmmp::io::ReadConfigValue(file.root(), "disabled", enabled);
  acmmp::io::ReadConfigValue(file.root(), "auto_k", k);
  EXPECT_EQ(threads, 4);
  EXPECT_FALSE(enabled);
  EXPECT_EQ(k, 0);
  unsigned seed = 0;
  EXPECT_THROW(acmmp::io::ReadConfigValue(file.root(), "negative", seed), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ReadConfigValue(file.root(), "frac", k), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ReadConfigValue(file.root(), "threads", enabled), std::invalid_argument);
}

TEST(Config, EmbeddedAndInstalledIndoorPresetSelectTheSameV5Pipeline) {
  namespace fs = std::filesystem;
  const auto dir = fs::path(__FILE__).parent_path().parent_path() / "config";
  for (const auto& path : {fs::path{}, dir / "indoor_p1_apd_v5_accuracy.yaml"}) {
    SCOPED_TRACE(path.string());
    acmmp::Options o;
    acmmp::PerformanceOptions performance;
    acmmp::AccuracyOptions a{0.f, false, 0.f};
    acmmp::io::OutputOptions output;
    o.fusion.joint_consistency = o.fusion.subpixel_match = false;
    o.fusion.joint_weak_min_score = 0.f;
    acmmp::io::LoadPatchMatchConfig(path, o, output, performance, a);
    EXPECT_EQ(o.max_image_size, 1600);
    EXPECT_EQ(o.patchmatch_iterations, 2);
    EXPECT_EQ(o.geometric_iterations, 2);
    EXPECT_EQ(performance.final_patchmatch_iterations, 0);
    EXPECT_EQ(performance.final_geometric_iterations, -1);
    EXPECT_EQ(o.apd_taps, 9);
    EXPECT_EQ(o.apd_num_anchors, 6);
    EXPECT_TRUE(o.external_prior_diffuse && o.external_prior_skip_delaunay);
    EXPECT_TRUE(acmmp::detail::SupportsCompactUpdate(o, 6, 1));
    EXPECT_TRUE(output.save_depth && output.save_normal && output.save_cost &&
                output.save_point_cloud);
    EXPECT_FLOAT_EQ(a.joint_prior_penalty, .8f);
    EXPECT_TRUE(a.adaptive_joint_score);
    EXPECT_FLOAT_EQ(a.high_coverage_conflict_depth_ratio, .005f);
    EXPECT_EQ(o.fusion_mode, 1);
    EXPECT_EQ(o.min_consistent_views, 1);
    EXPECT_FLOAT_EQ(o.free_space_ratio, .04f);
    EXPECT_FLOAT_EQ(o.fusion.joint_weak_min_score, .23f);
    EXPECT_TRUE(o.fusion.joint_consistency && o.fusion.subpixel_match);
    EXPECT_TRUE(o.fusion.visibility_conflicts && o.fusion.visibility_all_views);
    EXPECT_FALSE(o.fusion.decouple_support_dedup || o.fusion.prior_completion ||
                 o.external_prior_completion);
    EXPECT_TRUE(bool(acmmp::Reconstructor().Initialize(o, performance, a)));
  }
}

TEST(Config, ShippedPresetsInitializeWithOneIndoorApdEntry) {
  namespace fs = std::filesystem;
  const auto dir = fs::path(__FILE__).parent_path().parent_path() / "config";
  size_t apd = 0;
  for (const auto& entry : fs::directory_iterator(dir)) {
    const auto& path = entry.path();
    if (path.extension() != ".yaml") continue;
    SCOPED_TRACE(path.string());
    acmmp::Options o;
    acmmp::PerformanceOptions performance;
    acmmp::AccuracyOptions accuracy;
    acmmp::io::OutputOptions output;
    acmmp::io::LoadPatchMatchConfig(path, o, output, performance, accuracy);
    apd += o.external_prior_apd;
    auto status = acmmp::Reconstructor().Initialize(o, performance, accuracy);
    EXPECT_TRUE(bool(status)) << status.message;
  }
  EXPECT_EQ(apd, 1u);
}
}  // namespace
