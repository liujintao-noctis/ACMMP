#include "acmmp/view_selection.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>

namespace acmmp {
namespace {

class ViewSelection : public testing::Test {
 protected:
  static constexpr int width = 160, height = 120;
  std::array<uint8_t, width * height> pixels{};
  SparseScene input;
  SelectionOptions options;
  SelectionReport report;
  Scene output;

  void Cameras(int count) {
    options.mode = SelectionMode::kAll;
    for (int i = 0; i < count; ++i) {
      RegisteredView v;
      v.view_id = 100 + 7 * i;
      v.timestamp_us = 1000000LL * i;
      v.image = {pixels.data(), width, height, width, PixelFormat::kGray8};
      auto& c = v.camera;
      c.width = width;
      c.height = height;
      c.intrinsic = {80, 0, 80, 0, 80, 60, 0, 0, 1};
      c.T_cw = {1, 0, 0, (count * .5 - i) * .16, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
      input.views.push_back(v);
    }
  }

  void Block(int count, const std::vector<int>& views) {
    for (int k = 0; k < count; ++k) {
      auto id = (1ULL << 40) + input.points.size();
      double x = ((k * 7) % 12 - 5.5) * .30;
      double y = ((k / 12) % 10 - 4.5) * .30;
      double z = 3. + .002 * (id % 80);
      input.points.push_back({id, {x, y, z}});
      for (int j : views) {
        auto& v = input.views[j];
        input.observations.push_back(
            {v.view_id, id, 80 + 80 * (x + v.camera.T_cw[3]) / z, 60 + 80 * y / z});
      }
    }
  }

  void Shared(int count) {
    Cameras(count);
    std::vector<int> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    Block(120, ids);
  }

  Status Prepare() { return PrepareScene(input, options, output, report); }
};

TEST_F(ViewSelection, SeedSelectionKeepsSmallTrainSetAndSparseIds) {
  Shared(22);
  for (auto& v : input.views) v.image = {};
  ASSERT_TRUE(SelectSeedKeyframes(input, 0, output));
  ASSERT_EQ(output.views.size(), 22u);
  for (size_t i = 0; i < output.views.size(); ++i) {
    EXPECT_EQ(output.views[i].view_id, input.views[i].view_id);
    EXPECT_EQ(output.views[i].source_view_ids.size(), 8u);
  }
}

TEST_F(ViewSelection, SeedBudgetIsDeterministicAndSpansTrajectory) {
  Shared(80);
  for (auto& v : input.views) v.camera.T_cw[3] *= .15;
  ASSERT_TRUE(SelectSeedKeyframes(input, 0, output));
  EXPECT_EQ(output.views.size(), 56u);
  ASSERT_TRUE(SelectSeedKeyframes(input, 10, output));
  ASSERT_EQ(output.views.size(), 10u);
  EXPECT_EQ(output.views.front().view_id, input.views.front().view_id);
  EXPECT_EQ(output.views.back().view_id, input.views.back().view_id);
  std::set<uint32_t> selected;
  for (const auto& v : output.views) EXPECT_TRUE(selected.insert(v.view_id).second);
  Scene again;
  input.observations.push_back(input.observations.front());
  ASSERT_TRUE(SelectSeedKeyframes(input, 10, again));
  ASSERT_EQ(output.views.size(), again.views.size());
  for (size_t i = 0; i < output.views.size(); ++i) {
    const auto& v = output.views[i];
    EXPECT_EQ(v.view_id, again.views[i].view_id);
    EXPECT_EQ(v.source_view_ids, again.views[i].source_view_ids);
    for (auto id : v.source_view_ids) {
      EXPECT_NE(id, v.view_id);
      EXPECT_TRUE(selected.count(id));
    }
  }
}

TEST_F(ViewSelection, SeedRejectsBadBudgetsAndUnregisteredTracks) {
  Shared(5);
  for (int n : {-1, 1, 2, 6})
    EXPECT_EQ(SelectSeedKeyframes(input, n, output).code, Error::kInvalidArgument);
  ASSERT_TRUE(SelectSeedKeyframes(input, 3, output));
  input.observations.back().view_id = 99;
  EXPECT_EQ(SelectSeedKeyframes(input, 3, output).code, Error::kInvalidArgument);
  EXPECT_TRUE(output.views.empty());
}

TEST_F(ViewSelection, SeedRequiresPositiveDepthAndParallax) {
  Shared(4);
  input.points.front().xyz[2] = -1;
  EXPECT_EQ(SelectSeedKeyframes(input, 0, output).code, Error::kInvalidArgument);
  input.points.front().xyz[2] = 3;
  for (auto& v : input.views) v.camera.T_cw[3] = 0;
  EXPECT_EQ(SelectSeedKeyframes(input, 0, output).code, Error::kInvalidArgument);
}

TEST_F(ViewSelection, UniqueFiniteObservationsAndStableIds) {
  Shared(11);
  input.observations.push_back(input.observations.front());
  auto bad = input.observations.front();
  bad.point_id = 99;
  input.points.push_back({99, {0., 0., -1.}});
  input.observations.push_back(bad);
  input.points.push_back({101, {0., 0., 3.}});
  input.observations.push_back({100, 101, 10., 10.});
  input.views[0].camera.depth_min = .25;
  input.views[0].camera.depth_max = 7.;
  std::swap(input.views.front(), input.views.back());
  ASSERT_TRUE(Prepare());
  ASSERT_EQ(output.views.size(), 11u);
  EXPECT_EQ(report.pairs.size(), 55u);
  EXPECT_EQ(report.sources.size(), 88u);
  EXPECT_EQ(report.full_supported_tracks, 120);
  EXPECT_EQ(output.views.back().view_id, 100u);
  EXPECT_DOUBLE_EQ(output.views.back().camera.depth_min, .25);
  EXPECT_DOUBLE_EQ(output.views.back().camera.depth_max, 7.);
  EXPECT_LT(output.views.front().camera.depth_min, 3.);
  EXPECT_GT(output.views.front().camera.depth_max, 3.2);
  for (size_t i = 0; i < output.views.size(); ++i) {
    auto& v = output.views[i];
    EXPECT_EQ(v.image.data, pixels.data());
    EXPECT_EQ(report.views[i].valid_points, 120);
    const std::set<uint32_t> unique(v.source_view_ids.begin(), v.source_view_ids.end());
    EXPECT_EQ(unique.size(), 8u);
    EXPECT_FALSE(unique.count(v.view_id));
    EXPECT_TRUE(std::is_sorted(v.source_view_ids.begin(), v.source_view_ids.end()));
  }
}

TEST_F(ViewSelection, CascadingInsufficientNeighbors) {
  Cameras(6);
  Block(100, {0, 1, 2});
  Block(40, {2, 3});
  Block(40, {3, 4});
  Block(5, {5});
  options.min_valid_points = 20;
  options.min_occupied_cells = 4;
  ASSERT_TRUE(Prepare());
  ASSERT_EQ(output.views.size(), 3u);
  EXPECT_EQ(report.views[3].reason, "insufficient_neighbors");
  EXPECT_EQ(report.views[4].reason, "insufficient_neighbors");
  EXPECT_EQ(report.views[5].reason, "insufficient_points");
  EXPECT_EQ(report.views[2].eligible_neighbors, 2);
  for (auto& v : output.views) EXPECT_EQ(v.source_view_ids.size(), 2u);
}

TEST_F(ViewSelection, RestoresBridgeOnlyOverEligibleEdge) {
  Cameras(6);
  Block(100, {0, 1, 2});
  Block(100, {3, 4, 5});
  options.max_source_views = 2;
  auto status = Prepare();
  EXPECT_FALSE(status);
  EXPECT_EQ(report.components, 2);
  EXPECT_NE(report.views[0].component, report.views[3].component);
  EXPECT_TRUE(output.views.empty());
  Block(40, {0, 3});
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(report.components, 1);
  EXPECT_EQ(report.sources.size(), 12u);
  EXPECT_EQ(std::count_if(report.sources.begin(), report.sources.end(),
                          [](const auto& s) { return s.bridge && s.base_score == 40; }),
            1);
  options.min_pair_score = 41;
  EXPECT_FALSE(Prepare());
  EXPECT_TRUE(output.views.empty());
  EXPECT_TRUE(report.sources.empty());
  EXPECT_EQ(report.components, 2);
}

TEST_F(ViewSelection, ComplementaryCoverageReranksSources) {
  Cameras(5);
  Block(25, {0, 1, 2, 3, 4});
  Block(70, {0, 1, 2, 3});
  Block(5, {0, 1, 2});
  Block(65, {0, 4});
  options.max_source_views = 3;
  options.complementary_selection = false;
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(output.views[0].source_view_ids, (std::vector<uint32_t>{107, 114, 121}));
  options.complementary_selection = true;
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(output.views[0].source_view_ids, (std::vector<uint32_t>{107, 114, 128}));
  EXPECT_EQ(report.sources[2].first, 65);
  EXPECT_EQ(report.sources[2].redundant, 25);
  EXPECT_EQ(report.sources[1].second, 100);
  EXPECT_DOUBLE_EQ(report.sources[1].gain, 150.);
}

TEST_F(ViewSelection, CombinedScoreUsesOptionalTimeWithoutWindow) {
  Shared(5);
  options.scoring_mode = PairScoring::kCombined;
  input.views.back().timestamp_us = 45000000;
  options.use_timestamp = true;
  ASSERT_TRUE(Prepare());
  const auto pair = report.pairs[3];
  EXPECT_TRUE(pair.reason.empty());
  ASSERT_TRUE(pair.dt_s.has_value());
  EXPECT_DOUBLE_EQ(*pair.dt_s, 45.);
  EXPECT_NEAR(
      pair.score,
      120 * (.80 + .05 * (1. + pair.pose_overlap + pair.angle_factor) + .03 + .02 * std::exp(-15.)),
      1e-10);
  input.views.back().timestamp_us.reset();
  ASSERT_TRUE(Prepare());
  EXPECT_FALSE(report.pairs[3].dt_s.has_value());
  EXPECT_NEAR(report.pairs[3].score,
              120 * (.80 + .05 * (1. + pair.pose_overlap + pair.angle_factor) + .03) / .98, 1e-10);
}

TEST_F(ViewSelection, FixedAndAutomaticBudgetsKeepNecessarySupport) {
  Shared(10);
  options.mode = SelectionMode::kFixed;
  options.max_reference_views = 5;
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(output.views.size(), 5u);
  options.mode = SelectionMode::kAuto;
  options.cpu_threads = 1;
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(output.views.size(), 3u);
  EXPECT_DOUBLE_EQ(report.supported_track_ratio, 1.);
  auto first = output;
  options.cpu_threads = 4;
  ASSERT_TRUE(Prepare());
  ASSERT_EQ(output.views.size(), first.views.size());
  for (size_t i = 0; i < output.views.size(); i++) {
    EXPECT_EQ(output.views[i].view_id, first.views[i].view_id);
    EXPECT_EQ(output.views[i].source_view_ids, first.views[i].source_view_ids);
  }
  options.max_reference_views = 2;
  EXPECT_FALSE(Prepare());
  EXPECT_TRUE(output.views.empty());
}

TEST_F(ViewSelection, AutoRejectsUnsupportedTargetWithCap) {
  Cameras(5);
  Block(100, {0, 1, 2});
  Block(100, {2, 3, 4});
  Block(30, {0, 1, 2, 3, 4});
  options.mode = SelectionMode::kAuto;
  options.max_reference_views = 4;
  EXPECT_FALSE(Prepare());
  EXPECT_TRUE(output.views.empty());
  EXPECT_EQ(report.retained_tracks, 130);
  EXPECT_EQ(report.full_supported_tracks, 230);
  options.max_reference_views = 0;
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(output.views.size(), 5u);
}

TEST_F(ViewSelection, TimestampDeltasPreserveSingleMicroseconds) {
  Shared(3);
  options.scoring_mode = PairScoring::kCombined;
  options.use_timestamp = true;
  input.views[0].timestamp_us = INT64_MAX - 2;
  input.views[1].timestamp_us = INT64_MAX - 1;
  input.views[2].timestamp_us = INT64_MAX;
  ASSERT_TRUE(Prepare());
  ASSERT_EQ(report.pairs.size(), 3u);
  const auto& pair = report.pairs[1];
  ASSERT_TRUE(pair.dt_s.has_value());
  EXPECT_DOUBLE_EQ(*pair.dt_s, 2.e-6);
  EXPECT_NEAR(pair.score,
              120 * (.80 + .05 * (1. + pair.pose_overlap + pair.angle_factor) + .03 +
                     .02 * std::exp(-2. / 3.)),
              1e-10);
  input.views[0].timestamp_us = INT64_MIN;
  ASSERT_TRUE(Prepare());
  ASSERT_TRUE(report.pairs[1].dt_s.has_value());
  EXPECT_DOUBLE_EQ(*report.pairs[1].dt_s, double(UINT64_MAX) * 1.e-6);
}

TEST_F(ViewSelection, CanDropAGroupWithNoSingleRemovableView) {
  // Two triangles share view 2. Dropping 3 without 4 would leave 4 with just one neighbor.
  Cameras(5);
  Block(180, {0, 1, 2});
  Block(20, {2, 3, 4});
  options.min_valid_points = 20;
  options.min_occupied_cells = 4;
  options.mode = SelectionMode::kAuto;
  ASSERT_TRUE(Prepare());
  ASSERT_EQ(output.views.size(), 3u);
  EXPECT_DOUBLE_EQ(report.supported_track_ratio, .9);
  EXPECT_EQ(output.views[0].source_view_ids, (std::vector<uint32_t>{107, 114}));
  options.target_supported_track_ratio = .95;
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(output.views.size(), 5u);
  options.max_reference_views = 4;
  EXPECT_FALSE(Prepare());
  EXPECT_TRUE(output.views.empty());
  EXPECT_EQ(report.retained_tracks, 180);
  options.mode = SelectionMode::kFixed;
  EXPECT_FALSE(Prepare());
  EXPECT_TRUE(output.views.empty());
  options.max_reference_views = 3;
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(output.views.size(), 3u);
  EXPECT_DOUBLE_EQ(report.supported_track_ratio, .9);
}

TEST_F(ViewSelection, AutoAcceptsExactCoverageRatio) {
  Cameras(4);
  Block(10, {0, 1, 2, 3});
  Block(45, {0, 1, 2});
  Block(45, {0, 1, 3});
  options.min_valid_points = 40;
  options.mode = SelectionMode::kAuto;
  // 0.55 * 100 rounds above 55 even though 55 / 100 meets the requested ratio.
  options.target_supported_track_ratio = .55;
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(report.full_supported_tracks, 100);
  EXPECT_EQ(output.views.size(), 3u);
  EXPECT_DOUBLE_EQ(report.supported_track_ratio, .55);
  options.target_supported_track_ratio = std::nextafter(.55, 1.);
  ASSERT_TRUE(Prepare());
  EXPECT_EQ(output.views.size(), 4u);
}

TEST_F(ViewSelection, RejectsInvalidInputsAndNoParallax) {
  Shared(3);
  options.max_source_views = 9;
  EXPECT_FALSE(Prepare());
  options.max_source_views = 8;
  input.views[0].image.data = nullptr;
  EXPECT_FALSE(Prepare());
  input.views[0].image.data = pixels.data();
  input.observations.push_back({1099, 0, 0, 0});
  EXPECT_FALSE(Prepare());
  input.observations.pop_back();
  input.points.push_back(input.points.front());
  EXPECT_FALSE(Prepare());
  input.points.pop_back();
  input.views[0].camera.T_cw[3] = input.views[1].camera.T_cw[3];
  options.max_reprojection_error_px = 10;
  EXPECT_FALSE(Prepare());
  ASSERT_FALSE(report.pairs.empty());
  EXPECT_EQ(report.pairs.front().reason, "insufficient_parallax");
}
}  // namespace
}  // namespace acmmp
