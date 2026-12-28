// Standalone CPU tests. Link with acmmp, opencv_core, gtest_main, gtest and pthread.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/reconstruction_internal.h"
#include "patchmatch/apd_config.h"

namespace acmmp::detail {
namespace {
// A single reference and source-only views isolate the decision at the first pixel.
struct Rig : ResultSink {
  struct PriorPixel {
    float depth = 2.f;
    float normal[3] = {0, 0, -1};
    float confidence = 0.4f;
    uint8_t edge = 0;
  };
  Options o;
  AccuracyOptions accuracy{0.f, false, 0.f};
  JointScoreSample sample;
  std::vector<Frame> frames;
  std::vector<Maps> maps;
  std::vector<PriorPixel> priors;
  Neighbors refs;
  std::vector<Point> points;
  uint64_t scratch_bytes = 0;
  ThreadPool pool{2};
  std::atomic<bool> cancel{false};

  explicit Rig(int sources, int width = 1, int height = 1)
      : frames(sources + 1), maps(sources + 1), priors(sources + 1), refs(sources + 1) {
    o.fusion_mode = 1;
    // Isolate each predicate below. Tests for the complete indoor defaults
    // explicitly use a fresh FusionOptions and AccuracyOptions.
    auto& fusion = o.fusion;
    fusion.subpixel_match = fusion.joint_consistency = false;
    fusion.visibility_conflicts = fusion.visibility_all_views = false;
    fusion.joint_min_score = .30f;
    fusion.joint_weak_min_score = .45f;
    fusion.joint_normal_deg = 10.f;
    for (int i = 0; i <= sources; ++i) {
      auto& f = frames[i];
      f.lens = {{100, 0, 0, 0, 100, 0, 0, 0, 1},
                {1, 0, 0, 0, 1, 0, 0, 0, 1},
                {0, 0, 0},
                width,
                height,
                0.2f,
                10.f};
      f.color = cv::Mat(height, width, CV_8UC3, cv::Scalar(10, 20, 30));
      auto& m = maps[i];
      m.depth = cv::Mat::zeros(height, width, CV_32F);
      m.cost = cv::Mat::zeros(height, width, CV_32F);
      m.packed = cv::Mat::zeros(height, width, CV_32FC4);
      Set(i, 2.f);
      if (i) {
        refs[0].push_back(i);
        refs[i].push_back(0);  // Too few sources for reverse fusion.
      }
    }
  }
  void Set(int i, float depth, cv::Vec3f n = {0, 0, -1}, int x = 0, int y = 0) {
    maps[i].depth.at<float>(y, x) = depth;
    maps[i].packed.at<cv::Vec4f>(y, x) = {n[0], n[1], n[2], depth};
  }
  void Reverse() {
    std::reverse(frames.begin(), frames.end());
    std::reverse(maps.begin(), maps.end());
    std::reverse(o.fusion.priors.begin(), o.fusion.priors.end());
    std::reverse(refs.begin(), refs.end());
    for (auto& list : refs)
      for (int& j : list) j = int(refs.size()) - 1 - j;
  }
  void AttachPriors() {
    for (auto& p : priors)
      o.fusion.priors.push_back({&p.depth, p.normal, &p.confidence, &p.edge, 1, 1});
  }
  Status OnDepth(const DepthMap&) override { return {}; }
  Status OnPoints(const Point* p, size_t n) override {
    points.insert(points.end(), p, p + n);
    return {};
  }
  size_t Run() {
    points.clear();
    Statistics stats;
    ValidateOptions(o);
    FuseDepthMaps(frames, maps, refs, o, pool, *this, stats, cancel, accuracy, &sample);
    scratch_bytes = stats.scratch_bytes;
    EXPECT_EQ(stats.points, points.size());
    return points.size();
  }
};

TEST(FusionAccuracy, IndoorDefaultsUseMeasuredScoresWithOrWithoutPriors) {
  Rig r(1);
  r.refs[1].clear();
  r.o.min_consistent_views = 1;
  r.o.fusion = {};
  r.accuracy = {};
  EXPECT_TRUE(r.o.fusion.joint_consistency && r.o.fusion.subpixel_match);
  EXPECT_FLOAT_EQ(r.o.fusion.joint_weak_min_score, .23f);
  EXPECT_TRUE(r.o.fusion.visibility_all_views && r.o.fusion.visibility_conflicts);
  EXPECT_TRUE(r.accuracy.adaptive_joint_score);
  EXPECT_FLOAT_EQ(r.accuracy.joint_prior_penalty, .8f);
  EXPECT_FLOAT_EQ(r.accuracy.high_coverage_conflict_depth_ratio, .005f);
  r.Set(1, 2.012f);  // exp(-1.2) clears .23, but not .23 * 1.8.
  EXPECT_EQ(r.Run(), 1u);
  EXPECT_EQ(r.sample.high_coverage.size(), r.frames.size());
  r.AttachPriors();
  for (auto& p : r.priors) p.depth = 2.2f;
  EXPECT_EQ(r.Run(), 0u);
  r.o.fusion_mode = 0;
  EXPECT_EQ(r.Run(), 1u);
  EXPECT_TRUE(r.sample.high_coverage.empty());
}

TEST(FusionAccuracy, AdaptiveScoreOnlyHelpsIndependentMultiCameraSupport) {
  Rig r(3, 16, 16);
  for (int i = 1; i <= 3; ++i) r.refs[i].clear();
  r.o.min_consistent_views = 1;
  auto& f = r.o.fusion;
  f.joint_consistency = true;
  f.joint_weak_min_score = .6f;
  auto fill = [&](int exact) {
    for (int q = 0; q < 256; ++q) {
      r.Set(0, 2.f, {0, 0, -1}, q % 16, q / 16);
      for (int j = 1; j <= 3; ++j) {
        // A relative depth error of .005 scores exp(-1). Three such
        // observations can qualify together, but a single one never can.
        const bool missing = q == 255 && j != 1;
        const float z = q < exact ? 2.f : 2.01f;
        r.Set(j, missing ? 0.f : z, {0, 0, -1}, q % 16, q / 16);
      }
    }
  };
  fill(32);
  ASSERT_EQ(r.Run(), 32u);
  EXPECT_EQ(r.sample.eligible, 0u);
  r.accuracy.adaptive_joint_score = true;
  EXPECT_EQ(r.Run(), 255u);
  EXPECT_EQ(r.sample.eligible, 255u);
  EXPECT_EQ(r.sample.passed, 32u);
  EXPECT_FLOAT_EQ(r.sample.support_cap, 223.f / 64.f);
  fill(16);
  EXPECT_EQ(r.Run(), 255u);
  EXPECT_FLOAT_EQ(r.sample.support_cap, 4.f);
  fill(10);
  EXPECT_EQ(r.Run(), 10u);
  EXPECT_FLOAT_EQ(r.sample.support_cap, 1.f);
  fill(120);
  EXPECT_EQ(r.Run(), 120u);
  EXPECT_FLOAT_EQ(r.sample.support_cap, 1.f);
  fill(16);
  for (int q = 127; q < 256; ++q) r.Set(0, 0.f, {}, q % 16, q / 16);
  EXPECT_EQ(r.Run(), 16u);  // Too few independent measurements to change the score.
  EXPECT_EQ(r.sample.eligible, 127u);
  EXPECT_FLOAT_EQ(r.sample.support_cap, 1.f);
  r.Set(0, 2.f, {0, 0, -1}, 15, 7);
  EXPECT_EQ(r.Run(), 128u);
  EXPECT_EQ(r.sample.eligible, 128u);
  EXPECT_FLOAT_EQ(r.sample.support_cap, 3.5f);
}

TEST(FusionAccuracy, PackedRowsApplySupportCreditBeforeEarlyRejection) {
  Rig r(3, 4, 60);
  r.refs = {{1, 2, 3}, {}, {}, {}};
  r.o.min_consistent_views = 1;
  auto& f = r.o.fusion;
  f.joint_consistency = true;
  f.joint_min_score = .17f;
  f.joint_weak_min_score = .23f;
  // After 16 exact matches, pack 1, 2, 3, 3 votes per row across a strip
  // boundary. exp(-1.8) < .17, but even sqrt(2) * exp(-1.8) > .23.
  for (int y = 0; y < 60; ++y) {
    for (int x = 0; x < 4; ++x) {
      r.Set(0, 2.f, {0, 0, -1}, x, y);
      for (int j = 1; j <= 3; ++j) {
        const float depth = y < 4 ? 2.f : (j + x >= 3 ? 2.018f : 0.f);
        r.Set(j, depth, {0, 0, -1}, x, y);
      }
    }
  }
  ASSERT_EQ(r.Run(), 16u);
  r.accuracy.adaptive_joint_score = true;
  ASSERT_EQ(r.Run(), 16u + 56u * 3);
  EXPECT_EQ(r.sample.eligible, 128u);
  EXPECT_EQ(r.sample.passed, 16u);
  EXPECT_FLOAT_EQ(r.sample.support_cap, 3.5f);
  // The rejected single-source pixel still owns a slot in each packed row.
  for (size_t i = 16; i < r.points.size(); ++i) {
    const auto& p = r.points[i].xyz;
    EXPECT_NEAR(100.f * p[0] / p[2], 1 + (i - 16) % 3, 1.e-4f);
    EXPECT_NEAR(100.f * p[1] / p[2], 4 + (i - 16) / 3, 1.e-4f);
  }
}

TEST(FusionAccuracy, CoverageNeedsEnoughPositionsInEachCamera) {
  for (int width : {7, 8}) {
    Rig r(3, width, 8);
    r.o.fusion.joint_consistency = true;
    r.accuracy.adaptive_joint_score = true;
    for (int j = 0; j <= 3; ++j)
      for (int y = 0; y < 8; ++y)
        for (int x = 0; x < width; ++x) r.Set(j, 2.f, {0, 0, -1}, x, y);
    EXPECT_EQ(r.Run(), size_t(width * 8));
    EXPECT_EQ(r.sample.positions, size_t(width * 8));
    EXPECT_EQ(r.sample.passed, r.sample.positions);
    ASSERT_EQ(r.sample.high_coverage.size(), 4u);
    EXPECT_EQ(r.sample.high_coverage[0], width == 8);
    EXPECT_EQ(std::count(r.sample.high_coverage.begin(), r.sample.high_coverage.end(), 1),
              width == 8 ? 1 : 0);
  }
}

TEST(FusionAccuracy, OneConflictRequiresCoverageAndBetterWeakEvidence) {
  Rig r(7, 16, 16);
  r.o.min_consistent_views = 1;
  auto& f = r.o.fusion;
  f.joint_consistency = f.visibility_conflicts = f.visibility_all_views = true;
  r.refs[0] = {1};
  for (int j : {1, 3, 4, 5, 6, 7}) r.refs[j].clear();
  r.refs[2] = {3, 4, 5};
  r.maps[0].cost.at<float>(0, 0) = .25f;
  // Camera 2 is not paired with 0. Its own three agreeing sources can
  // establish coverage, but cannot cast any votes for the point in 0.
  auto fill = [&](float depth, int valid) {
    for (int j = 2; j <= 5; ++j)
      for (int q = 0; q < 256; ++q) r.Set(j, q < valid ? depth : 0.f, {0, 0, -1}, q % 16, q / 16);
  };
  auto reference_kept = [&] {
    r.Run();
    return std::any_of(r.points.begin(), r.points.end(),
                       [](const Point& p) { return std::abs(p.xyz[2] - 2.f) < 1.e-5f; });
  };
  fill(2.018f, 86);
  EXPECT_TRUE(reference_kept());  // Below the ordinary 1% threshold.
  r.accuracy.high_coverage_conflict_depth_ratio = .005f;
  EXPECT_FALSE(reference_kept());
  EXPECT_EQ(r.sample.positions, 256u);
  EXPECT_EQ(r.sample.passed, 86u);
  ASSERT_EQ(r.sample.high_coverage.size(), r.frames.size());
  EXPECT_TRUE(r.sample.high_coverage[2]);
  EXPECT_FLOAT_EQ(r.sample.support_cap, 1.f);
  r.refs[0] = {1, 6};
  EXPECT_FALSE(reference_kept());
  r.refs[0].push_back(7);
  EXPECT_FALSE(reference_kept());
  r.refs[0] = {1};
  fill(2.008f, 86);
  EXPECT_TRUE(reference_kept());  // Within the selected tolerance.
  fill(2.12f, 86);
  f.weak_conflict_views = 5;
  EXPECT_TRUE(reference_kept());  // A jump to another layer requires multiple conflicts.
  f.weak_conflict_views = 4;
  EXPECT_FALSE(reference_kept());  // All four measured weak rays still count.
  fill(2.018f, 86);
  r.maps[2].cost.at<float>(0, 0) = .25f;
  EXPECT_TRUE(reference_kept());  // An equal-cost weak ray cannot veto.
  r.maps[2].cost.at<float>(0, 0) = 0.f;
  fill(2.018f, 85);
  EXPECT_TRUE(reference_kept());  // Holes count against coverage.
  EXPECT_FALSE(r.sample.high_coverage[2]);
  fill(1.8f, 256);
  EXPECT_TRUE(reference_kept());  // A nearer measurement is an occluder.
  r.Set(1, 0.f);
  EXPECT_FALSE(reference_kept());
}

TEST(FusionAccuracy, VisibilityBoundPreservesBothVetoThresholds) {
  Rig r(5, 8, 8);
  r.refs = {{1}, {}, {3, 4, 5}, {}, {}, {}};
  r.o.min_consistent_views = 1;
  auto& f = r.o.fusion;
  f.joint_consistency = f.visibility_conflicts = f.visibility_all_views = true;
  f.conflict_depth_ratio = .01f;
  f.strong_conflict_views = 2;
  // Only unpaired camera 2 has both high coverage and a textured ray.
  // Its nearest and farthest measured depths are both exactly 2.
  r.frames[2].color.at<cv::Vec3b>(0, 1) = {250, 250, 250};
  for (int j = 2; j <= 5; ++j)
    for (int y = 0; y < 8; ++y)
      for (int x = 0; x < 8; ++x) r.Set(j, 2.f, {0, 0, -1}, x, y);
  auto fuse = [&](float z) {
    for (int j : {0, 1}) r.Set(j, z);
    return r.Run();
  };
  const float limit = 2.f * (1.f - .005f);
  const float inside = std::nextafter(limit, 0.f);
  ASSERT_GT(inside, 2.f * (1.f - f.conflict_depth_ratio));
  EXPECT_EQ(fuse(inside), 65u);
  r.accuracy.high_coverage_conflict_depth_ratio = .005f;
  EXPECT_EQ(fuse(limit), 65u);  // Equality cannot veto.
  ASSERT_EQ(fuse(inside), 64u);
  ASSERT_EQ(r.sample.high_coverage.size(), r.frames.size());
  EXPECT_TRUE(r.sample.high_coverage[2]);
  for (const auto& p : r.points) EXPECT_NEAR(p.xyz[2], 2.f, 1.e-6f);

  // A larger single-camera ratio must not prune ordinary conflict votes.
  r.accuracy.high_coverage_conflict_depth_ratio = .02f;
  EXPECT_EQ(fuse(1.97f), 65u);
  f.strong_conflict_views = 1;
  EXPECT_EQ(fuse(1.97f), 64u);
}

TEST(FusionAccuracy, ConfidentDisagreementOnlyRaisesTheMeasuredThreshold) {
  Rig r(1);
  r.refs[1].clear();
  r.o.min_consistent_views = 1;
  auto& f = r.o.fusion;
  f.joint_consistency = true;
  f.joint_weak_min_score = .6f;
  r.AttachPriors();
  for (auto& p : r.priors) p.depth = 2.2f;
  EXPECT_EQ(r.Run(), 1u);
  r.accuracy.joint_prior_penalty = .8f;
  EXPECT_EQ(r.Run(), 0u);
  r.priors[1].confidence = 0.f;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_FLOAT_EQ(r.points[0].xyz[2], 2.f);
  r.priors[1].confidence = 1.f;
  r.priors[0].depth = 0.f;
  EXPECT_EQ(r.Run(), 1u);
  r.priors[0].depth = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(r.Run(), 1u);
  r.priors[0].depth = 100.f;
  EXPECT_EQ(r.Run(), 1u);
  r.priors[0].depth = 2.2f;
  r.priors[0].confidence = std::numeric_limits<float>::infinity();
  EXPECT_EQ(r.Run(), 1u);
  r.priors[0].confidence = .4f;
  for (auto& p : r.priors) p.depth = 2.f;
  r.Set(1, 0.f);
  EXPECT_EQ(r.Run(), 0u);  // Even perfect priors cannot vote for missing measurements.
}

TEST(FusionAccuracy, ConfidenceDepthAndSupportControlThePenalty) {
  Rig r(3);
  for (int i = 1; i <= 3; ++i) r.refs[i].clear();
  r.o.min_consistent_views = 1;
  auto& f = r.o.fusion;
  f.joint_consistency = true;
  r.AttachPriors();
  r.accuracy.joint_prior_penalty = 1.f;
  for (auto& p : r.priors) {
    p.confidence = 1.f / 6.f;
    p.depth = 2.04f;
  }
  for (bool independent : {false, true}) {
    f.decouple_support_dedup = independent;
    r.refs[0] = {1};
    // A 2% discrepancy at half confidence contributes 0.25. One measured
    // source gives a 1.25x threshold, two give 1.125x, three are unchanged.
    f.joint_weak_min_score = .79f;
    EXPECT_EQ(r.Run(), 1u);
    f.joint_weak_min_score = .81f;
    EXPECT_EQ(r.Run(), 0u);
    r.refs[0].push_back(2);
    EXPECT_EQ(r.Run(), 1u);
    f.joint_weak_min_score = .9f;
    EXPECT_EQ(r.Run(), 0u);
    r.refs[0].push_back(3);
    EXPECT_EQ(r.Run(), 1u);
  }
}

TEST(FusionAccuracy, RequiresOnlyAlignedDepthAndConfidence) {
  Rig r(2);
  r.o.fusion.joint_consistency = true;
  r.accuracy.joint_prior_penalty = .8f;
  EXPECT_EQ(r.Run(), 1u);  // No supplied prior, so no penalty.
  r.AttachPriors();
  auto& p = r.o.fusion.priors[1];
  p.normal = nullptr;
  p.edge = nullptr;
  EXPECT_EQ(r.Run(), 1u);
  p.width = 2;
  EXPECT_THROW(r.Run(), Status);
  p.width = 1;
  p.confidence = nullptr;
  EXPECT_THROW(r.Run(), Status);
  p.confidence = &r.priors[1].confidence;
  p.depth = nullptr;
  EXPECT_THROW(r.Run(), Status);
}

TEST(FusionV4, RechecksBothAcceptedAndRejectedEstimatesAfterAClaim) {
  Rig r(2, 3, 35);
  r.refs[1].clear();
  r.refs[2].clear();
  r.o.min_consistent_views = 1;
  auto& f = r.o.fusion;
  f.joint_consistency = f.visibility_conflicts = f.visibility_all_views = true;
  // The two reference rays share source 1's pixel zero. For x=1 its
  // round trip has a one-pixel error and contributes exp(-1).
  r.frames[1].lens.K[0] = 40.f;
  r.Set(0, 2.f, {0, 0, -1}, 1);
  r.Set(2, 2.f, {0, 0, -1}, 1);
  f.joint_weak_min_score = .85f;
  ASSERT_EQ(r.Run(), 2u);  // Rejection becomes acceptance after x=0 commits.
  EXPECT_NEAR(r.points[1].xyz[0], .02f, 1e-6f);
  r.Set(2, 2.018f, {0, 0, -1}, 1);
  f.joint_weak_min_score = .23f;
  ASSERT_EQ(r.Run(), 1u);  // The remaining vote alone now scores too little.
  EXPECT_NEAR(r.points[0].xyz[0], 0.f, 1e-6f);
}

TEST(FusionV4, OccupiedSourcesStillCountFreeSpaceViolations) {
  Rig r(4);
  r.refs = {{1, 2}, {}, {}, {1, 2, 4}, {}};
  r.o.min_consistent_views = 1;
  r.o.min_free_space_violations = 2;
  r.o.fusion.joint_consistency = true;
  // View 0 takes both measurements. For view 3 they can no longer vote,
  // but the failed round trips still contradict its nearer surface.
  for (int i : {0, 1, 2}) r.Set(i, 2.3f);
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.3f, 1e-6f);
  for (int i : {0, 1, 2}) r.Set(i, 2.f);
  EXPECT_EQ(r.Run(), 2u);
  r.o.min_consistent_views = 2;
  EXPECT_EQ(r.Run(), 1u);
}

TEST(FusionV4, PackedRowsRetainRasterOrderWithVariableSupport) {
  constexpr int width = 13, height = 67;
  Rig r(3, width, height);
  r.refs = {{1, 2, 3}, {}, {}, {}};
  r.o.min_consistent_views = 1;
  r.o.fusion.joint_consistency = true;
  std::vector<int> accepted;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int pixel = y * width + x;
      const int hits = pixel % 4;
      const bool valid = pixel % 7 != 0;
      r.Set(0, valid ? 2.f : 0.f, {0, 0, -1}, x, y);
      for (int j = 1; j <= 3; ++j) r.Set(j, j <= hits ? 2.f : 0.f, {0, 0, -1}, x, y);
      if (valid && hits) accepted.push_back(pixel);
    }
  }
  ASSERT_EQ(r.Run(), accepted.size());
  for (size_t i = 0; i < accepted.size(); ++i) {
    EXPECT_NEAR(r.points[i].xyz[0], .02f * (accepted[i] % width), 1e-6f);
    EXPECT_NEAR(r.points[i].xyz[1], .02f * (accepted[i] / width), 1e-6f);
  }
}

TEST(FusionV4, WeakThresholdMayBeLowerThanTexturedThreshold) {
  Rig r(2);
  r.o.fusion.joint_consistency = true;
  r.o.fusion.joint_min_score = .5f;
  r.o.fusion.joint_weak_min_score = .3f;
  for (int i : {1, 2}) r.Set(i, 2.01f);
  EXPECT_EQ(r.Run(), 1u);
  r.o.fusion.reliability_max_var = 0.f;
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV4, JointScoreUsesRadiansAndOnlySupportingSources) {
  Rig r(3);
  auto& f = r.o.fusion;
  f.joint_consistency = true;
  // Two identical votes give exp(-200 * .002 - 10 * .05) = .40657.
  for (int i : {1, 2}) r.Set(i, 2.004f, {std::sin(.05f), 0, -std::cos(.05f)});
  r.Set(3, 0);
  f.joint_weak_min_score = .406f;
  EXPECT_EQ(r.Run(), 1u);
  f.joint_weak_min_score = .407f;
  EXPECT_EQ(r.Run(), 0u);
  f.reliability_max_var = 0;
  EXPECT_EQ(r.Run(), 1u);
  f.joint_normal_deg = 2;
  EXPECT_EQ(r.Run(), 0u);
  f.joint_consistency = false;
  EXPECT_EQ(r.Run(), 1u);
}

TEST(FusionV4, JointScoreRejectsInvalidNormalsAndChecksDecoupledVotes) {
  Rig r(2);
  auto& f = r.o.fusion;
  f.decouple_support_dedup = f.robust_3d_fusion = f.joint_consistency = true;
  r.Set(1, 2.f, {});
  EXPECT_EQ(r.Run(), 0u);
  r.Set(1, 2.012f);
  r.Set(2, 2.012f);
  EXPECT_EQ(r.Run(), 0u);
  f.joint_weak_min_score = .25f;
  ASSERT_EQ(r.Run(), 1u);
  r.Set(0, 2.f, {});
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV4, PixelRoundTripUsesTheMeasuredRay) {
  Rig r(2, 3);
  for (int i : {1, 2}) r.frames[i].lens.t[0] = .005f;
  auto& f = r.o.fusion;
  f.joint_consistency = true;
  // Projection u=0.25 samples the nearest pixel at u=0. Other errors
  // vanish, so each vote is exp(-0.25), not one.
  f.joint_weak_min_score = .78f;
  EXPECT_EQ(r.Run(), 0u);
  f.joint_weak_min_score = .77f;
  EXPECT_EQ(r.Run(), 1u);
}

TEST(FusionV4, RoundingCannotEscapeASinglePixelSource) {
  Rig r(3);
  r.refs[0].resize(2);
  // This value passes the half-pixel bound, but adding .5f in float rounds to 1.
  const float edge = std::nextafter(.5f, 0.f);
  for (int i : {1, 2, 3}) r.frames[i].lens.K[2] = r.frames[i].lens.K[5] = edge;
  ASSERT_EQ(r.Run(), 1u);
  r.o.fusion.joint_consistency = true;
  r.o.fusion.visibility_conflicts = r.o.fusion.visibility_all_views = true;
  r.o.fusion.weak_conflict_views = 1;
  r.maps[0].cost.setTo(.2f);
  ASSERT_EQ(r.Run(), 1u);
  r.Set(3, 2.1f);
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV4, ReplayReservesTheActualStripBuffers) {
  Options o;
  const auto legacy = PlanFusionStrip(o, 1600, 1200, 8);
  EXPECT_EQ(legacy.rows, 32);
  EXPECT_EQ(legacy.bytes, 32u * 1600 * (8 * sizeof(int) + 1));
  o.fusion_mode = 1;
  o.fusion.joint_consistency = true;
  const auto joint = PlanFusionStrip(o, 1600, 1200, 8);
  EXPECT_TRUE(joint.refine);
  EXPECT_GT(joint.bytes, legacy.bytes);
  EXPECT_LT(joint.rows, 32);
  EXPECT_EQ(PlanFusionStrip(o, 0, 1200, 8).bytes, 0u);
  EXPECT_EQ(PlanFusionStrip(o, 1600, 1, 8).rows, 1);
  o.fusion.decouple_support_dedup = true;
  EXPECT_EQ(PlanFusionStrip(o, 1600, 1200, 8).bytes, 0u);
}

TEST(FusionV4, ConflictAndScoreAreIndependentOfLegacyFusion) {
  Rig r(2);
  r.o.fusion_mode = 0;
  r.Set(1, 2.014f, {1, 0, 0});
  r.Set(2, 2.014f, {1, 0, 0});
  ASSERT_EQ(r.Run(), 1u);
  auto before = r.points;
  r.o.fusion.joint_consistency = r.o.fusion.visibility_conflicts = true;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_EQ(before.front().xyz, r.points.front().xyz);
  EXPECT_EQ(before.front().normal, r.points.front().normal);
  EXPECT_EQ(before.front().rgb, r.points.front().rgb);
}

TEST(FusionV4, TwoTexturedConflictsRejectWeakReferenceButNotOcclusions) {
  Rig r(4, 2);
  r.o.fusion.visibility_conflicts = true;
  for (int i : {3, 4}) {
    r.frames[i].color.at<cv::Vec3b>(0, 1) = {250, 250, 250};
    r.Set(i, 2.03f);
  }
  EXPECT_EQ(r.Run(), 0u);
  r.Set(4, 1.f);
  EXPECT_EQ(r.Run(), 1u);
  r.Set(4, 0.f);
  EXPECT_EQ(r.Run(), 1u);
  r.Set(4, 2.03f);
  r.frames[0].color.at<cv::Vec3b>(0, 1) = {250, 250, 250};
  EXPECT_EQ(r.Run(), 1u);
}

TEST(FusionV4, UnpairedCamerasMayVetoButNeverSupport) {
  Rig r(4, 2);
  r.refs[0].resize(2);
  r.o.fusion.visibility_conflicts = true;
  for (int i : {3, 4}) {
    r.frames[i].color.at<cv::Vec3b>(0, 1) = {250, 250, 250};
    r.Set(i, 2.03f);
  }
  EXPECT_EQ(r.Run(), 1u);
  r.o.fusion.visibility_all_views = true;
  EXPECT_EQ(r.Run(), 0u);
  r.Set(4, 2.f);
  EXPECT_EQ(r.Run(), 1u);
  r.Set(2, 0.f);
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV4, VisibilityDepthBoundIsStrictAndUsesTheWholeMap) {
  Rig r(3, 2);
  r.refs[0].resize(2);
  auto& f = r.o.fusion;
  f.joint_consistency = f.visibility_conflicts = f.visibility_all_views = true;
  f.strong_conflict_views = 1;
  f.conflict_depth_ratio = .5f;
  r.frames[3].color.at<cv::Vec3b>(0, 1) = {250, 250, 250};
  r.Set(3, 4.f);
  ASSERT_EQ(r.Run(), 1u);  // 2 == 4 * (1 - 0.5) is not a violation.
  r.Set(3, std::nextafter(4.f, 5.f));
  EXPECT_EQ(r.Run(), 0u);
  r.Set(3, 0.f);
  r.Set(3, 5.f, {0, 0, -1}, 1);
  EXPECT_EQ(r.Run(), 1u);  // Only the projected ray can cast a veto.
  r.frames[3].lens.K[2] = 1.f;
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV4, WeakConflictsRequireBetterEvidence) {
  Rig r(6);
  for (int i = 3; i <= 6; ++i) r.Set(i, 2.04f);
  r.o.fusion.visibility_conflicts = true;
  EXPECT_EQ(r.Run(), 1u);  // Equal costs.
  r.maps[0].cost.setTo(.2f);
  EXPECT_EQ(r.Run(), 0u);
  r.maps[4].cost.release();
  EXPECT_EQ(r.Run(), 1u);
  r.o.fusion.weak_conflict_views = 3;
  EXPECT_EQ(r.Run(), 0u);
  r.o.fusion_mode = 0;
  EXPECT_EQ(r.Run(), 1u);
}

TEST(FusionV4, ExplicitJointThresholdsAreValidatedFromYaml) {
  Rig r(2);
  auto& f = r.o.fusion;
  EXPECT_FALSE(f.joint_consistency || f.visibility_conflicts);
  cv::FileStorage config(
      "%YAML:1.0\n---\nfusion:\n  joint_consistency: true\n  joint_min_score: 0.22\n"
      "  visibility_conflicts: true\n  strong_conflict_views: 3\n  conflict_depth_ratio: 0.015\n",
      cv::FileStorage::READ | cv::FileStorage::MEMORY);
  AccuracyOptions accuracy;
  io::ReadFusionConfig(config["fusion"], f, accuracy);
  EXPECT_TRUE(f.joint_consistency && f.visibility_conflicts);
  EXPECT_EQ(f.strong_conflict_views, 3);
  EXPECT_FLOAT_EQ(f.joint_min_score, .22f);
  EXPECT_FLOAT_EQ(f.conflict_depth_ratio, .015f);
  EXPECT_NO_THROW(ValidateOptions(r.o));
  f.weak_conflict_views = 0;
  EXPECT_THROW(ValidateOptions(r.o), Status);
  f.weak_conflict_views = 4;
  f.joint_min_score = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(ValidateOptions(r.o), Status);
}

TEST(FusionV2, LegacyModeIgnoresWeightedGates) {
  Rig r(2);
  r.o.fusion_mode = 0;
  r.o.fusion.min_view_cos = 0.9f;
  r.o.fusion.high_cost_thresh = 0.1f;
  r.o.fusion.prior_completion = true;
  r.maps[0].cost.setTo(1.f);
  r.Set(0, 2.f, {1, 0, 0});
  r.Set(1, 2.01f);
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_FLOAT_EQ(r.points[0].xyz[2], 2.f);
  EXPECT_FLOAT_EQ(r.points[0].normal[0], 1.f);
}

TEST(FusionV2, GrazingReferenceAndSource) {
  Rig r(2);
  r.o.max_normal_angle_deg = 0;
  r.Set(0, 2.f, {1, 0, 0});
  EXPECT_EQ(r.Run(), 1u);
  r.o.fusion.min_view_cos = 0.2f;
  EXPECT_EQ(r.Run(), 0u);
  r.Set(0, 2.f);
  r.Set(2, 2.f, {1, 0, -0.1f});
  EXPECT_EQ(r.Run(), 0u);
  r.Set(2, 2.f, {0, 0, 1});
  EXPECT_EQ(r.Run(), 1u);
}

TEST(FusionV2, EdgeAndMatchingCostRaiseSupport) {
  Rig r(3, 2);
  r.o.fusion.max_depth_grad_rel = 0.05f;
  r.Set(0, 3.f, {0, 0, -1}, 1);
  r.Set(3, 0.f);
  EXPECT_EQ(r.Run(), 0u);
  r.Set(3, 2.f);
  EXPECT_EQ(r.Run(), 1u);
  r.maps[0].cost.setTo(0.3f);
  EXPECT_EQ(r.Run(), 0u);
  r.Set(0, 2.f, {0, 0, -1}, 1);
  r.Set(3, 0.f);
  EXPECT_EQ(r.Run(), 1u);
  r.o.fusion.high_cost_thresh = 0.25f;
  EXPECT_EQ(r.Run(), 0u);
  r.maps[0].cost.setTo(0.25f);
  EXPECT_EQ(r.Run(), 1u);
  r.maps[0].cost.release();
  EXPECT_EQ(r.Run(), 1u);
  r.maps[1].cost.setTo(0.3f);  // This source borders a missing measurement.
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV2, VisibilityUsesBothAbsoluteAndProportionalThresholds) {
  Rig r(5);
  r.Set(3, 2.2f);
  r.Set(4, 2.2f);
  r.Set(5, 0.f);
  EXPECT_EQ(r.Run(), 1u);  // Legacy: two violations do not outvote three observations.
  r.o.fusion.max_free_space_violation_ratio = 0.9f;
  EXPECT_EQ(r.Run(), 0u);
  r.Set(4, 1.f);  // Occlusion. Neither it nor the hole is a visible check.
  EXPECT_EQ(r.Run(), 1u);
  r.o.min_free_space_violations = 0;
  r.o.fusion.max_free_space_violation_ratio = 1.f / 3.f;
  EXPECT_EQ(r.Run(), 0u);
  r.Set(5, 2.f);
  EXPECT_EQ(r.Run(), 1u);
}

TEST(FusionV2, RelaxationNeedsTightNormalsSafeIncidenceAndClearVisibility) {
  Rig r(4);
  for (int i = 1; i <= 3; ++i) r.Set(i, 2.03f);
  r.Set(4, 0.f);
  EXPECT_EQ(r.Run(), 0u);
  r.o.fusion.weak_tex_max_rel_depth_error = 0.016f;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.0225f, 1.e-5f);
  r.Set(3, 2.03f, {0.5f, 0, -0.866f});
  EXPECT_EQ(r.Run(), 0u);
  r.Set(3, 2.03f);
  r.Set(4, 2.3f);
  r.o.min_free_space_violations = 0;
  EXPECT_EQ(r.Run(), 0u);
  r.Set(4, 0.f);
  r.AttachPriors();
  r.priors[0].edge = 255;
  EXPECT_EQ(r.Run(), 0u);
  r.priors[0].edge = 0;
  for (int i = 0; i < 4; ++i) r.Set(i, i ? 2.03f : 2.f, {0.96f, 0, -0.28f});
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV2, PriorNeedsTwoSourcesCameraRotationAndZeroViolations) {
  Rig r(3);
  r.AttachPriors();
  for (int i = 0; i <= 3; ++i) {
    r.Set(i, 0.f);
    r.priors[i].normal[0] = 0.6f;
    r.priors[i].normal[2] = -0.8f;
  }
  r.priors[3].confidence = 0.f;
  r.priors[2].normal[0] = 0.f;
  r.priors[2].normal[1] = 0.6f;
  auto& c = r.frames[2].lens;
  c.R[0] = c.R[4] = 0;
  c.R[1] = -1;
  c.R[3] = 1;
  EXPECT_EQ(r.Run(), 0u);
  r.o.fusion.prior_completion = true;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].normal[0], 0.6f, 1.e-5f);
  EXPECT_EQ(r.points[0].rgb[0], 30);
  r.priors[1].edge = 1;
  EXPECT_EQ(r.Run(), 0u);
  r.priors[1].edge = 0;
  r.priors[1].confidence = 0.399f;
  EXPECT_EQ(r.Run(), 0u);
  r.priors[1].confidence = 0.4f;
  r.priors[1].depth = 2.04f;
  EXPECT_EQ(r.Run(), 0u);
  r.priors[1].depth = 2.f;
  r.Set(3, 2.3f);
  EXPECT_EQ(r.Run(), 0u);
  r.Set(3, 0.f);
  r.priors[1].normal[0] = 0.f;
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV2, PriorFootprintCountsEachSourceAtMostOnceAndRespectsEdges) {
  Rig r(2, 2);
  r.o.fusion.prior_completion = true;
  float depth[2] = {2.f, 2.f}, normal[6] = {0, 0, -1, 0, 0, -1};
  float confidence[3][2] = {{0.5f, 0.f}, {0.5f, 0.5f}, {0.f, 0.f}};
  uint8_t edge[3][2] = {};
  for (int i = 0; i < 3; ++i) {
    r.Set(i, 0.f);
    if (i) r.frames[i].lens.t[0] = 0.008f;  // The reference projects to x = 0.4.
    r.o.fusion.priors.push_back({depth, normal, confidence[i], edge[i], 2, 1});
  }
  EXPECT_EQ(r.Run(), 0u);  // Two good pixels but only one supporting camera.
  confidence[2][1] = 0.5f;
  EXPECT_EQ(r.Run(), 1u);
  edge[2][0] = 1;
  EXPECT_EQ(r.Run(), 0u);
  edge[2][0] = 0;
  r.Set(2, 2.4f, {0, 0, -1}, 1);  // The alternate pixel would violate free space.
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV2, PriorCannotBypassHighCostSupportButMayFillAMissingDepth) {
  Rig r(3);
  r.AttachPriors();
  r.o.fusion.high_cost_thresh = 0.25f;
  r.o.fusion.prior_completion = true;
  for (int i = 1; i <= 3; ++i) r.Set(i, 0.f);
  r.maps[0].cost.setTo(0.4f);
  r.priors[3].edge = 1;
  EXPECT_EQ(r.Run(), 0u);
  r.priors[3].edge = 0;
  EXPECT_EQ(r.Run(), 1u);
  r.priors[3].edge = 1;
  r.Set(0, 0.f);
  EXPECT_EQ(r.Run(), 1u);
}

TEST(FusionV2, RecoveryDoesNotReplaceOrDuplicateAStrictPoint) {
  Rig r(3);
  r.AttachPriors();
  for (auto& p : r.priors) p.depth = 2.02f;
  r.o.fusion.weak_tex_max_rel_depth_error = 0.018f;
  r.o.fusion.prior_completion = true;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_FLOAT_EQ(r.points.front().xyz[2], 2.f);
  r.cancel = true;
  EXPECT_THROW(r.Run(), Status);
}

TEST(FusionV2, ASourceCanVerifyOnlyOneNewReferencePerPass) {
  Rig r(3, 3);
  r.o.max_reprojection_error_px = 3;
  for (int i = 0; i <= 3; ++i) {
    // All reference pixels round to source column zero.
    if (i) r.frames[i].lens.K[0] = 20;
    for (int x = 1; x < 3; ++x) r.Set(i, 2.f, {0, 0, -1}, x);
  }
  ASSERT_EQ(r.Run(), 1u);
  auto first = r.points.front();
  r.o.fusion.weak_tex_max_rel_depth_error = 0.016f;
  ASSERT_EQ(r.Run(), 2u);
  EXPECT_EQ(first.xyz, r.points.front().xyz);
  EXPECT_GT(r.points.back().xyz[0], 0);
}

TEST(FusionV2, InvalidParametersAndIncompletePriorFailExplicitly) {
  Rig r(2);
  r.o.fusion.max_free_space_violation_ratio = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(r.Run(), Status);
  r.o.fusion.max_free_space_violation_ratio = 0.f;
  r.o.fusion.weak_tex_min_views = 33;
  EXPECT_THROW(r.Run(), Status);
  r.o.fusion.weak_tex_min_views = 3;
  r.o.fusion.prior_completion = true;
  EXPECT_THROW(r.Run(), Status);
  r.AttachPriors();
  r.o.fusion.priors[0].confidence = nullptr;
  EXPECT_THROW(r.Run(), Status);
}

TEST(FusionV3, SubpixelReconstructsTiltedPlaneOnTheProjectedRay) {
  Rig r(2, 2, 2);
  // World plane Z = 2 + .6 X + .3 Y. Both sources project to (.4,.3).
  cv::Vec3f n{.6f, .3f, -1.f};
  r.Set(0, 2.f, n);
  for (int i : {1, 2}) {
    r.frames[i].lens.t[0] = .008f;
    r.frames[i].lens.t[1] = .006f;
    for (int y = 0; y < 2; ++y)
      for (int x = 0; x < 2; ++x)
        r.Set(i, (2.f - .6f * .008f - .3f * .006f) / (1.f - .006f * x - .003f * y), n, x, y);
  }
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_GT(std::abs(r.points[0].xyz[2] - 2.f), .003f);
  r.o.max_reprojection_error_px = .01f;
  EXPECT_EQ(r.Run(), 0u);
  r.o.fusion.subpixel_match = true;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[0], 0.f, 1.e-6f);
  EXPECT_NEAR(r.points[0].xyz[1], 0.f, 1.e-6f);
  EXPECT_NEAR(r.points[0].xyz[2], 2.f, 1.e-6f);
  EXPECT_NEAR(r.points[0].normal[0], n[0] / cv::norm(n), 1.e-6f);
}

TEST(FusionV3, DiscontinuityUsesOnlyAConsistentMeasuredRay) {
  Rig r(2, 2, 2);
  for (int i : {1, 2}) {
    r.frames[i].lens.t[0] = .012f;  // x=.6 rounds onto the background.
    r.frames[i].lens.t[1] = .006f;
    for (int y = 0; y < 2; ++y) {
      r.Set(i, 2.f, {0, 0, -1}, 0, y);
      r.Set(i, 3.f, {0, 0, -1}, 1, y);
    }
    r.frames[i].color.col(1).setTo(cv::Scalar(0, 0, 255));
  }
  r.o.fusion.max_free_space_violation_ratio = .3f;
  r.o.min_free_space_violations = 1;
  EXPECT_EQ(r.Run(), 0u);
  r.o.fusion.subpixel_match = true;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_FLOAT_EQ(r.points[0].xyz[2], 2.f);
  EXPECT_LT(r.points[0].xyz[0], -.005f);
  EXPECT_EQ(r.points[0].rgb[0], 30);
  r.o.max_reprojection_error_px = .1f;
  EXPECT_EQ(r.Run(), 0u);  // No fabricated depth at (.6,.3).
  r.o.max_reprojection_error_px = 2.f;
  r.Set(1, 0.f);
  EXPECT_EQ(r.Run(), 1u);
  r.Set(1, 0.f, {0, 0, -1}, 0, 1);
  EXPECT_EQ(r.Run(), 0u);
  // A tight step can still be inside the acceptance band. Nearest-neighbor
  // tie breaking must not switch back to the other layer after detecting it.
  for (int i : {1, 2}) {
    for (int y = 0; y < 2; ++y) {
      r.Set(i, 2.f, {0, 0, -1}, 0, y);
      r.Set(i, 2.008f, {0, 0, -1}, 1, y);
    }
  }
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_FLOAT_EQ(r.points[0].xyz[2], 2.f);
  EXPECT_EQ(r.points[0].rgb[0], 30);
  for (int i : {1, 2}) {
    r.Set(i, 0.f, {}, 0, 1);
    r.Set(i, 0.f, {}, 1, 1);
  }
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_FLOAT_EQ(r.points[0].xyz[2], 2.f);
  EXPECT_EQ(r.points[0].rgb[0], 30);
}

TEST(FusionV3, PlaneLimitsUseSourceNormalAndSceneScale) {
  Rig r(2);
  for (int i : {1, 2}) r.Set(i, 2.016f);
  EXPECT_EQ(r.Run(), 1u);
  r.o.fusion.max_plane_dist_ratio = .005f;
  EXPECT_EQ(r.Run(), 0u);  // 16 mm > 10 mm.
  r.Set(0, 4.f);
  for (int i : {1, 2}) r.Set(i, 4.016f);
  EXPECT_EQ(r.Run(), 1u);  // 16 mm < 20 mm.
  r.o.fusion.max_plane_dist_m = .015f;
  EXPECT_EQ(r.Run(), 0u);
  r.o.fusion.max_plane_dist_ratio = 0.f;
  EXPECT_EQ(r.Run(), 0u);
  r.o.fusion.max_plane_dist_m = 0.f;
  r.o.fusion.max_plane_dist_ratio = .0001f;
  r.Set(0, 2.f, {1, 0, -1});
  for (int i : {1, 2}) {
    r.frames[i].lens.t[0] = .008f;
    r.Set(i, 1.992f, {1, 0, -1});  // 8 mm Z difference, zero normal distance.
  }
  EXPECT_EQ(r.Run(), 1u);
  r.Set(2, 1.992f, {});
  EXPECT_EQ(r.Run(), 0u);  // Missing normals cannot bypass an active plane gate.
}

TEST(FusionV3, RelaxationChecksActualReferenceTextureIncludingBorders) {
  Rig r(3, 3, 3);
  for (int y = 0; y < 3; ++y)
    for (int x = 0; x < 3; ++x) {
      for (int i = 0; i <= 3; ++i) r.Set(i, i ? 2.03f : 2.f, {0, 0, -1}, x, y);
      r.frames[0].color.at<cv::Vec3b>(y, x) = cv::Vec3b::all((x + y) % 2 ? 255 : 0);
    }
  r.o.fusion.weak_tex_max_rel_depth_error = .018f;
  EXPECT_EQ(r.Run(), 9u);
  r.o.fusion.weak_tex_max_var = 16.f;
  EXPECT_EQ(r.Run(), 0u);
  r.frames[0].color.setTo(cv::Scalar::all(127));
  EXPECT_EQ(r.Run(), 9u);
  r.o.fusion.decouple_support_dedup = true;
  r.o.fusion.dedup_cell_scale = .8f;
  EXPECT_EQ(r.Run(), 9u);
  r.frames[0].color.at<cv::Vec3b>(1, 1) = cv::Vec3b::all(255);
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV3, HuberSolveKeepsOneModeIncludingAppearance) {
  Rig r(5);
  for (int i : {3, 4, 5}) {
    r.Set(i, 2.018f);
    r.frames[i].color.setTo(cv::Scalar(0, 0, 255));
  }
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.009f, 1.e-5f);
  r.o.fusion.robust_3d_fusion = true;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.f, 1.e-6f);
  EXPECT_EQ(r.points[0].rgb[0], 30);
  for (int i : {1, 2}) r.maps[i].cost.setTo(2.f);
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.018f, 1.e-6f);
  EXPECT_EQ(r.points[0].rgb[0], 255);
}

TEST(FusionV3, RechecksFusedPointAgainstRequiredSourceCount) {
  Rig r(3);
  r.o.min_consistent_views = 3;
  r.maps[0].cost.setTo(2.f);
  r.Set(1, 2.018f);
  r.Set(2, 2.018f);
  r.Set(3, 1.982f);
  EXPECT_EQ(r.Run(), 1u);
  r.o.fusion.robust_3d_fusion = true;
  EXPECT_EQ(r.Run(), 0u);  // Selected mode no longer sees camera three's measurement.
  r.o.min_consistent_views = 2;
  EXPECT_EQ(r.Run(), 1u);
}

TEST(FusionV3, IsolatedReferenceBetweenTwoSourceModesDoesNotCreateAThirdSheet) {
  Rig r(4);
  for (int i : {1, 2}) {
    r.Set(i, 1.986f);
    r.frames[i].color.setTo(cv::Scalar(0, 0, 220));
  }
  for (int i : {3, 4}) {
    r.Set(i, 2.014f);
    r.frames[i].color.setTo(cv::Scalar(0, 0, 10));
  }
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.f, 1.e-6f);
  r.o.fusion.robust_3d_fusion = true;
  for (int pass = 0; pass < 2; ++pass) {
    for (int i : {1, 2}) r.maps[i].cost.setTo(pass ? .08f : 0.f);
    for (int i : {3, 4}) r.maps[i].cost.setTo(pass ? 0.f : .08f);
    ASSERT_EQ(r.Run(), 1u);
    EXPECT_NEAR(r.points[0].xyz[2], pass ? 2.014f : 1.986f, 1.e-5f);
    EXPECT_EQ(r.points[0].rgb[0], pass ? 10 : 220);
  }
}

TEST(FusionV3, SharedVotesPreserveThinForegroundInBothOrders) {
  Rig r(7, 4, 7);
  r.o.max_reprojection_error_px = 3.f;
  r.o.min_consistent_views = 3;
  r.refs[0] = {2, 3, 4, 5, 6};  // Wall, with three independent high-resolution sources.
  r.refs[1] = {2, 3, 7};        // Pipe needs both shared low-resolution observations.
  for (int i : {2, 3}) r.frames[i].lens.K[0] = 20.f;
  for (int i = 0; i < 8; ++i) r.Set(i, 0.f);
  for (int y : {0, 2, 4, 6}) {
    for (int i : {0, 4, 5, 6}) r.Set(i, 2.016f, {0, 0, -1}, 2, y);
    for (int i : {1, 2, 3, 7}) r.Set(i, 2.f, {0, 0, -1}, 0, y);
  }
  auto pipe = [&] {
    return std::count_if(r.points.begin(), r.points.end(),
                         [](const Point& p) { return p.xyz[0] < .001f && p.xyz[2] < 2.001f; });
  };
  ASSERT_EQ(r.Run(), 4u);
  EXPECT_EQ(pipe(), 0);
  r.Reverse();
  ASSERT_EQ(r.Run(), 8u);
  EXPECT_EQ(pipe(), 4);

  r.o.fusion.decouple_support_dedup = true;
  r.o.fusion.dedup_cell_scale = 1.5f;
  for (bool robust : {false, true}) {
    r.o.fusion.subpixel_match = r.o.fusion.robust_3d_fusion = robust;
    ASSERT_EQ(r.Run(), 8u);
    EXPECT_EQ(pipe(), 4);
    auto first = r.points;
    r.Reverse();
    ASSERT_EQ(r.Run(), first.size());
    EXPECT_EQ(pipe(), 4);
    for (size_t i = 0; i < first.size(); ++i) {
      EXPECT_EQ(r.points[i].xyz, first[i].xyz);
      EXPECT_EQ(r.points[i].normal, first[i].normal);
      EXPECT_EQ(r.points[i].rgb, first[i].rgb);
    }
  }
}

TEST(FusionV3, DedupPrefersQualityButKeepsParallelSheetsAndCorners) {
  Rig r(11);
  for (int i : {0, 3, 6, 9}) {
    r.refs[i] = {i + 1, i + 2};
    for (int k = i; k <= i + 2; ++k) {
      if (i == 0) {
        r.frames[k].lens.t[0] = .002f;
        r.frames[k].color.setTo(cv::Scalar(10, 20, 255));
        r.maps[k].cost.setTo(.9f);
      }
      if (i == 6) r.Set(k, 2.005f);
      if (i == 9) r.Set(k, 2.f, {1.f, 0.f, 0.f});
    }
  }
  r.o.fusion.decouple_support_dedup = true;
  r.o.fusion.dedup_cell_scale = 2.f;
  for (int iter = 0; iter < 2; ++iter) {
    ASSERT_EQ(r.Run(), 3u);
    int corner = 0, rear = 0;
    for (auto& p : r.points) {
      EXPECT_EQ(p.rgb[0], 30);
      EXPECT_NEAR(p.xyz[0], 0.f, 1.e-6f);
      corner += p.normal[0] > .9f;
      rear += p.xyz[2] > 2.004f;
    }
    EXPECT_EQ(corner, 1);
    EXPECT_EQ(rear, 1);
    r.Reverse();
  }
}

TEST(FusionV3, NearbyParallelLayersStaySeparateEvenWithinTheDepthGate) {
  Rig r(2, 2, 2);
  for (int i : {1, 2}) {
    r.frames[i].lens.t[0] = .008f;
    r.frames[i].lens.t[1] = .008f;
    for (int y = 0; y < 2; ++y) {
      r.Set(i, 2.f, {0, 0, -1}, 0, y);
      r.Set(i, 2.016f, {0, 0, -1}, 1, y);
    }
  }
  r.o.fusion.subpixel_match = true;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_FLOAT_EQ(r.points[0].xyz[2], 2.f);
  EXPECT_LT(r.points[0].xyz[0], -.004f);
  // Even a very small second mode is distinct from perfectly coincident samples.
  Rig b(5);
  b.o.fusion.robust_3d_fusion = true;
  for (int i : {3, 4, 5}) b.Set(i, 2.006f);
  ASSERT_EQ(b.Run(), 1u);
  EXPECT_NEAR(b.points[0].xyz[2], 2.f, 1.e-6f);
}

TEST(FusionV3, RepeatedTinyBaselinesDoNotOutweighParallax) {
  Rig r(4, 11);
  for (int i : {1, 2, 3}) r.Set(i, 2.015f);
  r.frames[4].lens.t[0] = .2f;
  r.Set(4, 0.f);
  r.Set(4, 2.f, {0, 0, -1}, 10);
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_GT(r.points[0].xyz[2], 2.008f);
  r.o.fusion.robust_3d_fusion = true;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.f, 1.e-6f);
}

TEST(FusionV3, PartitionBoundariesAgreeWithGlobalExternalMerge) {
  Rig r(2, 300, 200);
  for (int i = 0; i < 3; ++i) {
    r.refs[i] = {(i + 1) % 3, (i + 2) % 3};
    r.maps[i].depth.setTo(2.f);
    r.maps[i].packed.setTo(cv::Scalar(0.f, 0.f, -1.f, 2.f));
    for (int y = 0; y < 200; ++y)
      for (int x = 0; x < 300; ++x)
        r.maps[i].cost.at<float>(y, x) = float((37 * x + 71 * y + 17 * i) % 257) / 512.f;
  }
  r.o.fusion.decouple_support_dedup = true;
  r.o.fusion.dedup_cell_scale = 1.45f;
  ASSERT_GT(r.Run(), 8000u);
  ASSERT_LT(r.points.size(), 30000u);
  auto first = r.points;
  EXPECT_EQ(r.scratch_bytes, 0u);
  r.Reverse();
  r.o.host_memory_budget_mb = 16;
  r.o.scratch_directory = __FILE__;  // A file cannot be used as a scratch directory.
  try {
    r.Run();
    FAIL() << "silently spilled outside scratch_directory";
  } catch (const Status& s) {
    EXPECT_EQ(s.code, Error::kIo);
  }
  r.o.scratch_directory.clear();
  ASSERT_EQ(r.Run(), first.size());
  EXPECT_GT(r.scratch_bytes, 0u);
  EXPECT_TRUE(std::equal(first.begin(), first.end(), r.points.begin(), [](auto& a, auto& b) {
    return a.xyz == b.xyz && a.normal == b.normal && a.rgb == b.rgb;
  }));
  r.o.host_memory_budget_mb = 4;
  EXPECT_THROW(r.Run(), Status);
}

TEST(FusionV3, PriorCompletionAndDecoupledRecoveryRespectMeasurements) {
  Rig r(3);
  r.AttachPriors();
  r.o.fusion.prior_completion = true;
  r.o.fusion.subpixel_match = true;
  r.o.fusion.robust_3d_fusion = true;
  r.o.fusion.decouple_support_dedup = true;
  for (auto& p : r.priors) p.depth = 2.02f;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_FLOAT_EQ(r.points[0].xyz[2], 2.f);
  for (int i = 0; i <= 3; ++i) r.Set(i, 0.f);
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.02f, 1.e-6f);
  r.Set(3, 2.3f);
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV3, DefaultsAndSharedYamlReader) {
  Options::FusionOptions f;
  EXPECT_TRUE(f.subpixel_match);
  EXPECT_FALSE(f.robust_3d_fusion || f.decouple_support_dedup);
  EXPECT_EQ(f.max_plane_dist_ratio, 0.f);
  EXPECT_EQ(f.max_plane_dist_m, 0.f);
  EXPECT_EQ(f.weak_tex_max_var, 0.f);
  EXPECT_EQ(f.dedup_cell_scale, 0.f);
  EXPECT_EQ(f.dedup_normal_deg, 35.f);
  cv::FileStorage config(
      "%YAML:1.0\n---\nfusion:\n"
      "  subpixel_match: true\n  robust_3d_fusion: 1\n  decouple_support_dedup: true\n"
      "  max_plane_dist_ratio: 0.005\n  max_plane_dist_m: 0.015\n  weak_tex_max_var: 16.0\n"
      "  dedup_cell_scale: 1.5\n  dedup_normal_deg: 28.0\n  edge_min_consistent_views: 4\n",
      cv::FileStorage::READ | cv::FileStorage::MEMORY);
  AccuracyOptions accuracy;
  io::ReadFusionConfig(config["fusion"], f, accuracy);
  EXPECT_TRUE(f.subpixel_match && f.robust_3d_fusion && f.decouple_support_dedup);
  EXPECT_FLOAT_EQ(f.max_plane_dist_ratio, .005f);
  EXPECT_FLOAT_EQ(f.max_plane_dist_m, .015f);
  EXPECT_FLOAT_EQ(f.weak_tex_max_var, 16.f);
  EXPECT_FLOAT_EQ(f.dedup_cell_scale, 1.5f);
  EXPECT_FLOAT_EQ(f.dedup_normal_deg, 28.f);
  EXPECT_EQ(f.edge_min_consistent_views, 4);
  cv::FileStorage invalid("%YAML:1.0\n---\nfusion:\n  robust_3d_fusion: 2\n",
                          cv::FileStorage::READ | cv::FileStorage::MEMORY);
  EXPECT_THROW(io::ReadFusionConfig(invalid["fusion"], f, accuracy), std::invalid_argument);
}

TEST(FusionV3, ModeZeroIgnoresAllRefinements) {
  Rig r(2);
  r.o.fusion_mode = 0;
  r.Set(1, 2.015f, {1.f, 0.f, 0.f});
  r.Set(2, 2.015f);
  ASSERT_EQ(r.Run(), 1u);
  Point expected = r.points[0];
  auto& f = r.o.fusion;
  f.subpixel_match = f.decouple_support_dedup = f.robust_3d_fusion = true;
  f.max_plane_dist_ratio = .0001f;
  f.max_plane_dist_m = .0001f;
  f.weak_tex_max_var = 8.f;
  f.dedup_cell_scale = 2.f;
  f.dedup_normal_deg = 10.f;
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_EQ(r.points[0].xyz, expected.xyz);
  EXPECT_EQ(r.points[0].normal, expected.normal);
  EXPECT_EQ(r.points[0].rgb, expected.rgb);
}

TEST(FusionV3, AllZeroExtensionPreservesWeightedOutput) {
  Rig r(2);
  r.Set(1, 2.015f);
  r.o.fusion.min_view_cos = .3f;
  ASSERT_EQ(r.Run(), 1u);
  Point expected = r.points[0];
  r.o.fusion.dedup_normal_deg = 0.f;  // Last nonzero v3 default.
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_EQ(r.points[0].xyz, expected.xyz);
  EXPECT_EQ(r.points[0].normal, expected.normal);
  EXPECT_EQ(r.points[0].rgb, expected.rgb);
  r.o.fusion.decouple_support_dedup = true;
  EXPECT_THROW(r.Run(), Status);
}

TEST(FusionV3, TangentPlaneUsesOnlyTheContainingTriangle) {
  Rig r(2, 2, 2);
  cv::Vec3f n{.6f, .3f, -1.f};
  r.Set(0, 2.f, n);
  r.o.max_reprojection_error_px = .01f;
  r.o.fusion.subpixel_match = true;
  r.o.fusion.robust_3d_fusion = true;
  r.o.fusion.max_plane_dist_ratio = .005f;
  for (int i : {1, 2}) {
    r.frames[i].lens.t[0] = r.frames[i].lens.t[1] = .005f;  // (.25,.25)
    for (int y = 0; y < 2; ++y)
      for (int x = 0; x < 2; ++x)
        r.Set(i, (2.f - .9f * .005f) / (1.f - .006f * x - .003f * y), n, x, y);
  }
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.f, 1.e-6f);
  r.Set(1, 0.f, {}, 1, 1);
  r.Set(2, 4.f, n, 1, 1);  // Neither a hole nor an isolated other layer enters the fit.
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_NEAR(r.points[0].xyz[2], 2.f, 1.e-6f);
  r.Set(2, (2.f - .9f * .005f) / .991f, n, 1, 1);
  r.Set(2, 0.f);  // The only remaining triangle excludes the target ray.
  EXPECT_EQ(r.Run(), 0u);
}

TEST(FusionV3, RecheckMayRecoverWithTheHighestConfidenceMeasurement) {
  Rig r(2);
  r.Set(1, 2.018f);
  r.Set(2, 1.982f);
  r.maps[2].cost.setTo(1.5f);
  r.frames[1].color.setTo(cv::Scalar(0, 0, 255));
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_GT(r.points[0].xyz[2], 2.005f);
  r.o.fusion.robust_3d_fusion = true;
  ASSERT_EQ(r.Run(), 1u);
  // The biased solution loses camera two. Only the reference passes both checks.
  EXPECT_FLOAT_EQ(r.points[0].xyz[2], 2.f);
  EXPECT_EQ(r.points[0].rgb[0], 30);
}

TEST(FusionV3, FinerFootprintWinsAcrossHashLevelsAndNormalCutoffIsStrict) {
  Rig r(5);
  r.refs[0] = {1, 2};
  r.refs[3] = {4, 5};
  r.o.fusion.decouple_support_dedup = true;
  for (int i : {3, 4, 5}) r.frames[i].lens.K[0] = 2000.f;  // 1 mm vs 20 mm.
  for (int pass = 0; pass < 2; ++pass) {
    for (int i : {0, 1, 2}) r.maps[i].cost.setTo(pass ? 0.f : .8f);
    for (int i : {3, 4, 5}) {
      r.maps[i].cost.setTo(pass ? .8f : 0.f);
      r.frames[i].lens.t[0] = .0005f;
    }
    ASSERT_EQ(r.Run(), 1u);
    EXPECT_NEAR(r.points[0].xyz[0], pass ? 0.f : -.0005f, 1.e-7f);
    for (int i : {3, 4, 5}) r.frames[i].lens.t[0] = .002f;
    EXPECT_EQ(r.Run(), 2u);
  }
  for (int i : {3, 4, 5}) {
    r.frames[i].lens.t[0] = 0.f;
    r.Set(i, 2.f, {.5f, 0.f, -.8660254f});
  }
  EXPECT_EQ(r.Run(), 1u);
  r.o.fusion.dedup_normal_deg = 25.f;
  EXPECT_EQ(r.Run(), 2u);
}

TEST(FusionV3, MaximumSourceCountAndMissingCostMaps) {
  Rig r(32);
  r.o.min_consistent_views = 32;
  r.o.fusion.decouple_support_dedup = true;
  r.o.fusion.robust_3d_fusion = true;
  r.o.fusion.subpixel_match = true;
  for (auto& map : r.maps) map.cost.release();
  ASSERT_EQ(r.Run(), 1u);
  EXPECT_FLOAT_EQ(r.points.front().xyz[2], 2.f);
  r.Set(32, 0.f);
  EXPECT_EQ(r.Run(), 0u);
  r.refs.front().push_back(32);
  EXPECT_THROW(r.Run(), Status);
}

TEST(FusionV3, RejectsInvalidThresholdsAndHonorsCancellation) {
  Rig r(2);
  auto& f = r.o.fusion;
  for (auto* field : {&f.max_plane_dist_ratio, &f.max_plane_dist_m, &f.weak_tex_max_var,
                      &f.dedup_cell_scale, &f.dedup_normal_deg}) {
    float original = *field;
    *field = -1.f;
    EXPECT_THROW(r.Run(), Status);
    *field = std::numeric_limits<float>::infinity();
    EXPECT_THROW(r.Run(), Status);
    *field = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(r.Run(), Status);
    *field = original;
  }
  f.dedup_normal_deg = 91;
  EXPECT_THROW(r.Run(), Status);
  f.dedup_normal_deg = 35;
  f.decouple_support_dedup = true;
  r.cancel = true;
  EXPECT_THROW(r.Run(), Status);
}
}  // namespace
}  // namespace acmmp::detail
