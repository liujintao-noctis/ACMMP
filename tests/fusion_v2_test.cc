// Standalone CPU tests. Link with acmmp, opencv_core, gtest_main, gtest and pthread.
#include <gtest/gtest.h>

#include <limits>

#include "core/reconstruction_internal.h"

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
  std::vector<Frame> frames;
  std::vector<Maps> maps;
  std::vector<PriorPixel> priors;
  Neighbors refs;
  std::vector<Point> points;
  ThreadPool pool{2};
  std::atomic<bool> cancel{false};

  explicit Rig(int sources, int width = 1)
      : frames(sources + 1), maps(sources + 1), priors(sources + 1), refs(sources + 1) {
    o.fusion_mode = 1;
    for (int i = 0; i <= sources; ++i) {
      auto& f = frames[i];
      f.lens = {{100, 0, 0, 0, 100, 0, 0, 0, 1},
                {1, 0, 0, 0, 1, 0, 0, 0, 1},
                {0, 0, 0},
                width,
                1,
                0.2f,
                10.f};
      f.color = cv::Mat(1, width, CV_8UC3, cv::Scalar(10, 20, 30));
      auto& m = maps[i];
      m.depth = cv::Mat::zeros(1, width, CV_32F);
      m.cost = cv::Mat::zeros(1, width, CV_32F);
      m.packed = cv::Mat::zeros(1, width, CV_32FC4);
      Set(i, 2.f);
      if (i) {
        refs[0].push_back(i);
        refs[i].push_back(0);  // Too few sources for reverse fusion.
      }
    }
  }
  void Set(int i, float depth, cv::Vec3f n = {0, 0, -1}, int x = 0) {
    maps[i].depth.at<float>(0, x) = depth;
    maps[i].packed.at<cv::Vec4f>(0, x) = {n[0], n[1], n[2], depth};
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
    FuseDepthMaps(frames, maps, refs, o, pool, *this, stats, cancel);
    EXPECT_EQ(stats.points, points.size());
    return points.size();
  }
};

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
}  // namespace
}  // namespace acmmp::detail
