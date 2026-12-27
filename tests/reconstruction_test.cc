#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>

#include "core/reconstruction_internal.h"
#include "io/scene_io.h"
#include "patchmatch/apd_config.h"
#include "patchmatch/depth_filter.cuh"
#include "patchmatch/refinement_math.h"
namespace acmmp {
using namespace detail;
namespace {
Scene Synthetic() {
  static std::vector<uint8_t> pixels(129 * 97);
  for (int i = 0; i < 129 * 97; ++i) pixels[i] = uint8_t((i * 71 + i / 132) % 256);
  Scene s;
  for (uint32_t i : {23, 12, 27, 51}) {
    View v;
    v.view_id = i;
    v.image = {pixels.data(), 127, 97, 129, PixelFormat::kGray8};
    v.camera = {127,
                97,
                {99, 0, 63, 0, 99, 48, 0, 0, 1},
                {1, 0, 0, .001 * i, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
                .2,
                4};
    for (uint32_t j : {23, 12, 27, 51})
      if (i != j) v.source_view_ids.push_back(j);
    s.views.push_back(v);
  }
  return s;
}
TEST(Scene, NonContiguous) {
  auto s = Synthetic();
  auto refs = ValidateScene(s, {});
  EXPECT_EQ(refs[1], (std::vector<int>{0, 2, 3}));
}
TEST(Scene, InvalidInput) {
  auto s = Synthetic();
  auto& v = s.views[0];
  v.image.stride = 1;
  EXPECT_THROW(ValidateScene(s, {}), Status);
  v.image.stride = 129;
  v.camera.intrinsic[0] = 1.e-100;
  EXPECT_THROW(ValidateScene(s, {}), Status);
  v.camera.intrinsic[0] = 99;
  v.camera.T_cw[0] = -1;
  EXPECT_THROW(ValidateScene(s, {}), Status);
  v.camera.T_cw[0] = 1;
  v.source_view_ids[0] = v.view_id;
  EXPECT_THROW(ValidateScene(s, {}), Status);
  v.source_view_ids[0] = 999;
  EXPECT_THROW(ValidateScene(s, {}), Status);
  v.source_view_ids[0] = 27;
  EXPECT_THROW(ValidateScene(s, {}), Status);
  v.source_view_ids.assign(33, 12);
  EXPECT_THROW(ValidateScene(s, {}), Status);
}
TEST(Scene, PixelCenters) {
  auto c = ScaleCamera(Synthetic().views[1].camera, 63);
  EXPECT_EQ(63u, c.width);
  EXPECT_EQ(48u, c.height);
  EXPECT_NEAR(31, c.intrinsic[2], 1e-9);
  EXPECT_NEAR(23.5, c.intrinsic[5], 1e-9);
}
TEST(Pyramid, NativeResolutionAndFourLevels) {
  auto camera = Synthetic().views.front().camera;
  camera.width = 1024;
  camera.height = 720;
  camera.intrinsic = {336, 0, 511.5, 0, 336, 359.5, 0, 0, 1};
  Options options;
  ASSERT_EQ(options.max_image_size, 0);
  auto plan = PlanImagePyramid(camera, options);
  ASSERT_EQ(plan.levels, 4);
  for (int i = 0; i < plan.levels; ++i) {
    const auto scaled = ScaleCamera(camera, plan.EdgeAt(i));
    EXPECT_EQ(scaled.width, 128u << i);
    EXPECT_EQ(scaled.height, 90u << i);
  }
  EXPECT_EQ(ScaleCamera(camera, plan.EdgeAt(3)).intrinsic, camera.intrinsic);
  options.max_image_size = 1000;
  plan = PlanImagePyramid(camera, options);
  EXPECT_EQ(plan.EdgeAt(0), 125);
  const auto capped = ScaleCamera(camera, plan.EdgeAt(3));
  EXPECT_EQ(capped.width, 1000u);
  EXPECT_EQ(capped.height, 703u);
  EXPECT_DOUBLE_EQ(capped.intrinsic[5], 351.);
}
TEST(Pyramid, CapsLevelsEvenWhenTheCoarsestEdgeExceedsTarget) {
  Camera c{};
  c.width = 2160;
  c.height = 3840;
  auto p = PlanImagePyramid(c, {});
  ASSERT_EQ(p.levels, 4);
  EXPECT_EQ(p.EdgeAt(0), 480);
  EXPECT_EQ(p.EdgeAt(3), 3840);
  c.width = 6223;
  c.height = 4148;
  p = PlanImagePyramid(c, {});
  ASSERT_EQ(p.levels, 4);
  EXPECT_EQ(p.EdgeAt(0), 777);
  EXPECT_EQ(p.EdgeAt(1), 1555);
  EXPECT_EQ(p.EdgeAt(2), 3111);
  EXPECT_EQ(p.EdgeAt(3), 6223);
  Options options;
  options.max_image_size = 4000;
  options.min_scale_size = 2;
  p = PlanImagePyramid(c, options);
  EXPECT_EQ(p.levels, 4);
  EXPECT_EQ(p.EdgeAt(0), 500);
}
TEST(Pyramid, SmallerInputsAndOptionBounds) {
  Options options;
  Reconstructor engine;
  for (int bad : {-1, 1, 65536}) {
    options.max_image_size = bad;
    EXPECT_EQ(engine.Initialize(options).code, Error::kInvalidArgument);
  }
  for (int limit : {0, 1000, 65535}) {
    options.max_image_size = limit;
    ASSERT_TRUE(bool(engine.Initialize(options)));
    Camera c{};
    c.width = 640;
    c.height = 480;
    const auto p = PlanImagePyramid(c, options);
    EXPECT_EQ(p.levels, 3);
    EXPECT_EQ(p.EdgeAt(0), 160);
    EXPECT_EQ(p.EdgeAt(3), 640);
    c.width = c.height = 200;
    const auto small = PlanImagePyramid(c, options);
    EXPECT_EQ(small.levels, 1);
    EXPECT_EQ(small.EdgeAt(3), 200);
  }
}
TEST(Dependencies, Ordered) {
  Neighbors refs = {{2, 3}, {2, 3}, {0, 3}, {0, 1}};
  PassDependencies g(refs, true);
  EXPECT_EQ(g.pending, (std::vector<int>{0, 0, 1, 2}));
  EXPECT_EQ(g.next[0], (std::vector<int>{2, 3}));
  EXPECT_EQ(PassDependencies(refs, false).pending, (std::vector<int>{0, 0, 0, 0}));
}
TEST(Cpu, ExceptionAndReuse) {
  ThreadPool pool(3);
  std::atomic<int> n{0};
  EXPECT_THROW(pool.For(30,
                        [](int i) {
                          if (i == 7) throw std::logic_error("check");
                        }),
               std::logic_error);
  pool.For(541, [&](int) { n++; });
  EXPECT_EQ(n, 541);
}
TEST(DepthMapStore, Scratch) {
  std::vector<Frame> f(2);
  f[0].gray = cv::Mat::ones(17, 13, CV_32F);
  f[1].gray = cv::Mat::ones(9, 7, CV_32F);
  Statistics stats;
  DepthMapStore m(f, std::filesystem::temp_directory_path(), stats);
  EXPECT_EQ(stats.scratch_bytes, 24u * (17 * 13 + 9 * 7));
  m.data[1].cost.setTo(1);
  m.data[1].depth.setTo(2);
  EXPECT_EQ(m.data[1].cost.at<float>(8, 6), 1.f);
}
TEST(Prior, ConstantDepth) {
  Frame f;
  auto lens = ToLens(Synthetic().views[0].camera);
  f.gray = cv::Mat::zeros(97, 127, CV_32F);
  Statistics stats;
  DepthMapStore store({f}, "", stats);
  auto& m = store.data[0];
  m.packed.setTo(cv::Scalar(0, 0, -1, 1));
  m.cost.setTo(0);
  auto p = BuildPlanarPrior(m, lens);
  EXPECT_GT(std::accumulate(p.mask.begin(), p.mask.end(), 0), 9000);
  for (size_t i = 0; i < p.mask.size(); ++i) {
    if (p.mask[i]) {
      EXPECT_FLOAT_EQ(p.planes[i * 4 + 3], 1);
    }
  }
}
struct Count : ReportingSink {
  std::vector<Point> points;
  Status OnDepth(const DepthMap&) override { return {}; }
  Status OnPoints(const Point* p, size_t n) override {
    points.insert(points.end(), p, p + n);
    return {};
  }
};
TEST(Fusion, MaskAndOrder) {
  Frame f;
  f.lens = ToLens(ScaleCamera(Synthetic().views[0].camera, 13));
  f.gray = cv::Mat::zeros(f.lens.height, 13, CV_32F);
  f.color = cv::Mat(f.gray.size(), CV_8UC3, cv::Scalar(20, 100, 25));
  std::vector<Frame> frames(4, f);
  Statistics stats;
  DepthMapStore outputs(frames, "", stats);
  for (auto& m : outputs.data) {
    m.packed.setTo(cv::Scalar(0, 0, -1, 1));
    m.depth.setTo(1);
  }
  outputs.data[3].depth.at<float>(0, 0) = 0;
  std::atomic<bool> cancel{false};
  Count result;
  ThreadPool pool(4);
  FuseDepthMaps(frames, outputs.data, ValidateScene(Synthetic(), {}), {}, pool, result, stats,
                cancel);
  ASSERT_EQ(result.points.size(), f.gray.total());
  EXPECT_EQ(result.points[0].rgb, (std::array<uint8_t, 3>{25, 100, 20}));
}
TEST(Api, LegacyViewAggregateDefaultsToNoPrior) {
  const View v{42, {}, {}, {11, 12}};
  EXPECT_EQ(v.source_view_ids, (std::vector<uint32_t>{11, 12}));
  EXPECT_FALSE(v.prior.depth || v.prior.normal || v.prior.confidence || v.prior.edge);
  EXPECT_EQ(v.prior.width, 0u);
  EXPECT_EQ(v.prior.height, 0u);
  Options options;
  EXPECT_EQ(options.fusion_mode, 0);
  EXPECT_TRUE(options.fusion.priors.empty());
  Reconstructor engine;
  EXPECT_TRUE(bool(engine.Initialize(options)));
  EXPECT_TRUE(bool(engine.Initialize(options, {})));
}

TEST(Api, AdaptiveTopK) {
  EXPECT_EQ(InitialTopK(0, 8), 8);
  EXPECT_EQ(InitialTopK(0, 5), 5);
  EXPECT_EQ(InitialTopK(4, 8), 4);
  EXPECT_EQ(InitialTopK(8, 2), 2);
  Reconstructor r;
  Options o;
  o.top_k = 0;
  ASSERT_TRUE(bool(r.Initialize(o)));
  o.top_k = -1;
  EXPECT_EQ(Error::kInvalidArgument, r.Initialize(o).code);
  o.top_k = 33;
  EXPECT_EQ(Error::kInvalidArgument, r.Initialize(o).code);
}
TEST(Api, CompactApdDefaultsAndBounds) {
  Options o;
  EXPECT_FALSE(o.use_external_prior);
  EXPECT_FALSE(o.external_prior_apd);
  EXPECT_FALSE(o.external_prior_diffuse);
  EXPECT_EQ(o.apd_taps, 25);
  EXPECT_FALSE(ProtectConverged(o));
  EXPECT_FLOAT_EQ(o.apd_plane_rel, 0.04f);
  EXPECT_FLOAT_EQ(o.apd_trigger_cost, 0.18f);
  EXPECT_FLOAT_EQ(o.apd_min_conf, 0.35f);
  Reconstructor engine;
  for (int taps : {0, 8, 10, 12, 14, 26}) {
    o.apd_taps = taps;
    EXPECT_EQ(engine.Initialize(o).code, Error::kInvalidArgument);
  }
  for (int taps : {25, 13, 9}) {
    o.apd_taps = taps;
    o.apd_num_anchors = 6;
    EXPECT_EQ(ApdAnchorLimit(o, false), taps == 25 ? 6 : 4);
    EXPECT_EQ(ApdAnchorLimit(o, true), 6);
    o.apd_num_anchors = 2;
    EXPECT_EQ(ApdAnchorLimit(o, false), 2);
    EXPECT_TRUE(bool(engine.Initialize(o)));
  }
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  for (float bad : {-0.01f, 2.01f, nan, inf}) {
    o.apd_trigger_cost = bad;
    EXPECT_EQ(engine.Initialize(o).code, Error::kInvalidArgument);
  }
  o.apd_trigger_cost = 2.f;
  for (float bad : {-0.01f, 1.01f, nan, inf}) {
    o.apd_min_conf = bad;
    EXPECT_EQ(engine.Initialize(o).code, Error::kInvalidArgument);
  }
  for (float endpoint : {0.f, 1.f}) {
    o.apd_trigger_cost = 2.f * endpoint;
    o.apd_min_conf = endpoint;
    EXPECT_TRUE(bool(engine.Initialize(o)));
  }
}

TEST(Config, ReconstructionApdYaml) {
  const auto path = std::filesystem::path(cv::tempfile(".yaml"));
  PerformanceOptions performance;
  auto load = [&](const char* fields) {
    std::ofstream(path) << "%YAML:1.0\n---\nreconstruction:\n  external_prior_apd: true\n"
                        << fields << "\noutput:\n  save_cost: true\n";
    Options o;
    io::OutputOptions output;
    AccuracyOptions accuracy;
    io::LoadPatchMatchConfig(path, o, output, performance, accuracy);
    EXPECT_TRUE(output.save_cost);
    EXPECT_TRUE(o.external_prior_apd);
    return o;
  };
  const auto legacy = load("  apd_num_anchors: 6");
  EXPECT_EQ(performance.final_patchmatch_iterations, 0);
  EXPECT_EQ(performance.final_geometric_iterations, -1);
  EXPECT_FALSE(performance.depth_metadata_only);
  EXPECT_TRUE(performance.cache_apd_references && performance.compact_protected_apd_update);
  load("  final_patchmatch_iterations: 1\n  final_geometric_iterations: 0");
  EXPECT_EQ(performance.final_patchmatch_iterations, 1);
  EXPECT_EQ(performance.final_geometric_iterations, 0);
  EXPECT_FALSE(legacy.center_cross || legacy.adaptive_propagation || legacy.spherical_refinement);
  auto extended = load(
      "  center_cross: true\n  adaptive_propagation: true\n"
      "  spherical_refinement: true");
  EXPECT_TRUE(extended.center_cross && extended.adaptive_propagation &&
              extended.spherical_refinement);
  EXPECT_EQ(legacy.apd_taps, 25);
  EXPECT_FALSE(legacy.external_prior_diffuse);
  EXPECT_FALSE(ProtectConverged(legacy));
  const auto compact = load(
      "  apd_taps: 13\n  apd_min_conf: 0.42\n  apd_trigger_cost: 0.21\n"
      "  apd_plane_rel: 0.025\n  external_prior_diffuse: true");
  EXPECT_EQ(compact.apd_taps, 13);
  EXPECT_FLOAT_EQ(compact.apd_min_conf, 0.42f);
  EXPECT_FLOAT_EQ(compact.apd_trigger_cost, 0.21f);
  EXPECT_FLOAT_EQ(compact.apd_plane_rel, 0.025f);
  EXPECT_TRUE(compact.external_prior_diffuse);
  EXPECT_TRUE(ProtectConverged(compact));
  EXPECT_FALSE(ProtectConverged(load("  apd_taps: 9\n  external_prior_protect_converged: 0")));
  auto explicit_on = load("  apd_taps: 25\n  external_prior_protect_converged: true");
  EXPECT_TRUE(ProtectConverged(explicit_on));
  io::SetPriorProtection(explicit_on, false);
  explicit_on.apd_taps = 13;
  EXPECT_FALSE(ProtectConverged(explicit_on));
  EXPECT_THROW(load("  external_prior_protect_converged: 2"), std::invalid_argument);
  EXPECT_THROW(load("  apd_taps: 9.5"), std::invalid_argument);
  EXPECT_THROW(load("  apd_trigger_cost: bad"), std::invalid_argument);
  EXPECT_THROW(load("  external_prior_diffuse: 2"), std::invalid_argument);
  std::filesystem::remove(path);
}

TEST(PatchMatch, CenterTapsShareCheckerboardParityAndRequireSparseEleven) {
  EXPECT_EQ(CrossDx(0), 0);
  EXPECT_EQ(CrossDy(0), 0);
  for (int k = 1; k < kCrossTaps; ++k) {
    EXPECT_EQ(std::abs(CrossDx(k)) + std::abs(CrossDy(k)), 2);
    EXPECT_EQ((CrossDx(k) + CrossDy(k)) & 1, 0);
    for (int j = 0; j < k; ++j) EXPECT_TRUE(CrossDx(j) != CrossDx(k) || CrossDy(j) != CrossDy(k));
  }
  Options o;
  o.center_cross = true;
  EXPECT_NO_THROW(ValidateOptions(o));
  o.radius_increment = 1;
  EXPECT_THROW(ValidateOptions(o), Status);
  o.radius_increment = 2;
  o.patch_size = 9;
  EXPECT_THROW(ValidateOptions(o), Status);
}

TEST(PatchMatch, ReliableSectorDoesNotExpand) {
  EXPECT_TRUE(NeedsExtension(0, 0));
  EXPECT_TRUE(NeedsExtension(2, 3));
  EXPECT_FALSE(NeedsExtension(1, 2));
  EXPECT_FALSE(NeedsExtension(6, 0));
}

TEST(PatchMatch, DepthSensitivityUsesPerpendicularParallax) {
  const float lateral[3] = {.4f, 0.f, 0.f};
  const float forward[3] = {0.f, 0.f, .4f};
  EXPECT_NEAR(ProjectionSensitivitySquared(0, 0, 1, lateral, 2000, 1800, 3),
              (800.f / 9) * (800.f / 9), .01f);
  EXPECT_EQ(ProjectionSensitivitySquared(0, 0, 1, forward, 2000, 1800, 3), 0.f);
  EXPECT_EQ(ProjectionSensitivitySquared(0, 0, -1, lateral, 2000, 1800, 3), 0.f);
  // Numerical derivative for a rotated, non-centered ray.
  const float t[] = {.25f, -.07f, .2f};
  auto project = [&](double z) {
    return cv::Vec2d(820 * (.2 * z + t[0]) / (.9 * z + t[2]),
                     710 * (.3 * z + t[1]) / (.9 * z + t[2]));
  };
  auto d = (project(1.801) - project(1.799)) * 500;
  EXPECT_NEAR(ProjectionSensitivitySquared(.2f, .3f, .9f, t, 820, 710, 1.8f), d.dot(d), .02);
}

TEST(PatchMatch, SphericalStepIsFiniteAndIsotropicAtPoles) {
  struct Unit {
    float x, y, z;
  };
  for (Unit n : {Unit{0, 0, 1}, Unit{0, 0, -1}, Unit{.6f, .8f, 0}, Unit{.8f, 0, -.6f}}) {
    for (float a : {0.f, .05f, -.02f}) {
      for (float phi : {0.f, 2.f, 4.f, 6.f}) {
        auto q = SphericalStep(n, a, phi);
        EXPECT_NEAR(q.x * q.x + q.y * q.y + q.z * q.z, 1.f, 1e-6f);
        EXPECT_NEAR(q.x * n.x + q.y * n.y + q.z * n.z, std::cos(a), 1e-6f);
      }
    }
  }
}

TEST(PatchMatch, ProtectsInheritedPlanesAndAllowsSmallMatchedGains) {
  Options o;
  o.external_prior_apd = true;
  for (int taps : {9, 13, 25}) {
    o.apd_taps = taps;
    EXPECT_EQ(ProtectConverged(o), taps != 25);
  }
  const float total = .01f + .2f * .7f;
  for (float cost : {.12f, total, .199f, .2f, .4f, 2.f}) {
    EXPECT_FALSE(PreferExternalSeed(false, true, true, cost, .12f));
    EXPECT_TRUE(PreferExternalSeed(true, true, true, cost, .12f));
    EXPECT_EQ(PreferExternalSeed(false, false, true, cost, .12f), cost > .12f);
    EXPECT_FALSE(PreferExternalSeed(false, false, false, cost, .12f));
  }
  EXPECT_TRUE(ImprovesDataCost(.08f, .10f));
  EXPECT_TRUE(ImprovesDataCost(.02f, .10f));
  EXPECT_FALSE(ImprovesDataCost(.099999f, .10f));
  EXPECT_FALSE(ImprovesDataCost(.11f, .10f));
}

TEST(PatchMatch, HistoryIsIndependentOfApdAndDiffusion) {
  Job job{};
  float sample = 1.f;
  job.cost = &sample;
  EXPECT_FALSE(job.HasInitialCost(true));
  job.initial = &sample;
  EXPECT_TRUE(job.HasInitialCost(true));
  EXPECT_FALSE(job.HasInitialCost(false));
  Prior prior;
  job.prior = &prior;
  EXPECT_TRUE(job.HasInitialCost(false));
  job.cost = nullptr;
  EXPECT_FALSE(job.HasInitialCost(true));
}

TEST(Prior, LevelCacheRespectsBudgetAndKeepsViewAndScaleSeparate) {
  const auto camera = Synthetic().views[0].camera;
  const auto lens = ToLens(ScaleCamera(camera, 13));
  const auto small = ToLens(ScaleCamera(camera, 7));
  const size_t n = lens.width * lens.height, m = small.width * small.height;
  const size_t bytes = LevelPriorCache::PackedBytes(n), slots = 3 * sizeof(PackedExternalPrior);
  std::vector<float> z(camera.width * camera.height, 1.f), other(z.size(), 2.f);
  PriorView a{z.data(), nullptr, nullptr, nullptr, camera.width, camera.height}, b = a;
  b.depth = other.data();
  Options o;
  EXPECT_THROW(LevelPriorCache(3, n, 3 * n, bytes - 1), Status);
  LevelPriorCache scratch(3, n, 3 * n, bytes);
  EXPECT_FLOAT_EQ(scratch.Get(0, a, lens, o).meta[2], 1.f);
  EXPECT_FLOAT_EQ(scratch.Get(1, b, lens, o).meta[2], 2.f);
  EXPECT_EQ(scratch.Bytes(), bytes);
  LevelPriorCache bounded(3, n, 3 * n, slots + 2 * bytes);
  const auto& first = bounded.Get(0, a, lens, o);
  const auto& second = bounded.Get(1, b, lens, o);
  EXPECT_NE(&first, &second);
  EXPECT_EQ(&bounded.Get(2, a, lens, o), &second);
  EXPECT_EQ(&bounded.Get(0, a, lens, o), &first);
  EXPECT_EQ(bounded.Bytes(), slots + 2 * bytes);
  LevelPriorCache full(3, n, 2 * n + m, slots + LevelPriorCache::PackedBytes(2 * n + m));
  const auto& at_scale = full.Get(0, a, small, o);
  EXPECT_EQ(at_scale.planes.size(), 4 * m);
  EXPECT_EQ(first.planes.size(), 4 * n);
  EXPECT_NE(&full.Get(1, b, lens, o), &full.Get(2, a, lens, o));
  EXPECT_EQ(full.Bytes(), slots + LevelPriorCache::PackedBytes(2 * n + m));
  EXPECT_FLOAT_EQ(full.Get(1, b, lens, o).meta[2], 2.f);
}

TEST(PatchMatch, MedianUsesOnlyOppositeColorAndInBounds) {
  constexpr int w = 13, h = 11;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      std::array<bool, w * h> seen{};
      for (int tap = 0; tap < kMedianTaps - 1; ++tap) {
        const int i = MedianNeighbor(tap, x, y, w, h);
        if (i == -1) continue;
        ASSERT_GE(i, 0);
        ASSERT_LT(i, w * h);
        EXPECT_NE((i / w + i % w) % 2, (x + y) % 2);
        EXPECT_FALSE(seen[i]);
        seen[i] = true;
      }
      if (x == 6 && y == 5) {
        EXPECT_EQ(std::count(seen.begin(), seen.end(), true), 20);
      }
    }
}

TEST(PatchMatch, MedianCannotJumpOverPriorEdges) {
  constexpr int w = 13, i = 6 * w + 6;
  struct Meta {
    float y, z;
  };
  std::vector<Meta> meta(w * w, {0, 2});
  for (int tap = 0; tap < kMedianTaps - 1; ++tap) {
    const int j = MedianNeighbor(tap, 6, 6, w, w);
    ASSERT_GE(j, 0);
    auto crosses = [&] { return MedianCrossesEdge(meta.data(), i, j, w, tap, .08f); };
    EXPECT_FALSE(crosses());
    meta[j].z = 3.f;
    EXPECT_TRUE(crosses());
    meta[j].z = 2.f;
    const int dx = j % w - 6, dy = j / w - 6;
    const int step = std::abs(dx) > std::abs(dy) ? (dx > 0 ? 1 : -1) : (dy > 0 ? w : -w);
    meta[i + step].y = 1.f;
    EXPECT_TRUE(crosses());
    meta[i + step].y = 0.f;
  }
}

TEST(PatchMatch, MedianProjectsActualPlaneAndTransfersEvidence) {
  struct Plane {
    float x, y, z, w;
  };
  constexpr int w = 13, center = 6 * w + 6, donor = center - 1;
  Lens c{};
  c.width = c.height = w;
  c.depth_min = .1f;
  c.depth_max = 5.f;
  std::vector<Plane> planes(w * w, {0, 0, -1, 2}), meta(w * w);
  std::vector<float> z(w * w, 4.f), cost(w * w, .1f);
  std::vector<unsigned> support(w * w, 7u);
  z[center] = 2.f;
  // Three nearby depths and the center form an even population. Reject the
  // far background, choose 2.02 (not an average) and intersect its tilted plane.
  z[donor] = 2.02f;
  z[center + 1] = 2.025f;
  z[center + w] = 2.03f;
  planes[donor] = {.25f, 0, -1, z[donor] * 1.0025f};
  cost[donor] = .16f;
  support[donor] = 3u;
  auto apply = [&] {
    float scratch[kMedianTaps * 2]{};
    MedianFilterPlane<2>(c, 6, 6, planes.data(), z.data(), cost.data(), support.data(), meta.data(),
                         .08f, scratch + 1, [](Plane p) { return -p.w / p.z; });
  };
  meta[center].y = 1.f;
  apply();
  EXPECT_FLOAT_EQ(z[center], 2.f);
  meta[center].y = 0.f;
  support[center] = 0;
  apply();
  EXPECT_FLOAT_EQ(z[center], 2.f);
  EXPECT_EQ(support[center], 0u);
  support[center] = 7;
  const float d = planes[donor].w;
  planes[donor].w = 4.f;  // Grazing transfer beyond the surface band.
  apply();
  EXPECT_FLOAT_EQ(z[center], 2.f);
  planes[donor].w = d;
  apply();
  EXPECT_FLOAT_EQ(z[center], d);
  EXPECT_FLOAT_EQ(planes[center].x, planes[donor].x);
  EXPECT_FLOAT_EQ(planes[center].w, d);
  EXPECT_EQ(support[center], 3u);
  EXPECT_NEAR(cost[center], .16f + (d - 2.f) / 2.f, 1e-6f);
}

TEST(Api, Errors) {
  Reconstructor r;
  Result v;
  EXPECT_EQ(Error::kNotInitialized, r.Reconstruct(Synthetic(), v).code);
  Options o;
  o.patch_size = 10;
  EXPECT_EQ(Error::kInvalidArgument, r.Initialize(o).code);
  ASSERT_TRUE(bool(r.Initialize({})));
  EXPECT_EQ(Error::kInvalidArgument, r.Reconstruct({}, v).code);
#ifndef ACMMP_HAS_CUDA
  EXPECT_EQ(Error::kNoDevice, r.Reconstruct(Synthetic(), v).code);
#endif
}

TEST(PatchMatch, CompactUpdateOnlyUsesValidatedCombinations) {
  Options o;
  o.use_external_prior = o.external_prior_apd = o.ext_protect_converged = true;
  o.apd_taps = 9;
  EXPECT_TRUE(SupportsCompactUpdate(o, 8, 6));
  o.center_cross = true;
  EXPECT_FALSE(SupportsCompactUpdate(o, 6, 1));
  o.adaptive_propagation = true;
  EXPECT_TRUE(SupportsCompactUpdate(o, 6, 1));
  EXPECT_FALSE(SupportsCompactUpdate(o, 6, 0));
  EXPECT_FALSE(SupportsCompactUpdate(o, 8, 6));
  o.spherical_refinement = true;
  EXPECT_FALSE(SupportsCompactUpdate(o, 6, 1));
  o.spherical_refinement = false;
  for (bool* field :
       {&o.use_external_prior, &o.external_prior_apd, &o.ext_protect_converged, &o.center_cross}) {
    *field = false;
    EXPECT_FALSE(SupportsCompactUpdate(o, 6, 1));
    *field = true;
  }
  for (int taps : {13, 25}) {
    o.apd_taps = taps;
    EXPECT_FALSE(SupportsCompactUpdate(o, 6, 1));
  }
}

TEST(Api, RejectsInvalidFinalIterationCounts) {
  Reconstructor engine;
  PerformanceOptions o;
  for (int value : {-1, 1001}) {
    o.final_patchmatch_iterations = value;
    EXPECT_EQ(engine.Initialize({}, o).code, Error::kInvalidArgument);
  }
  o.final_patchmatch_iterations = 0;
  for (int value : {-2, 1001}) {
    o.final_geometric_iterations = value;
    EXPECT_EQ(engine.Initialize({}, o).code, Error::kInvalidArgument);
  }
}

TEST(Api, JointPriorPenaltyIsConditionalAndChecksSuppliedMaps) {
  Reconstructor engine;
  Options options;
  AccuracyOptions accuracy;
  ASSERT_TRUE(bool(engine.Initialize(options, {}, accuracy)));
  EXPECT_FALSE(EffectiveAccuracy(options, accuracy).Enabled());
  options.fusion_mode = 1;
  const auto measured = EffectiveAccuracy(options, accuracy);
  EXPECT_FLOAT_EQ(measured.joint_prior_penalty, 0.f);
  EXPECT_TRUE(measured.adaptive_joint_score);
  EXPECT_FLOAT_EQ(measured.high_coverage_conflict_depth_ratio, .005f);
  for (float bad : {-1.f, 2.01f, std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
    accuracy.joint_prior_penalty = bad;
    EXPECT_EQ(engine.Initialize(options, {}, accuracy).code, Error::kInvalidArgument);
  }
  accuracy.joint_prior_penalty = .8f;
  ASSERT_TRUE(bool(engine.Initialize(options, {}, accuracy)));
  Result output;
  auto scene = Synthetic();
  options.fusion.priors.resize(1);
  ASSERT_TRUE(bool(engine.Initialize(options, {}, accuracy)));
  auto status = engine.Reconstruct(scene, output);
  EXPECT_EQ(status.code, Error::kInvalidArgument);
  EXPECT_EQ(status.stage, "validate");
  std::vector<float> z(127 * 97, 2.f), confidence(z.size(), 1.f);
  options.fusion.priors.assign(scene.views.size(),
                               PriorView{z.data(), nullptr, confidence.data(), nullptr, 127, 97});
  options.max_image_size = 64;
  ASSERT_TRUE(bool(engine.Initialize(options, {}, accuracy)));
  status = engine.Reconstruct(scene, output);
  EXPECT_EQ(status.code, Error::kInvalidArgument);
  EXPECT_EQ(status.view_id, scene.views[0].view_id);
  EXPECT_EQ(status.stage, "validate");
}

TEST(Api, HighCoverageCheckRequiresValidConflictSettings) {
  Reconstructor engine;
  Options o;
  o.fusion_mode = 1;
  o.fusion.joint_consistency = true;
  AccuracyOptions accuracy;
  accuracy.high_coverage_conflict_depth_ratio = .008f;
  o.fusion.visibility_conflicts = false;
  EXPECT_FLOAT_EQ(EffectiveAccuracy(o, accuracy).high_coverage_conflict_depth_ratio, 0.f);
  o.fusion.visibility_conflicts = true;
  o.fusion.visibility_all_views = false;
  EXPECT_FLOAT_EQ(EffectiveAccuracy(o, accuracy).high_coverage_conflict_depth_ratio, 0.f);
  o.fusion.visibility_all_views = true;
  EXPECT_FLOAT_EQ(EffectiveAccuracy(o, accuracy).high_coverage_conflict_depth_ratio, .008f);
  EXPECT_TRUE(bool(engine.Initialize(o, {}, accuracy)));
  for (float bad : {-1.f, o.free_space_ratio, 1.f, std::numeric_limits<float>::quiet_NaN()}) {
    accuracy.high_coverage_conflict_depth_ratio = bad;
    EXPECT_EQ(engine.Initialize(o, {}, accuracy).code, Error::kInvalidArgument);
  }
}

#ifdef ACMMP_HAS_CUDA
Options GpuTestOptions() {
  Options o;
  o.host_memory_budget_mb = 6144;
  return o;
}

TEST(Gpu, AllInitializeOverloadsUseAlignedPriorsWithoutChangingMatching) {
  auto scene = Synthetic();
  std::vector<float> z(127 * 97, 2.f), confidence(z.size(), 1.f);
  auto o = GpuTestOptions();
  o.min_consistent_views = o.fusion_mode = 1;
  o.use_external_prior = o.external_prior_apd = o.center_cross = o.adaptive_propagation = true;
  o.apd_taps = 9;
  o.fusion.joint_consistency = true;
  o.fusion.visibility_conflicts = o.fusion.visibility_all_views = true;
  o.fusion.joint_min_score = o.fusion.joint_weak_min_score = .6f;
  for (size_t i = 0; i < scene.views.size(); ++i) {
    auto& view = scene.views[i];
    view.camera.T_cw[3] = 0.;
    view.source_view_ids = {scene.views[i ^ 1].view_id};
    view.prior = {z.data(), nullptr, confidence.data(), nullptr, 127, 97};
  }
  Reconstructor engine;
  Result base, checked, reset;
  AccuracyOptions without_penalty;
  without_penalty.joint_prior_penalty = 0.f;
  ASSERT_TRUE(bool(engine.Initialize(o, {}, without_penalty)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, base)));
  ASSERT_GT(base.points.size(), 0u);
  std::vector<std::vector<float>> contradictory(base.maps.size());
  for (size_t i = 0; i < base.maps.size(); ++i) {
    auto& prior = contradictory[i];
    for (float d : base.maps[i].depth) prior.push_back(d < 3.f ? 1.1f * d : .9f * d);
    o.fusion.priors.push_back({prior.data(), nullptr, confidence.data(), nullptr, 127, 97});
  }
  AccuracyOptions accuracy;
  accuracy.joint_prior_penalty = .8f;
  accuracy.adaptive_joint_score = true;
  accuracy.high_coverage_conflict_depth_ratio = .008f;
  ASSERT_TRUE(bool(engine.Initialize(o, {}, accuracy)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, checked)));
  EXPECT_TRUE(checked.points.empty());
  ASSERT_EQ(base.maps.size(), checked.maps.size());
  for (size_t i = 0; i < base.maps.size(); ++i) {
    EXPECT_EQ(base.maps[i].depth, checked.maps[i].depth);
    EXPECT_EQ(base.maps[i].normal, checked.maps[i].normal);
    EXPECT_EQ(base.maps[i].cost, checked.maps[i].cost);
  }
  for (int args : {1, 2}) {
    ASSERT_TRUE(bool(args == 1 ? engine.Initialize(o) : engine.Initialize(o, {})));
    ASSERT_TRUE(bool(engine.Reconstruct(scene, reset)));
    EXPECT_TRUE(reset.points.empty());
    EXPECT_EQ(base.maps[0].depth, reset.maps[0].depth);
  }
  ASSERT_TRUE(bool(engine.Initialize(o, {}, without_penalty)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, reset)));
  ASSERT_EQ(base.points.size(), reset.points.size());
  for (size_t i = 0; i < base.points.size(); ++i) {
    EXPECT_EQ(base.points[i].xyz, reset.points[i].xyz);
    EXPECT_EQ(base.points[i].normal, reset.points[i].normal);
    EXPECT_EQ(base.points[i].rgb, reset.points[i].rgb);
  }
  // Isolate fusion by omitting the priors from matching. Switching from
  // explicit fusion priors to fully aligned View inputs must be equivalent.
  o.use_external_prior = false;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, base)));
  for (size_t i = 0; i < scene.views.size(); ++i) scene.views[i].prior = o.fusion.priors[i];
  o.fusion.priors.clear();
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, checked)));
  EXPECT_EQ(checked.points.size(), base.points.size());
  ASSERT_TRUE(bool(engine.Initialize(o, {}, without_penalty)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, reset)));
  EXPECT_GT(reset.points.size(), checked.points.size());
}

TEST(Gpu, CenterCrossSeesOnePixelWideLinesWithAndWithoutCompactApd) {
  constexpr int w = 127, h = 97;
  std::vector<float> depth(w * h, 2.f);
  auto scene = Synthetic();
  std::vector<uint8_t> image(w * h, 95);
  for (int i = 0; i < h; ++i) image[i * w + 63] = 135;
  for (int i = 0; i < w; ++i) image[48 * w + i] = 135;
  for (auto& v : scene.views) {
    v.image = {image.data(), w, h, w, PixelFormat::kGray8};
    v.camera.T_cw[3] = 0;
    v.prior = {depth.data(), nullptr, nullptr, nullptr, w, h};
  }
  for (bool external : {false, true}) {
    auto o = GpuTestOptions();
    o.patchmatch_iterations = 1;
    o.geometric_iterations = 0;
    o.planar_prior = false;
    o.apd_taps = 9;
    o.use_external_prior = o.external_prior_apd = external;
    o.apd_center_weight = 1.f;
    Reconstructor engine;
    for (bool cross : {false, true}) {
      o.center_cross = cross;
      Result result;
      ASSERT_TRUE(bool(engine.Initialize(o)));
      ASSERT_TRUE(bool(engine.Reconstruct(scene, result)));
      for (int i : {19 * w + 63, 48 * w + 26}) {
        EXPECT_EQ(result.maps[0].depth[i] > 0.f, cross);
        if (cross) {
          EXPECT_LT(result.maps[0].cost[i], 1.e-3f);
        }
      }
    }
  }
}

TEST(Gpu, ExtendedPropagationIsStableAcrossStreamsOnOddSizes) {
  auto scene = Synthetic();
  std::vector<float> depth(127 * 97, 2.f);
  std::vector<uint8_t> edge(depth.size(), 0);
  for (int y = 0; y < 97; ++y) edge[y * 127 + 65] = 255;
  for (auto& v : scene.views) v.prior = {depth.data(), nullptr, nullptr, edge.data(), 127, 97};
  auto o = GpuTestOptions();
  o.use_external_prior = o.external_prior_apd = o.center_cross = o.adaptive_propagation = true;
  o.spherical_refinement = true;
  o.apd_taps = 13;
  o.min_scale_size = 80;
  o.geometric_iterations = 1;
  o.gpu_streams = 1;
  Reconstructor engine;
  Result one, two;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, one)));
  o.gpu_streams = 2;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, two)));
  ASSERT_GT(one.statistics.valid_pixels, 0u);
  ASSERT_EQ(one.maps.size(), two.maps.size());
  for (size_t i = 0; i < one.maps.size(); ++i) {
    EXPECT_EQ(one.maps[i].depth, two.maps[i].depth);
    EXPECT_EQ(one.maps[i].normal, two.maps[i].normal);
    EXPECT_EQ(one.maps[i].cost, two.maps[i].cost);
  }
}

TEST(Gpu, GeometryDoesNotReseedConvergedEdgePlanes) {
  // Coincident cameras make the warp independent of plane parameters. With
  // no genuine improvement, a high NCC cost must not trigger another jitter.
  auto scene = Synthetic();
  constexpr int w = 127, h = 97;
  std::vector<float> z(w * h, 2.f);
  std::vector<uint8_t> edge(w * h, 1);
  std::vector<std::vector<uint8_t>> images(scene.views.size(), std::vector<uint8_t>(w * h));
  for (size_t k = 0; k < scene.views.size(); ++k) {
    auto& view = scene.views[k];
    view.camera.T_cw[3] = 0.;
    // Keep the zero image boundary exactly representable through backprojection.
    // Otherwise different rounding at x/y=0 can legitimately improve visibility.
    view.camera.intrinsic = {128, 0, 0, 0, 128, 0, 0, 0, 1};
    view.prior = {z.data(), nullptr, nullptr, edge.data(), w, h};
    for (int i = 0; i < w * h; ++i) {
      unsigned hash = unsigned(i + 311 * k);
      hash = (hash ^ (hash >> 7)) * 2654435761u;
      images[k][i] = uint8_t(96 + ((hash >> 16) % 64));
    }
    view.image = {images[k].data(), w, h, w, PixelFormat::kGray8};
  }
  auto o = GpuTestOptions();
  o.use_external_prior = o.external_prior_apd = true;
  o.apd_taps = 9;
  o.external_prior_cost_thresh = .12f;
  o.patchmatch_iterations = 1;
  o.geometric_iterations = 0;
  Reconstructor engine;
  Result photo, geometry;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, photo)));
  o.geometric_iterations = 2;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, geometry)));
  int checked = 0;
  const auto& a = photo.maps.front();
  const auto& b = geometry.maps.front();
  for (int i = 0; i < w * h; ++i) {
    if (!(a.depth[i] > 0.f && a.cost[i] > o.external_prior_cost_thresh)) continue;
    ASSERT_NEAR(a.depth[i], b.depth[i], 1e-4f);
    for (int k = 0; k < 3; ++k) ASSERT_NEAR(a.normal[3 * i + k], b.normal[3 * i + k], 1e-5f);
    ++checked;
  }
  EXPECT_GT(checked, w * h / 2);
}

TEST(Gpu, NonCompactPriorUsesOwnHistoryAcrossStreamsAndScales) {
  auto scene = Synthetic();
  std::vector<float> z(127 * 97, 2.f);
  for (auto& view : scene.views) view.prior = {z.data(), nullptr, nullptr, nullptr, 127, 97};
  for (bool apd : {false, true}) {
    auto o = GpuTestOptions();
    o.use_external_prior = true;
    o.min_scale_size = 80;
    o.patchmatch_iterations = 1;
    o.external_prior_cost_thresh = .12f;
    o.external_prior_apd = apd;
    Reconstructor engine;
    Result one, many;
    o.gpu_streams = 1;
    ASSERT_TRUE(bool(engine.Initialize(o)));
    ASSERT_TRUE(bool(engine.Reconstruct(scene, one)));
    io::SetPriorProtection(o, false);
    o.gpu_streams = 4;
    ASSERT_TRUE(bool(engine.Initialize(o)));
    ASSERT_TRUE(bool(engine.Reconstruct(scene, many)));
    ASSERT_EQ(one.statistics.levels.size(), 2u);
    ASSERT_EQ(one.maps.size(), many.maps.size());
    for (size_t i = 0; i < one.maps.size(); ++i) {
      EXPECT_EQ(one.maps[i].depth, many.maps[i].depth);
      EXPECT_EQ(one.maps[i].normal, many.maps[i].normal);
      EXPECT_EQ(one.maps[i].cost, many.maps[i].cost);
    }
  }
}

TEST(Gpu, ApdWithoutPriorPreservesDefaultMaps) {
  const auto scene = Synthetic();
  Reconstructor engine;
  auto o = GpuTestOptions();
  Result baseline;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, baseline)));
  o.external_prior_diffuse = o.external_prior_apd = true;
  o.apd_taps = 9;
  for (bool enable : {false, true}) {
    o.use_external_prior = enable;
    Result actual;
    ASSERT_TRUE(bool(engine.Initialize(o)));
    ASSERT_TRUE(bool(engine.Reconstruct(scene, actual)));
    ASSERT_EQ(actual.maps.size(), baseline.maps.size());
    EXPECT_EQ(actual.points.size(), baseline.points.size());
    for (size_t i = 0; i < baseline.maps.size(); ++i) {
      EXPECT_EQ(actual.maps[i].depth, baseline.maps[i].depth);
      EXPECT_EQ(actual.maps[i].normal, baseline.maps[i].normal);
      EXPECT_EQ(actual.maps[i].cost, baseline.maps[i].cost);
    }
  }
}

TEST(Gpu, LegacyApdRetainsDonorsBeyondSignedShortCoordinates) {
  // At (32768, 8) the first APD ray points right into a textured strip.
  // The center has no photometric support of its own.
  constexpr int x0 = 32768, y0 = 8, w = x0 + 64, h = 13;
  std::vector<uint8_t> gray(w * h, 128);
  std::vector<float> z(w * h, 2.f);
  for (int y = 0; y < h; ++y)
    for (int x = x0 + 14; x < w; ++x) gray[y * w + x] = uint8_t(96 + (71 * x + 13 * y) % 64);
  auto scene = Synthetic();
  for (auto& v : scene.views) {
    v.camera.width = w;
    v.camera.height = h;
    v.camera.intrinsic = {10000, 0, x0, 0, 10000, y0, 0, 0, 1};
    v.camera.T_cw[3] = 0;
    v.image = {gray.data(), w, h, w, PixelFormat::kGray8};
    v.prior = {z.data(), nullptr, nullptr, nullptr, w, h};
  }
  auto o = GpuTestOptions();
  o.use_external_prior = o.external_prior_apd = true;
  o.apd_taps = 25;
  o.apd_num_anchors = 1;
  o.min_scale_size = w;
  o.patchmatch_iterations = 1;
  o.geometric_iterations = 0;
  Reconstructor engine;
  Result result;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  auto status = engine.Reconstruct(scene, result);
  ASSERT_TRUE(bool(status)) << status.message;
  EXPECT_GT(result.maps.front().depth[y0 * w + x0], 0.f);
}

TEST(Gpu, CompactApdVerifiesDonorsAndCenter) {
  // An exactly constant center can only obtain support from the textured strip on its right.
  auto scene = Synthetic();
  constexpr int w = 127, h = 97, x0 = 56, y0 = 48;
  std::vector<uint8_t> gray(w * h, 128), edge(w * h);
  std::vector<float> z(w * h, 2.f), normal(3 * w * h), confidence(w * h, 1.f);
  for (int i = 0; i < w * h; ++i) {
    if (i % w >= 72) gray[i] = uint8_t(96 + (i * 71 + i / 131) % 64);
    normal[3 * i + 2] = -1.f;
  }
  for (auto& v : scene.views) {
    v.image = {gray.data(), w, h, w, PixelFormat::kGray8};
    v.camera.T_cw[3] = 0;
    v.prior = {z.data(), normal.data(), confidence.data(), edge.data(), w, h};
  }
  auto o = GpuTestOptions();
  o.use_external_prior = o.external_prior_apd = true;
  o.apd_plane_rel = .025f;
  o.apd_num_anchors = 6;
  o.patchmatch_iterations = 1;
  o.geometric_iterations = 0;
  Reconstructor engine;
  auto supported = [&]() {
    Result res;
    EXPECT_TRUE(bool(engine.Initialize(o)));
    const auto status = engine.Reconstruct(scene, res);
    EXPECT_TRUE(bool(status)) << status.message;
    return status && res.maps.front().depth[y0 * w + x0] > 0.f;
  };
  for (int taps : {9, 13}) {
    o.apd_taps = taps;
    EXPECT_TRUE(supported());
  }
  o.patch_size = 5;
  o.radius_increment = 1;
  EXPECT_TRUE(supported());  // Uncached gray path.
  o.patch_size = 11;
  o.radius_increment = 2;
  o.apd_trigger_cost = 2.f;
  EXPECT_FALSE(supported());
  o.apd_trigger_cost = .18f;
  o.apd_center_weight = 1.f;
  EXPECT_FALSE(supported());
  o.apd_center_weight = .25f;
  confidence[y0 * w + x0] = 0.01f;
  EXPECT_TRUE(supported());  // The confidence floor applies to donors.
  confidence[y0 * w + x0] = 1.f;
  edge[y0 * w + x0 - 2] = 255;
  EXPECT_FALSE(supported());
  edge[y0 * w + x0 - 2] = 0;
  for (int y = 0; y < h; ++y) edge[y * w + 61] = 255;
  EXPECT_FALSE(supported());
  std::fill(edge.begin(), edge.end(), 0);
  // The horizontal ray itself is clear. Only its donors' two-pixel footprints hit the edge.
  o.apd_num_anchors = 1;
  EXPECT_TRUE(supported());
  for (int x = 65; x < w; ++x) edge[(y0 + 2) * w + x] = 255;
  EXPECT_FALSE(supported());
  std::fill(edge.begin(), edge.end(), 0);
  o.apd_num_anchors = 6;
  for (int i = 0; i < w * h; ++i)
    if (i % w >= 65) confidence[i] = 0.34f;
  EXPECT_FALSE(supported());
  std::fill(confidence.begin(), confidence.end(), 1.f);
  // The center tangent plane is exact. Only the reverse test rejects the tilted donor.
  for (int i = 0; i < w * h; ++i)
    if (i % w >= 65) normal[3 * i] = 0.25f;
  EXPECT_FALSE(supported());
  o.apd_plane_rel = 0.2f;
  EXPECT_TRUE(supported());
  for (int i = 0; i < w * h; ++i)
    if (i % w >= 65) normal[3 * i] = 0.36f;
  EXPECT_FALSE(supported());
  for (int i = 0; i < w * h; ++i) normal[3 * i] = 0.f;
  // For 13 taps, naive raw moments of a constant 175 can yield variance 0.001953125.
  std::vector<uint8_t> flat(w * h, 175);
  for (size_t i = 1; i < scene.views.size(); ++i) scene.views[i].image.data = flat.data();
  EXPECT_FALSE(supported());

  // An accurate micro-textured center must keep its own NCC even when verified
  // reference anchors see an unrelated pattern in every source image.
  for (int i = 0; i < w * h; ++i) {
    if (i % w < 65)
      flat[i] = gray[i] = uint8_t(30 + (i * 5 + i / 43) % 8);
    else
      flat[i] = uint8_t(96 + (i * 23 + i / 41) % 64);
  }
  o.external_prior_low_tex_var = 120.f;
  for (int taps : {9, 13}) {
    o.apd_taps = taps;
    Result result;
    ASSERT_TRUE(bool(engine.Initialize(o)));
    ASSERT_TRUE(bool(engine.Reconstruct(scene, result)));
    EXPECT_LT(result.maps.front().cost[y0 * w + x0], 0.001f);
  }
}

TEST(Gpu, DiffusionStopsAtSinglePixelEdgeOrNormalJump) {
  // The only confident donors are on the right. Their images match at z=2. The left
  // side has independent, low-contrast noise in each view and no confident donors.
  auto scene = Synthetic();
  constexpr int w = 127, h = 97;
  std::vector<uint8_t> edge(w * h);
  std::vector<float> z(w * h, 2.f), confidence(w * h, .15f);
  std::vector<std::vector<uint8_t>> images(scene.views.size(), std::vector<uint8_t>(w * h));
  for (int i = 0; i < w * h; ++i)
    if (i % w >= 72) confidence[i] = 1.f;
  for (int k = 0; k < int(scene.views.size()); ++k) {
    auto& v = scene.views[k];
    const int shift = 4 * k;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const int u = x - shift;
        unsigned value = (u + 32 + y * 157) + (u < 68 ? 2039 * k : 0);
        value = (value ^ (value >> 7)) * 2654435761u;
        images[k][y * w + x] = uint8_t(100 + ((value >> 16) % (u < 68 ? 7 : 72)));
      }
    v.image = {images[k].data(), w, h, w, PixelFormat::kGray8};
    v.camera.T_cw[3] = 2. * shift / 99.;
    v.prior = {z.data(), nullptr, confidence.data(), edge.data(), w, h};
  }
  auto o = GpuTestOptions();
  o.use_external_prior = true;
  o.external_prior_edge_mask = false;  // Isolate the independent diffusion barrier.
  o.patchmatch_iterations = 1;
  o.geometric_iterations = 0;
  Reconstructor engine;
  auto reconstruct = [&](Result& result) {
    ASSERT_TRUE(bool(engine.Initialize(o)));
    const auto status = engine.Reconstruct(scene, result);
    ASSERT_TRUE(bool(status)) << status.message;
    ASSERT_EQ(result.maps.size(), scene.views.size());
  };
  Result base, open, blocked;
  ASSERT_NO_FATAL_FAILURE(reconstruct(base));
  o.external_prior_diffuse = true;
  ASSERT_NO_FATAL_FAILURE(reconstruct(open));
  int changed = 0, changed_depth = 0;
  for (int y = 0; y < h; ++y)
    for (int x = 24; x < 60; ++x) {
      const int i = y * w + x;
      if (base.maps[0].cost[i] != open.maps[0].cost[i]) {
        EXPECT_GT(base.maps[0].cost[i], 0.35f);
        EXPECT_GT(open.maps[0].depth[i], 0.f);
        if (base.maps[0].depth[i] != open.maps[0].depth[i]) ++changed_depth;
        ++changed;
      }
    }
  EXPECT_GT(changed, 0);
  EXPECT_GT(changed_depth, 0);
  auto check_barrier = [&] {
    o.external_prior_diffuse = false;
    ASSERT_NO_FATAL_FAILURE(reconstruct(base));
    o.external_prior_diffuse = true;
    ASSERT_NO_FATAL_FAILURE(reconstruct(blocked));
    for (int y = 0; y < h; ++y)
      for (int x = 24; x < 60; ++x) {
        const int i = y * w + x;
        ASSERT_EQ(base.maps[0].cost[i], blocked.maps[0].cost[i]);
        ASSERT_EQ(base.maps[0].depth[i], blocked.maps[0].depth[i]);
        for (int k = 0; k < 3; ++k)
          ASSERT_EQ(base.maps[0].normal[3 * i + k], blocked.maps[0].normal[3 * i + k]);
      }
  };
  for (int y = 0; y < h; ++y) edge[y * w + 65] = 255;
  ASSERT_NO_FATAL_FAILURE(check_barrier());
  std::fill(edge.begin(), edge.end(), 0);
  std::vector<float> normal(w * h * 3);
  for (int i = 0; i < w * h; ++i) {
    normal[3 * i + 2] = -1.f;
    if (i % w == 65) normal[3 * i] = 0.3f;  // atan(0.3) = 16.7 degrees.
  }
  for (auto& v : scene.views) v.prior.normal = normal.data();
  ASSERT_NO_FATAL_FAILURE(check_barrier());
}

TEST(Gpu, DiffusionOnFlatPatchesRequiresDonorAndDepthSupport) {
  auto scene = Synthetic();
  constexpr int w = 127, h = 97;
  std::vector<uint8_t> gray(w * h, 128), edges(w * h);
  std::vector<float> depth(w * h, 2.f), far(w * h, 3.5f);
  for (int i = 0; i < w * h; ++i)
    if (i % w >= 72) gray[i] = uint8_t(96 + (i * 71 + i / 131) % 64);
  for (auto& v : scene.views) {
    v.image = {gray.data(), w, h, w, PixelFormat::kGray8};
    v.camera.T_cw[3] = 0;
    v.prior = {depth.data(), nullptr, nullptr, edges.data(), w, h};
  }
  auto o = GpuTestOptions();
  o.use_external_prior = o.external_prior_diffuse = true;
  o.external_prior_edge_mask = false;
  o.apd_plane_rel = .025f;
  o.geometric_iterations = o.patchmatch_iterations = 1;
  auto count = [&] {
    Reconstructor engine;
    Result result;
    EXPECT_TRUE(bool(engine.Initialize(o)));
    auto status = engine.Reconstruct(scene, result);
    EXPECT_TRUE(bool(status)) << status.message;
    int found = 0;
    if (status)
      for (int y = 8; y < h - 8; ++y)
        for (int x = 24; x < 60; ++x)
          if (result.maps[0].depth[y * w + x] > 0.f) ++found;
    return found;
  };
  EXPECT_GT(count(), 0);
  for (int y = 0; y < h; ++y) edges[y * w + 65] = 255;
  EXPECT_EQ(count(), 0);
  // Only the reference now has a clear path. The other views' unsupported
  // positive initialization depths must not count as geometric evidence.
  std::vector<uint8_t> clear(w * h);
  scene.views[0].prior.edge = clear.data();
  EXPECT_EQ(count(), 0);
  std::fill(edges.begin(), edges.end(), 0);
  for (size_t i = 1; i < scene.views.size(); ++i) scene.views[i].prior.depth = far.data();
  EXPECT_EQ(count(), 0);
  std::fill(gray.begin(), gray.end(), 128);
  EXPECT_EQ(count(), 0);
}

TEST(Gpu, CompactApdIsStableAcrossStreams) {
  auto scene = Synthetic();
  constexpr int w = 127, h = 97;
  std::vector<float> depth(w * h, 2.f);
  for (auto& v : scene.views) v.prior = {depth.data(), nullptr, nullptr, nullptr, w, h};
  auto o = GpuTestOptions();
  o.min_scale_size = 80;
  o.apd_taps = 9;
  o.apd_num_anchors = 6;
  o.external_prior_low_tex_var = 2000.f;
  o.external_prior_apd = o.external_prior_diffuse = o.use_external_prior = true;
  o.patchmatch_iterations = 1;
  o.geometric_iterations = 1;
  Reconstructor engine;
  Result one, two;
  o.gpu_streams = 1;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, one)));
  o.gpu_streams = 2;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, two)));
  ASSERT_EQ(one.statistics.levels.size(), 2u);
  ASSERT_EQ(one.maps.size(), two.maps.size());
  EXPECT_GT(one.statistics.valid_pixels, 0u);
  for (size_t i = 0; i < one.maps.size(); ++i) {
    EXPECT_EQ(one.maps[i].depth, two.maps[i].depth);
    EXPECT_EQ(one.maps[i].normal, two.maps[i].normal);
    EXPECT_EQ(one.maps[i].cost, two.maps[i].cost);
  }
}

TEST(Gpu, CachedReferencesMatchAcrossSlotsAndPyramidLevels) {
  auto scene = Synthetic();
  constexpr int w = 127, h = 97;
  std::vector<std::vector<float>> depths(scene.views.size(), std::vector<float>(w * h));
  for (size_t i = 0; i < scene.views.size(); ++i) {
    std::fill(depths[i].begin(), depths[i].end(), 1.7f + .1f * i);
    scene.views[i].prior = {depths[i].data(), nullptr, nullptr, nullptr, w, h};
  }
  auto o = GpuTestOptions();
  PerformanceOptions performance;
  o.gpu_memory_budget_mb = 6144;
  o.min_scale_size = 80;
  o.external_prior_apd = o.use_external_prior = o.external_prior_diffuse = true;
  o.external_prior_low_tex_var = 2000.f;
  o.apd_taps = 9;
  o.apd_num_anchors = 6;
  o.gpu_streams = 1;
  performance.final_patchmatch_iterations = 1;
  performance.final_geometric_iterations = 1;
  Reconstructor engine;
  Result ref;
  ASSERT_TRUE(bool(engine.Initialize(o, performance)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, ref)));
  o.gpu_streams = 2;
  // SDK 3.0 callers compiled before automatic dispatch pass two zero bytes.
  performance.cache_apd_references = false;
  performance.compact_protected_apd_update = false;
  Result result;
  ASSERT_TRUE(bool(engine.Initialize(o, performance)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, result)));
  EXPECT_EQ(result.statistics.hardware, ref.statistics.hardware);
  EXPECT_GT(result.statistics.gpu_bytes, ref.statistics.gpu_bytes);
  EXPECT_LE(result.statistics.gpu_bytes, uint64_t(o.gpu_memory_budget_mb) << 20);
  ASSERT_EQ(result.maps.size(), ref.maps.size());
  for (size_t j = 0; j < ref.maps.size(); ++j) {
    EXPECT_EQ(result.maps[j].depth, ref.maps[j].depth);
    EXPECT_EQ(result.maps[j].normal, ref.maps[j].normal);
    EXPECT_EQ(result.maps[j].cost, ref.maps[j].cost);
  }
}

TEST(Gpu, FinestPassBudgetAndDepthMetadata) {
  auto scene = Synthetic();
  auto o = GpuTestOptions();
  PerformanceOptions performance;
  o.min_scale_size = 80;
  o.planar_prior = false;
  o.geometric_iterations = 2;
  performance.final_geometric_iterations = 1;
  performance.final_patchmatch_iterations = 1;
  Reconstructor engine;
  Result full, cloud;
  ASSERT_TRUE(bool(engine.Initialize(o, performance)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, full)));
  ASSERT_EQ(full.statistics.levels.size(), 2u);
  EXPECT_EQ(full.statistics.problems, 5 * scene.views.size());
  performance.depth_metadata_only = true;
  ASSERT_TRUE(bool(engine.Initialize(o, performance)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, cloud)));
  ASSERT_EQ(cloud.maps.size(), full.maps.size());
  for (size_t i = 0; i < cloud.maps.size(); ++i) {
    EXPECT_EQ(cloud.maps[i].view_id, full.maps[i].view_id);
    EXPECT_EQ(cloud.maps[i].camera.intrinsic, full.maps[i].camera.intrinsic);
    EXPECT_FALSE(full.maps[i].depth.empty());
    EXPECT_TRUE(cloud.maps[i].depth.empty() && cloud.maps[i].normal.empty() &&
                cloud.maps[i].cost.empty());
  }
  EXPECT_EQ(full.statistics.valid_pixels, cloud.statistics.valid_pixels);
  ASSERT_EQ(full.points.size(), cloud.points.size());
  for (size_t i = 0; i < full.points.size(); ++i) {
    EXPECT_EQ(full.points[i].xyz, cloud.points[i].xyz);
    EXPECT_EQ(full.points[i].normal, cloud.points[i].normal);
    EXPECT_EQ(full.points[i].rgb, cloud.points[i].rgb);
  }
}

TEST(Gpu, MixedNativeAndCappedSizes) {
  auto scene = Synthetic();
  std::vector<uint8_t> pixels(1801 * 99);
  for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 37 + i / 181);
  auto& wide = scene.views.front();
  wide.image = {pixels.data(), 1801, 99, 1801, PixelFormat::kGray8};
  wide.camera.width = 1801;
  wide.camera.height = 99;
  wide.camera.intrinsic[2] = 900;
  wide.camera.intrinsic[5] = 49;
  Reconstructor engine;
  auto options = GpuTestOptions();
  options.gpu_streams = 1;
  options.patchmatch_iterations = 1;
  options.geometric_iterations = 0;
  options.planar_prior = false;
  for (int cap : {0, 1000, 0}) {
    options.max_image_size = cap;
    ASSERT_TRUE(bool(engine.Initialize(options)));
    Result result;
    auto status = engine.Reconstruct(scene, result);
    ASSERT_TRUE(bool(status)) << status.message;
    ASSERT_EQ(result.statistics.levels.size(), 4u);
    // The first level reports the scene maximum, including the unchanged 127-pixel views.
    EXPECT_EQ(result.statistics.levels.front().width, cap ? 127 : 225);
    ASSERT_EQ(result.maps.size(), scene.views.size());
    EXPECT_EQ(result.maps[0].camera.width, cap ? 1000u : 1801u);
    EXPECT_EQ(result.maps[0].camera.height, cap ? 55u : 99u);
    EXPECT_EQ(result.maps[0].depth.size(), cap ? 55000u : 178299u);
    EXPECT_EQ(result.maps[1].camera.width, 127u);
    EXPECT_EQ(result.maps[1].camera.height, 97u);
  }
}
TEST(Gpu, ProfileMatchesActualFinalEdge) {
  const auto scene = Synthetic();
  Reconstructor engine;
  auto probe = GpuTestOptions();
  probe.cpu_threads = probe.gpu_streams = 1;
  probe.patchmatch_iterations = 1;
  probe.geometric_iterations = 0;
  probe.planar_prior = false;
  ASSERT_TRUE(bool(engine.Initialize(probe)));
  Result base;
  ASSERT_TRUE(bool(engine.Reconstruct(scene, base)));
  const auto profile_path = std::filesystem::path(cv::tempfile(".json"));
  {
    cv::FileStorage out(profile_path.string(), cv::FileStorage::WRITE);
    out << "profiles"
        << "["
        << "{"
        << "hardware" << base.statistics.hardware << "sources" << 3 << "edge" << 127 << "threads"
        << 1 << "streams" << 1 << "}"
        << "]";
  }
  for (int max_size : {0, 1000}) {
    auto tuned = GpuTestOptions();
    tuned.profile_path = profile_path.string();
    tuned.max_image_size = max_size;
    tuned.patchmatch_iterations = 1;
    tuned.geometric_iterations = 0;
    tuned.planar_prior = false;
    ASSERT_TRUE(bool(engine.Initialize(tuned)));
    Result result;
    const auto status = engine.Reconstruct(scene, result);
    ASSERT_TRUE(bool(status)) << status.message;
    EXPECT_TRUE(result.statistics.tuned);
    EXPECT_EQ(result.statistics.threads, 1);
    EXPECT_EQ(result.statistics.streams, 1);
  }
  std::filesystem::remove(profile_path);
}

TEST(Gpu, VersionedProfileMatchesWorkloadAndPreservesOutput) {
  const auto scene = Synthetic();
  Reconstructor engine;
  const auto profile_path = std::filesystem::path(cv::tempfile(".json"));
  for (int patch_size : {11, 5}) {
    auto o = GpuTestOptions();
    o.cpu_threads = o.gpu_streams = 1;
    o.patch_size = patch_size;
    o.patchmatch_iterations = 1;
    o.geometric_iterations = 0;
    o.planar_prior = false;
    Result original;
    ASSERT_TRUE(bool(engine.Initialize(o)));
    ASSERT_TRUE(bool(engine.Reconstruct(scene, original)));

    o.profile_path = profile_path.string();
    for (int shared_gray : {0, 1}) {
      {
        cv::FileStorage out(profile_path.string(), cv::FileStorage::WRITE);
        out << "profiles"
            << "["
            << "{"
            << "version" << 2 << "hardware" << original.statistics.hardware << "sources" << 3
            << "edge" << 127 << "threads" << 2 << "streams" << 2 << "block_width" << 32
            << "block_height" << 8 << "shared_gray" << shared_gray << "}"
            << "]";
      }
      Result tuned;
      ASSERT_TRUE(bool(engine.Initialize(o)));
      ASSERT_TRUE(bool(engine.Reconstruct(scene, tuned)));
      EXPECT_EQ(tuned.statistics.tuned, shared_gray == 0 || patch_size == 11);
      EXPECT_EQ(tuned.statistics.threads, 1);
      EXPECT_EQ(tuned.statistics.streams, 1);
      ASSERT_EQ(tuned.maps.size(), original.maps.size());
      for (size_t i = 0; i < tuned.maps.size(); ++i) {
        EXPECT_EQ(tuned.maps[i].depth, original.maps[i].depth);
        EXPECT_EQ(tuned.maps[i].normal, original.maps[i].normal);
        EXPECT_EQ(tuned.maps[i].cost, original.maps[i].cost);
      }
    }

    o.patchmatch_iterations = 2;
    Result changed;
    ASSERT_TRUE(bool(engine.Initialize(o)));
    ASSERT_TRUE(bool(engine.Reconstruct(scene, changed)));
    EXPECT_FALSE(changed.statistics.tuned);
  }
  std::filesystem::remove(profile_path);
}

TEST(Gpu, RejectsInvalidVersionedProfileEntries) {
  const auto scene = Synthetic();
  Reconstructor engine;
  auto base = GpuTestOptions();
  base.cpu_threads = base.gpu_streams = 1;
  base.patchmatch_iterations = 1;
  base.geometric_iterations = 0;
  base.planar_prior = false;
  Result baseline;
  ASSERT_TRUE(bool(engine.Initialize(base)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, baseline)));

  const auto profile_path = std::filesystem::path(cv::tempfile(".json"));
  auto run_with = [&](const std::string& json_body) {
    {
      std::ofstream out(profile_path);
      out << json_body;
    }
    Options o = base;
    o.cpu_threads = 0;
    o.gpu_streams = 0;
    o.profile_path = profile_path.string();
    Result res;
    EXPECT_TRUE(bool(engine.Initialize(o)));
    EXPECT_TRUE(bool(engine.Reconstruct(scene, res)));
    return res;
  };

  const std::string& hw = baseline.statistics.hardware;
  const auto pos = hw.find(" | profile-2 ");
  ASSERT_NE(pos, std::string::npos);
  const std::string legacy = hw.substr(0, pos);

  // Unknown v2 tile must not report tuned=true or override threads/streams.
  auto bad_tile = run_with(
      R"({"profiles":[{"version":2,"hardware":")" + hw +
      R"(","sources":3,"edge":127,"threads":1,"streams":1,"block_width":64,"block_height":4}]})");
  EXPECT_FALSE(bad_tile.statistics.tuned);

  // Missing v2 tile must not report tuned=true.
  auto missing_tile = run_with(R"({"profiles":[{"version":2,"hardware":")" + hw +
                               R"(","sources":3,"edge":127,"threads":1,"streams":1}]})");
  EXPECT_FALSE(missing_tile.statistics.tuned);

  // Invalid shared_gray value must not match.
  auto bad_shared = run_with(
      R"({"profiles":[{"version":2,"hardware":")" + hw +
      R"(","sources":3,"edge":127,"threads":1,"streams":1,"block_width":32,"block_height":8,"shared_gray":2}]})");
  EXPECT_FALSE(bad_shared.statistics.tuned);

  // Negative version must not fall through to legacy matching.
  auto bad_ver = run_with(R"({"profiles":[{"version":-1,"hardware":")" + legacy +
                          R"(","sources":3,"edge":127,"threads":1,"streams":1}]})");
  EXPECT_FALSE(bad_ver.statistics.tuned);

  // Non-integer version must not coerce to legacy version 0.
  auto string_ver = run_with(R"({"profiles":[{"version":"2","hardware":")" + legacy +
                             R"(","sources":3,"edge":127,"threads":1,"streams":1}]})");
  EXPECT_FALSE(string_ver.statistics.tuned);

  // Non-positive or missing threads/streams must be skipped instead of failing or claiming tuned.
  auto bad_threads = run_with(
      R"({"profiles":[{"version":2,"hardware":")" + hw +
      R"(","sources":3,"edge":127,"threads":-1,"streams":1,"block_width":32,"block_height":8}]})");
  EXPECT_FALSE(bad_threads.statistics.tuned);

  auto zero_streams = run_with(
      R"({"profiles":[{"version":2,"hardware":")" + hw +
      R"(","sources":3,"edge":127,"threads":1,"streams":0,"block_width":32,"block_height":8}]})");
  EXPECT_FALSE(zero_streams.statistics.tuned);

  // JSON boolean shared_gray must be accepted cleanly.
  for (const char* flag : {"false", "true"}) {
    auto ok = run_with(
        R"({"profiles":[{"version":2,"hardware":")" + hw +
        R"(","sources":3,"edge":127,"threads":1,"streams":1,"block_width":32,"block_height":8,"shared_gray":)" +
        flag + R"(}]})");
    EXPECT_TRUE(ok.statistics.tuned);
    EXPECT_EQ(ok.statistics.threads, 1);
    EXPECT_EQ(ok.statistics.streams, 1);
    ASSERT_EQ(ok.maps.size(), baseline.maps.size());
    for (size_t i = 0; i < ok.maps.size(); ++i) {
      EXPECT_EQ(ok.maps[i].depth, baseline.maps[i].depth);
      EXPECT_EQ(ok.maps[i].cost, baseline.maps[i].cost);
    }
  }
  std::filesystem::remove(profile_path);
}

TEST(Gpu, AdaptiveUsesAllSources) {
  Reconstructor r;
  Scene scene = Synthetic();
  scene.views[0].source_view_ids.pop_back();
  Result a, b;
  auto o = GpuTestOptions();
  o.top_k = 0;
  ASSERT_TRUE(bool(r.Initialize(o)));
  ASSERT_TRUE(bool(r.Reconstruct(scene, a)));
  o.top_k = 3;
  ASSERT_TRUE(bool(r.Initialize(o)));
  ASSERT_TRUE(bool(r.Reconstruct(scene, b)));
  ASSERT_EQ(a.statistics.views.size(), scene.views.size());
  for (size_t i = 0; i < scene.views.size(); ++i) {
    const auto& view = a.statistics.views[i];
    EXPECT_EQ(view.view_id, scene.views[i].view_id);
    EXPECT_EQ(view.initial_top_k, (i ? 3 : 2));
    EXPECT_EQ(view.source_count, view.initial_top_k);
    EXPECT_EQ(a.maps[i].depth, b.maps[i].depth);
    EXPECT_EQ(a.maps[i].cost, b.maps[i].cost);
  }
}
TEST(Gpu, RepeatAndCompare) {
  Reconstructor r;
  auto o = GpuTestOptions();
  o.gpu_streams = 1;
  o.cpu_threads = 1;
  o.min_scale_size = 80;
  auto scene = Synthetic();
  ASSERT_TRUE(bool(r.Initialize(o)));
  Result ref;
  auto status = r.Reconstruct(scene, ref);
  ASSERT_TRUE(bool(status)) << status.message;
  ASSERT_EQ(ref.maps.size(), 4u);
  EXPECT_GT(ref.statistics.valid_pixels, 0u);
  o.gpu_streams = 3;
  o.cpu_threads = 4;
  ASSERT_TRUE(bool(r.Initialize(o)));
  for (int k = 0; k < 10; k++) {
    Result test;
    ASSERT_TRUE(bool(r.Reconstruct(scene, test)));
    ASSERT_EQ(ref.points.size(), test.points.size());
    for (size_t i = 0; i < ref.maps.size(); ++i) {
      ASSERT_EQ(ref.maps[i].depth, test.maps[i].depth);
      ASSERT_EQ(ref.maps[i].normal, test.maps[i].normal);
      ASSERT_EQ(ref.maps[i].cost, test.maps[i].cost);
    }
  }
}
TEST(Gpu, BudgetAndCancellation) {
  Reconstructor r;
  auto o = GpuTestOptions();
  o.gpu_memory_budget_mb = 1;
  Result result;
  ASSERT_TRUE(bool(r.Initialize(o)));
  EXPECT_EQ(Error::kResource, r.Reconstruct(Synthetic(), result).code);
  struct Abort : Count {
    Reconstructor* engine;
    Status OnDepth(const DepthMap&) override {
      engine->Cancel();
      return {};
    }
  } sink;
  sink.engine = &r;
  ASSERT_TRUE(bool(r.Initialize(GpuTestOptions())));
  Statistics stats;
  EXPECT_EQ(Error::kCancelled, r.Reconstruct(Synthetic(), sink, stats).code);
}
#endif
}  // namespace
}  // namespace acmmp
#ifdef ACMMP_HAS_CUDA
namespace acmmp {
TEST(Gpu, TexturelessIsNotAValidMeasurement) {
  auto scene = Synthetic();
  std::vector<uint8_t> blank(129 * 97, 30);
  for (auto& view : scene.views) view.image.data = blank.data();
  auto o = GpuTestOptions();
  o.cpu_threads = 2;
  o.gpu_streams = 2;
  Reconstructor r;
  Result res;
  ASSERT_TRUE(bool(r.Initialize(o)));
  auto status = r.Reconstruct(scene, res);
  ASSERT_TRUE(bool(status)) << status.message;
  EXPECT_TRUE(res.points.empty());
  EXPECT_EQ(res.statistics.valid_pixels, 0u);
}
}  // namespace acmmp
#endif

namespace acmmp {
namespace {
TEST(Scene, SourceCountLimit) {
  auto v = Synthetic().views.front();
  Scene s;
  for (uint32_t i = 0; i < 33; ++i) {
    v.view_id = 2 * i;
    v.source_view_ids.clear();
    for (uint32_t j = 0; j < 33; ++j)
      if (j != i) v.source_view_ids.push_back(2 * j);
    s.views.push_back(v);
  }
  auto refs = detail::ValidateScene(s, {});
  ASSERT_EQ(refs[0].size(), 32u);
  EXPECT_EQ(refs[32][31], 31);
}
TEST(Fusion, PerPixelCandidateReset) {
  // Earlier matches cannot turn an unmatched pixel in another view into an occupied one.
  detail::Frame frame;
  frame.lens = detail::ToLens(Synthetic().views.front().camera);
  frame.lens.width = 2;
  frame.lens.height = 1;
  frame.gray = cv::Mat::zeros(1, 2, CV_32F);
  frame.color = cv::Mat::zeros(1, 2, CV_8UC3);
  std::vector<detail::Frame> frames(4, frame);
  Statistics stats;
  detail::DepthMapStore store(frames, "", stats);
  for (auto& m : store.data) {
    m.depth.setTo(1);
    m.packed.setTo(cv::Scalar(0, 0, -1, 1));
  }
  store.data[2].depth.at<float>(0, 0) = 0;
  store.data[3].depth.at<float>(0, 0) = 0;
  // A single match on column zero cannot be reused on column one.
  store.data[1].depth.at<float>(0, 1) = 0;
  Count result;
  detail::ThreadPool workers(2);
  std::atomic<bool> stop{false};
  detail::FuseDepthMaps(frames, store.data, detail::ValidateScene(Synthetic(), {}), {}, workers,
                        result, stats, stop);
  ASSERT_EQ(result.points.size(), 1u);
}
#ifdef ACMMP_HAS_CUDA
Scene TenViews() {
  auto v = Synthetic().views.front();
  Scene s;
  for (uint32_t i = 0; i < 10; ++i) {
    v.view_id = i;
    v.camera.T_cw[3] = .01 * i;
    v.source_view_ids.clear();
    for (uint32_t j = 0; j < 10; ++j)
      if (j != i) v.source_view_ids.push_back(j);
    s.views.push_back(v);
  }
  return s;
}
TEST(Gpu, AutomaticExtendedApdMatchesGeneralTileBytes) {
  auto scene = TenViews();
  constexpr int w = 127, h = 97;
  std::vector<float> depth(w * h, 2.f);
  std::vector<uint8_t> edge(w * h), gray(w * h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const int i = y * w + x;
      edge[i] = x == 76 ? 255 : 0;
      if (x > 76) depth[i] += .4f;
      gray[i] = x < 23 ? 100 : 96 + (i * 71 + y * 31) % (x < 46 ? 7 : 47);
    }
  }
  // Exercise both capacity paths in one level, including a view with no prior.
  for (auto& v : scene.views) {
    v.image = {gray.data(), w, h, w, PixelFormat::kGray8};
    if (v.view_id != 3) v.prior = {depth.data(), nullptr, nullptr, edge.data(), w, h};
    if (v.view_id != 2) v.source_view_ids.resize(v.view_id == 1 ? 4 : 8);
  }
  Options o;
  PerformanceOptions performance;
  io::OutputOptions output;
  AccuracyOptions accuracy;
  io::LoadPatchMatchConfig({}, o, output, performance, accuracy);
  o.min_scale_size = 80;
  Reconstructor engine;
  Result ref, fast;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, fast)));
  // The extended stencil requires 256 threads. A valid 128-thread profile
  // exercises the general kernel without a test-only dispatch switch.
  const auto profile = std::filesystem::path(cv::tempfile(".json"));
  {
    cv::FileStorage out(profile.string(), cv::FileStorage::WRITE);
    out << "profiles"
        << "["
        << "{"
        << "version" << 2 << "hardware" << fast.statistics.hardware << "sources" << 9 << "edge" << w
        << "threads" << 6 << "streams" << 2 << "block_width" << 16 << "block_height" << 8
        << "shared_gray" << 1 << "}"
        << "]";
  }
  o.profile_path = profile.string();
  ASSERT_TRUE(bool(engine.Initialize(o, performance)));
  auto status = engine.Reconstruct(scene, ref);
  std::filesystem::remove(profile);
  ASSERT_TRUE(bool(status)) << status.message;
  EXPECT_TRUE(ref.statistics.tuned);
  ASSERT_EQ(fast.statistics.levels.size(), 2u);
  ASSERT_EQ(fast.statistics.problems, ref.statistics.problems);
  ASSERT_GT(ref.statistics.valid_pixels, 0u);
  ASSERT_EQ(fast.maps.size(), scene.views.size());
  ASSERT_EQ(fast.maps.size(), ref.maps.size());
  auto same = [](const auto& a, const auto& b) {
    ASSERT_EQ(a.size(), b.size());
    ASSERT_FALSE(a.empty());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])), 0);
  };
  for (size_t i = 0; i < ref.maps.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(fast.maps[i].view_id, ref.maps[i].view_id);
    same(fast.maps[i].depth, ref.maps[i].depth);
    same(fast.maps[i].normal, ref.maps[i].normal);
    same(fast.maps[i].cost, ref.maps[i].cost);
  }
  ASSERT_EQ(fast.points.size(), ref.points.size());
  ASSERT_FALSE(ref.points.empty());
  for (size_t i = 0; i < ref.points.size(); ++i) {
    same(fast.points[i].xyz, ref.points[i].xyz);
    same(fast.points[i].normal, ref.points[i].normal);
    EXPECT_EQ(fast.points[i].rgb, ref.points[i].rgb);
  }
}

TEST(Gpu, ProtectedExtendedApdPartialTiles) {
  // A single column in the last SM61 tile and an odd number of rows. Keep
  // this case small enough for instrumenting every launch in both streams.
  auto scene = Synthetic();
  std::vector<float> depth(127 * 97, 2.f);
  for (auto& view : scene.views) view.prior = {depth.data(), nullptr, nullptr, nullptr, 127, 97};
  auto o = GpuTestOptions();
  o.max_image_size = 33;
  o.gpu_streams = 2;
  o.use_external_prior = o.external_prior_apd = o.external_prior_diffuse = true;
  o.external_prior_edge_mask = false;
  o.center_cross = o.adaptive_propagation = true;
  o.external_prior_low_tex_var = 2000.f;
  o.apd_num_anchors = 8;
  o.apd_taps = 9;
  o.patchmatch_iterations = o.geometric_iterations = 2;
  PerformanceOptions performance;
  performance.cache_apd_references = performance.compact_protected_apd_update = false;
  Reconstructor engine;
  ASSERT_TRUE(bool(engine.Initialize(o, performance)));
  struct Recorder : ReportingSink {
    std::vector<DepthMap> maps;
    Status OnDepth(const DepthMap& map) override {
      maps.push_back(map);
      return {};
    }
    Status OnPoints(const Point*, size_t) override { return {}; }
  } result;
  Statistics stats;
  auto status = engine.Reconstruct(scene, result, stats);
  ASSERT_TRUE(bool(status)) << status.message;
  ASSERT_EQ(result.maps.size(), scene.views.size());
  EXPECT_GT(stats.valid_pixels, 0u);
  EXPECT_EQ(result.apd.reference_cache_hits, 2 * scene.views.size());
  if (stats.hardware.find(" sm61 ") != std::string::npos) {
    EXPECT_EQ(result.apd.compact_update_launches, 4 * stats.problems);
  } else {
    EXPECT_EQ(result.apd.compact_update_launches, 0u);
  }
  for (const auto& map : result.maps) {
    EXPECT_EQ(map.camera.width, 33u);
    EXPECT_EQ(map.camera.height, 25u);
    for (float value : map.cost) ASSERT_TRUE(std::isfinite(value));
  }
}

TEST(Gpu, MoreThanEightSourcesAndNoPrior) {
  const auto s = TenViews();
  auto o = GpuTestOptions();
  o.max_image_size = 63;
  o.planar_prior = false;
  o.geometric_iterations = 0;
  o.gpu_streams = 2;
  Reconstructor r;
  ASSERT_TRUE(bool(r.Initialize(o)));
  Result result;
  auto status = r.Reconstruct(s, result);
  ASSERT_TRUE(bool(status)) << status.message;
  EXPECT_EQ(result.statistics.problems, 10u);
  EXPECT_EQ(result.maps.size(), 10u);
}
TEST(Gpu, CompactDispatchCountsOnlyEligibleJobsAndResetsBetweenRuns) {
  auto scene = TenViews();
  std::vector<float> depth(127 * 97, 2.f);
  for (auto& v : scene.views) {
    if (v.view_id != 0) v.prior = {depth.data(), nullptr, nullptr, nullptr, 127, 97};
    if (v.view_id != 1) v.source_view_ids.resize(8);
  }
  auto o = GpuTestOptions();
  o.use_external_prior = o.external_prior_apd = true;
  o.external_prior_skip_delaunay = false;
  o.center_cross = o.adaptive_propagation = true;
  o.apd_taps = 9;
  o.patchmatch_iterations = 1;
  o.geometric_iterations = 0;
  Reconstructor engine;
  Count sink;
  Statistics stats;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, sink, stats)));
  // Ten photo and ten Delaunay jobs. Only eight photo jobs qualify.
  EXPECT_EQ(stats.problems, 20u);
  EXPECT_EQ(sink.apd.compact_update_launches,
            stats.hardware.find(" sm61 ") == std::string::npos ? 0u : 16u);
  EXPECT_EQ(sink.apd.reference_cache_hits, 0u);
  o.apd_taps = 13;
  ASSERT_TRUE(bool(engine.Initialize(o)));
  ASSERT_TRUE(bool(engine.Reconstruct(scene, sink, stats)));
  EXPECT_EQ(sink.apd.compact_update_launches, 0u);
  EXPECT_EQ(sink.apd.reference_cache_hits, 0u);
}
TEST(Gpu, CompactApdMoreThanEightSources) {
  auto scene = TenViews();
  std::vector<float> depth(127 * 97, 2.f);
  for (auto& v : scene.views) v.prior = {depth.data(), nullptr, nullptr, nullptr, 127, 97};
  auto o = GpuTestOptions();
  o.use_external_prior = o.external_prior_apd = o.external_prior_diffuse = true;
  o.external_prior_low_tex_var = 2000.f;
  o.apd_num_anchors = 8;
  o.max_image_size = 63;
  o.patchmatch_iterations = 1;
  o.geometric_iterations = 0;
  for (int taps : {9, 13}) {
    o.apd_taps = taps;
    Reconstructor engine;
    Result result;
    ASSERT_TRUE(bool(engine.Initialize(o)));
    const auto status = engine.Reconstruct(scene, result);
    ASSERT_TRUE(bool(status)) << status.message;
    ASSERT_EQ(result.maps.size(), 10u);
    EXPECT_EQ(result.statistics.views.front().source_count, 9);
    EXPECT_GT(result.statistics.valid_pixels, 0u);
  }
}
TEST(Gpu, MixedDimensionsSinkFailureAndReuse) {
  auto scene = Synthetic();
  scene.views.front().camera.width = scene.views.front().image.width = 97;
  auto o = GpuTestOptions();
  o.gpu_streams = 2;
  o.cpu_threads = 3;
  o.min_scale_size = 90;
  struct Fail : Count {
    Status OnDepth(const DepthMap& map) override {
      return {Error::kIo, "consumer refused data", "test", map.view_id};
    }
  } sink;
  Reconstructor r;
  ASSERT_TRUE(bool(r.Initialize(o)));
  Statistics stats;
  auto status = r.Reconstruct(scene, sink, stats);
  EXPECT_EQ(status.code, Error::kIo);
  EXPECT_EQ(status.view_id, 23);
  Result result;
  status = r.Reconstruct(scene, result);
  ASSERT_TRUE(bool(status)) << status.message;
  EXPECT_EQ(result.maps[0].depth.size(), 97u * 97u);
}
#endif
}  // namespace
}  // namespace acmmp

#ifdef ACMMP_HAS_CUDA
namespace acmmp {
TEST(Gpu, RearFacingSourcesCannotMatchMirroredPictures) {
  constexpr int width = 95, height = 63;
  std::vector<std::vector<uint8_t>> pixels(3, std::vector<uint8_t>(width * height));
  Scene scene;
  for (unsigned i = 0; i < 3; ++i) {
    // Identical optical centers. A 180 degree yaw makes every point behind the
    // reference project to the vertically mirrored pixel in the other images.
    const double direction = i ? -1. : 1.;
    View view;
    view.view_id = i;
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        pixels[i][y * width + x] = uint8_t((x * 17 + (i ? height - 1 - y : y) * 11 + x * x) % 256);
    view.image = {pixels[i].data(), width, height, width, PixelFormat::kGray8};
    view.camera = {width,
                   height,
                   {80, 0, 47, 0, 80, 31, 0, 0, 1},
                   {direction, 0, 0, 0, 0, 1, 0, 0, 0, 0, direction, 0, 0, 0, 0, 1},
                   .5,
                   4};
    for (unsigned j = 0; j < 3; ++j)
      if (i != j) view.source_view_ids.push_back(j);
    scene.views.push_back(view);
  }
  Reconstructor r;
  auto o = GpuTestOptions();
  o.planar_prior = false;
  o.geometric_iterations = 0;
  o.gpu_streams = 1;
  ASSERT_TRUE(bool(r.Initialize(o)));
  Result res;
  const auto status = r.Reconstruct(scene, res);
  ASSERT_TRUE(bool(status)) << status.message;
  ASSERT_EQ(res.statistics.views.size(), 3u);
  EXPECT_EQ(res.statistics.views[0].valid_pixels, 0u);
  EXPECT_GT(res.statistics.views[1].valid_pixels, 0u);
}

TEST(Gpu, ExternalPriorTexturelessCompletion) {
  auto scene = Synthetic();
  const uint32_t w = scene.views.front().camera.width;
  const uint32_t h = scene.views.front().camera.height;
  std::vector<uint8_t> blank(w * h, 128);
  std::vector<float> p_depth(w * h, 2.0f);
  std::vector<float> p_normal(w * h * 3, 0.f);
  std::vector<float> p_conf(w * h, 0.95f);
  for (size_t i = 0; i < w * h; ++i) p_normal[3 * i + 2] = -1.0f;
  for (auto& view : scene.views) {
    view.image = {blank.data(), w, h, w, PixelFormat::kGray8};
    view.prior = {p_depth.data(), p_normal.data(), p_conf.data(), nullptr, w, h};
  }
  auto o = GpuTestOptions();
  o.cpu_threads = 2;
  o.gpu_streams = 2;
  o.use_external_prior = true;
  o.external_prior_completion = true;
  o.external_prior_skip_delaunay = true;
  o.fusion_mode = 1;
  o.max_normal_angle_deg = 25.f;
  Reconstructor r;
  Result res;
  ASSERT_TRUE(bool(r.Initialize(o)));
  auto status = r.Reconstruct(scene, res);
  ASSERT_TRUE(bool(status)) << status.message;
  EXPECT_GT(res.statistics.valid_pixels, 0u);
  EXPECT_GT(res.points.size(), 0u);
  // Completed textureless pixels must carry the sentinel cost (1.95f).
  ASSERT_EQ(res.maps.size(), scene.views.size());
  for (const auto& map : res.maps) {
    ASSERT_EQ(map.cost.size(), size_t(w) * h);
    EXPECT_TRUE(std::all_of(map.cost.begin(), map.cost.end(),
                            [](float c) { return std::abs(c - 1.95f) < 1e-3f; }));
  }
}
}  // namespace acmmp
#endif

namespace acmmp {
namespace {
TEST(Fusion, WeightedModeAveragesAndRejectsBadNormals) {
  detail::Frame frame;
  frame.lens = detail::ToLens(Synthetic().views.front().camera);
  frame.lens.width = 2;
  frame.lens.height = 1;
  frame.gray = cv::Mat::zeros(1, 2, CV_32F);
  frame.color = cv::Mat(1, 2, CV_8UC3, cv::Scalar(100, 100, 100));
  std::vector<detail::Frame> frames(4, frame);
  Statistics stats;
  detail::DepthMapStore store(frames, "", stats);
  for (auto& m : store.data) {
    m.depth.setTo(2.0f);
    m.packed.setTo(cv::Scalar(0, 0, -1, 2.0f));
    m.cost.setTo(0.1f);
  }
  // Slightly perturb view 1 depth within 1% so weighted mode averages rather than copies ref.
  store.data[1].depth.at<float>(0, 0) = 2.012f;
  store.data[1].packed.at<cv::Vec4f>(0, 0)[3] = 2.012f;
  // Flip normal on column 1 in views 2 and 3 so only 1 consistent normal neighbor remains (< 2).
  store.data[2].packed.at<cv::Vec4f>(0, 1) = {0, 0, 1, 2.0f};
  store.data[3].packed.at<cv::Vec4f>(0, 1) = {0, 0, 1, 2.0f};
  Count result;
  detail::ThreadPool workers(2);
  std::atomic<bool> stop{false};
  Options o;
  o.fusion_mode = 1;
  o.max_normal_angle_deg = 25.f;
  o.min_free_space_violations = 0;
  detail::FuseDepthMaps(frames, store.data, detail::ValidateScene(Synthetic(), o), o, workers,
                        result, stats, stop);
  ASSERT_EQ(result.points.size(), 1u);
  EXPECT_GT(result.points[0].xyz[2], 2.0005f);
  EXPECT_LT(result.points[0].xyz[2], 2.012f);
}

TEST(PlanarPrior, EdgeAwareRejectsCrossBoundaryTriangles) {
  detail::Lens lens = detail::ToLens(Synthetic().views.front().camera);
  lens.width = 40;
  lens.height = 40;
  lens.depth_min = 0.5f;
  lens.depth_max = 10.f;
  detail::Maps maps;
  maps.packed = cv::Mat(40, 40, CV_32FC4, cv::Scalar(0, 0, -1, 2.0f));
  maps.cost = cv::Mat(40, 40, CV_32F, cv::Scalar(0.5f));
  cv::Mat gray(40, 40, CV_32F, cv::Scalar(50.f));
  // Three low-cost anchors forming a triangle spanning a sharp intensity & normal/depth jump.
  maps.cost.at<float>(5, 5) = 0.01f;
  maps.cost.at<float>(5, 30) = 0.01f;
  maps.cost.at<float>(30, 5) = 0.01f;
  // Make vertex (5, 30) jump to far depth & rotated normal, with a bright region on the right.
  maps.packed.at<cv::Vec4f>(5, 30) = {0.9f, 0.f, -0.435f, 5.0f};
  gray.colRange(20, 40).setTo(200.f);
  Options off;
  off.edge_aware_planar_prior = false;
  Options on;
  on.edge_aware_planar_prior = true;
  auto p_old = detail::BuildPlanarPrior(maps, lens, nullptr, &gray, &off);
  auto p_new = detail::BuildPlanarPrior(maps, lens, nullptr, &gray, &on);
  int c_old = 0, c_new = 0;
  for (auto v : p_old.mask) c_old += v != 0;
  for (auto v : p_new.mask) c_new += v != 0;
  EXPECT_GT(c_old, 0);
  EXPECT_EQ(c_new, 0);
}
}  // namespace
}  // namespace acmmp
