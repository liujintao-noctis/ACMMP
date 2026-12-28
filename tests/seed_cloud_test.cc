#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>

#include "io/seed_bundle.h"

namespace acmmp::seed {
namespace {

struct Output {
  fs::path path = cv::tempfile(".ply");
  ~Output() {
    std::error_code error;
    fs::remove(path, error);
  }
};

TEST(SeedPly, ExactLittleEndianRecordAndExclusiveCreation) {
  Output file;
  SeedPoint point{{{1.f, 2.f, 3.f}, {0.f, 0.f, -1.f}, {16, 64, 255}}, .125f, 1, 513, .75f};
  WriteSeedPly(file.path, {point});
  EXPECT_THROW(WriteSeedPly(file.path, {}), std::runtime_error);
  std::ifstream in(file.path, std::ios::binary);
  std::string line, header;
  while (std::getline(in, line)) {
    header += line + "\n";
    if (line == "end_header") break;
  }
  EXPECT_EQ(header,
            "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
            "property float x\nproperty float y\nproperty float z\nproperty float nx\n"
            "property float ny\nproperty float nz\nproperty uchar red\n"
            "property uchar green\nproperty uchar blue\nproperty float scale_t\n"
            "property uchar flat_flag\nproperty ushort support_views\n"
            "property float confidence\nend_header\n");
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), {});
  const std::vector<uint8_t> expected = {0,   0, 128, 63, 0,  0, 0, 64, 0, 0,   64,  64, 0,
                                         0,   0, 0,   0,  0,  0, 0, 0,  0, 128, 191, 16, 64,
                                         255, 0, 0,   0,  62, 1, 1, 2,  0, 0,   64,  63};
  EXPECT_EQ(bytes, expected);
}

TEST(SeedPly, RejectsMalformedGeometry) {
  SeedPoint good{{{0, 0, 1}, {0, 0, -1}, {0, 1, 2}}, .02f, 1, 3, .9f};
  for (int i = 0; i < 6; ++i) {
    Output file;
    auto p = good;
    if (!i) p.point.xyz[0] = std::numeric_limits<float>::infinity();
    if (i == 1) p.point.normal[2] = -.8f;
    if (i == 2) p.scale_t = 0;
    if (i == 3) p.flat_flag = 2;
    if (i == 4) p.support_views = 1;
    if (i == 5) p.confidence = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(WriteSeedPly(file.path, {p}), std::invalid_argument);
  }
}

TEST(SeedCloud, ChannelMedianRoundsTiesToEven) {
  std::vector<cv::Vec3b> samples = {{2, 5, 2}, {3, 6, 1}, {100, 0, 255}, {0, 100, 0}};
  EXPECT_EQ(MedianRgb(samples), (std::array<uint8_t, 3>{2, 6, 2}));
  samples.clear();
  EXPECT_THROW(MedianRgb(samples), std::invalid_argument);
}

std::vector<Point> Plane() {
  std::vector<Point> points;
  for (int y = -64; y <= 64; ++y)
    for (int x = -64; x <= 64; ++x) {
      const float side = x > 30 ? (y % 2 == 0 ? .32f : -.32f) : 0;
      points.push_back(
          {{x * .026f, y * .026f, 3.f}, {side, 0, -std::sqrt(1 - side * side)}, {0, 0, 0}});
    }
  return points;
}

SeedMap Map(int i, float z = 3.f) {
  Camera c;
  c.width = c.height = 160;
  c.intrinsic = {100, 0, 79.5, 0, 100, 79.5, 0, 0, 1};
  c.T_cw = {1, 0, 0, .1 * i, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  cv::Mat normal(160, 160, i == 1 ? CV_32FC4 : CV_32FC3, cv::Scalar(0, 0, -1, z));
  return {c, cv::Mat(160, 160, CV_32FC1, cv::Scalar(z)), normal,
          cv::Mat(160, 160, CV_8UC3, cv::Scalar(10 + i, 40 + i, 120 + i))};
}

TEST(SeedCloud, RechecksCentroidsTracksColorsAndTangentSpacing) {
  detail::ThreadPool pool(3);
  std::vector<SeedMap> maps = {Map(0), Map(1), Map(2), Map(3, 2.f)};
  auto points = Plane();
  points.push_back({{1, 1, 10}, {0, 0, -1}, {}});
  points.push_back({{1, 1, 3}, {0, 0, 0}, {}});
  std::vector<Landmark> candidates = {{{{0, 0, 3.25f}, {0, 0, -1}, {1, 2, 3}}, 3},
                                      {{{0, 0, 3.25f}, {0, 0, -1}, {1, 2, 3}}, 2},
                                      {{{0, 0, 3.f}, {0, 0, -1}, {1, 2, 3}}, 3}};
  auto result = BuildSeedCloud(points, maps, candidates, 3, pool);
  EXPECT_EQ(result.raw, points.size());
  ASSERT_GE(result.seeds.size(), 10000u);
  EXPECT_LT(result.seeds.size(), points.size());
  ASSERT_EQ(result.fallback.size(), 1u);
  EXPECT_FLOAT_EQ(result.fallback[0].point.xyz[2], 3.25f);
  EXPECT_FLOAT_EQ(result.fallback[0].scale_t, 2.5f * kDetailVoxel);
  size_t stride = (result.seeds.size() + 7) / 8;
  ASSERT_EQ(result.support.size(), 4 * stride);
  size_t flat = 0;
  for (size_t i = 0; i < result.seeds.size(); ++i) {
    const auto& p = result.seeds[i];
    flat += p.flat_flag;
    ASSERT_EQ(p.support_views, 3);
    ASSERT_EQ(p.point.rgb, (std::array<uint8_t, 3>{121, 41, 11}));
    ASSERT_FLOAT_EQ(p.point.xyz[2], 3.f);
    ASSERT_NEAR(cv::norm(cv::Vec3f(p.point.normal.data())), 1., 1.e-6);
    ASSERT_TRUE(p.confidence >= 0 && p.confidence <= 1);
    const float edge = p.flat_flag ? kFlatVoxel : kDetailVoxel;
    ASSERT_GE(p.scale_t, .5f * edge);
    ASSERT_LE(p.scale_t, 2.5f * edge);
    if (std::abs(p.point.xyz[0]) < .2f && std::abs(p.point.xyz[1]) < .2f) {
      ASSERT_EQ(p.flat_flag, 1);
      ASSERT_NEAR(p.scale_t, .026f * .85f, 1.e-6);
    }
    for (size_t v = 0; v < maps.size(); ++v)
      ASSERT_EQ(bool(result.support[v * stride + i / 8] & (128 >> (i % 8))), v < 3);
  }
  EXPECT_GT(flat, result.seeds.size() / 2);
  EXPECT_LT(flat, result.seeds.size() * 9 / 10);
}

TEST(SeedCloud, RejectsInsufficientSupportAndWrongMapShape) {
  detail::ThreadPool pool(2);
  std::vector<SeedMap> maps = {Map(0), Map(1), Map(2, 2.f)};
  EXPECT_THROW(BuildSeedCloud(Plane(), maps, {}, 3, pool), std::invalid_argument);
  maps[2].depth = cv::Mat(5, 5, CV_32FC1);
  EXPECT_THROW(BuildSeedCloud(Plane(), maps, {}, 2, pool), std::invalid_argument);
}

TEST(SeedCloud, RepeatableAcrossWorkerCounts) {
  detail::ThreadPool serial(1), parallel(3);
  std::vector<SeedMap> maps = {Map(0), Map(1)};
  const auto a = BuildSeedCloud(Plane(), maps, {}, 2, serial);
  const auto b = BuildSeedCloud(Plane(), maps, {}, 2, parallel);
  EXPECT_EQ(a.support, b.support);
  Output first, second;
  WriteSeedPly(first.path, a.seeds);
  WriteSeedPly(second.path, b.seeds);
  EXPECT_EQ(FileDigest(first.path), FileDigest(second.path));
}
}  // namespace
}  // namespace acmmp::seed
