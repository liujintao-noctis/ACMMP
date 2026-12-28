#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <random>
#include <stdexcept>
#include <string>

#include "io/diagnostics.h"
#include "io/scene_io.h"
#include "post/cloud_clean_mls.h"
#include "post/depth_planar_refine.h"

namespace acmmp::post {
namespace {
namespace fs = std::filesystem;

std::vector<Point> NoisyWall(int size = 80) {
  std::mt19937 rng(1337);
  std::normal_distribution<float> noise(0.f, .0025f);
  std::vector<Point> points;
  for (int y = 0; y < size; ++y)
    for (int x = 0; x < size; ++x)
      points.push_back(
          {{.01f * x, .01f * y, noise(rng)}, {0, 0, 1}, {uint8_t(x), uint8_t(y), 129}});
  return points;
}

double Thickness(const std::vector<Point>& points) {
  double sum = 0;
  for (const auto& p : points) sum += p.xyz[2] * p.xyz[2];
  return std::sqrt(sum / points.size());
}

TEST(CloudClean, NormalProjectionThinsWallWithoutTangentialDrift) {
  auto points = NoisyWall(), original = points;
  auto s = CleanCloud(points);
  RecordProperty("input_rms", std::to_string(Thickness(original)));
  RecordProperty("output_rms", std::to_string(Thickness(points)));
  EXPECT_GT(s.output, original.size() * .99);
  EXPECT_GT(s.moved, points.size() * .95);
  EXPECT_LT(Thickness(points), .6 * Thickness(original));
  for (const auto& p : points) {
    const auto& source = original[p.rgb[1] * 80 + p.rgb[0]];
    ASSERT_EQ(p.xyz[0], source.xyz[0]);
    ASSERT_EQ(p.xyz[1], source.xyz[1]);
    ASSERT_EQ(p.rgb, source.rgb);
    ASSERT_EQ(p.normal, source.normal);
  }
}

TEST(CloudClean, RightAngleCreaseIsFixed) {
  std::vector<Point> points;
  for (int y = 0; y < 80; ++y) {
    for (int x = 0; x < 40; ++x) {
      float offset = x == 0 ? .002f : 0.f;
      points.push_back({{x * .01f, y * .01f, offset}, {0, 0, 1}, {1, 2, uint8_t(x)}});
      points.push_back({{0, y * .01f, (x + 1) * .01f}, {1, 0, 0}, {3, 4, uint8_t(x)}});
    }
  }
  CloudCleanOptions options;
  options.mls_iters = 2;
  CleanCloud(points, options);
  int seam = 0;
  for (const auto& p : points) {
    if (p.rgb[2] != 0) continue;
    ++seam;
    if (p.rgb[0] == 1) {
      EXPECT_FLOAT_EQ(p.xyz[0], 0);
      EXPECT_FLOAT_EQ(p.xyz[2], .002f);
    } else {
      EXPECT_FLOAT_EQ(p.xyz[0], 0);
      EXPECT_FLOAT_EQ(p.xyz[2], .01f);
    }
  }
  EXPECT_EQ(seam, 160);
}

TEST(CloudClean, SeparateParallelSheetsRemainSeparate) {
  std::vector<Point> points;
  for (int z = 0; z < 2; ++z)
    for (int i = 0; i < 40 * 40; ++i)
      points.push_back(
          {{.01f * (i % 40), .01f * (i / 40), .025f * z}, {0, 0, 1}, {0, 0, uint8_t(z)}});
  auto stats = CleanCloud(points);
  EXPECT_EQ(stats.output, stats.input);
  for (const auto& p : points) {
    if (p.xyz[0] < .04f || p.xyz[1] < .04f || p.xyz[0] > .35f || p.xyz[1] > .35f) continue;
    ASSERT_FLOAT_EQ(p.xyz[2], .025f * p.rgb[2]);
  }
}

TEST(CloudClean, RejectsIsolatedSamplesBadNormalsAndFloatingIsland) {
  auto points = NoisyWall();
  points[3205].normal = {1, 0, 0};
  for (auto p : NoisyWall(8)) {
    p.xyz[2] += 2.f;
    points.push_back(p);
  }
  points.push_back({{10.f, 10.f, 10.f}, {0, 0, 1}, {17, 29, 31}});
  auto s = CleanCloud(points);
  EXPECT_GE(s.removed_radius, 1u);
  EXPECT_GE(s.removed_normal, 1u);
  EXPECT_GE(s.removed_cluster, 60u);
  EXPECT_EQ(s.input, s.output + s.removed_normal + s.removed_cluster + s.removed_radius +
                         s.removed_statistical);
  for (const auto& p : points) {
    ASSERT_LT(std::abs(p.xyz[2]), .05);
    ASSERT_EQ(p.normal[2], 1.f);
  }
}

TEST(CloudClean, ScalingAndThreadCountPreserveSelection) {
  auto a = NoisyWall(), b = a;
  for (auto& p : b)
    for (float& v : p.xyz) v *= 32.f;
  CloudCleanOptions o;
  o.threads = 1;
  auto s = CleanCloud(a, o);
  o.threads = 4;
  auto t = CleanCloud(b, o);
  EXPECT_FLOAT_EQ(s.median_spacing * 32.f, t.median_spacing);
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    ASSERT_EQ(a[i].rgb, b[i].rgb);
    for (int k = 0; k < 3; ++k) ASSERT_NEAR(a[i].xyz[k] * 32.f, b[i].xyz[k], 1.e-6);
  }
}

TEST(CloudClean, RejectsUnrepresentableNeighborhoodWeights) {
  auto points = NoisyWall(5);
  for (auto& p : points)
    for (auto& v : p.xyz) v *= 1.e-19f;
  CloudCleanOptions o;
  o.min_cluster = 0;
  EXPECT_THROW(CleanCloud(points, o), std::invalid_argument);
}

TEST(CloudClean, MedianOfEightMatchesBruteForce) {
  auto points = NoisyWall(17);
  std::vector<float> medians;
  for (const auto& p : points) {
    std::vector<float> distances;
    for (const auto& q : points) {
      if (&p == &q) continue;
      float d2 = 0;
      for (int k = 0; k < 3; ++k) {
        float d = p.xyz[k] - q.xyz[k];
        d2 += d * d;
      }
      distances.push_back(std::sqrt(d2));
    }
    std::sort(distances.begin(), distances.end());
    medians.push_back(.5f * (distances[3] + distances[4]));
  }
  std::sort(medians.begin(), medians.end());
  auto stats = CleanCloud(points);
  EXPECT_FLOAT_EQ(stats.median_spacing, medians[medians.size() / 2]);
}

TEST(CloudClean, PartitionedIndexKeepsTheEntireRegularGrid) {
  std::vector<Point> points;
  for (int i = 0; i < 257 * 257; ++i)
    points.push_back({{float(i % 257), float(i / 257), 0}, {0, 0, 1}, {0, 0, 0}});
  auto stats = CleanCloud(points);
  EXPECT_EQ(stats.output, stats.input);
  EXPECT_EQ(stats.moved, 0u);
  EXPECT_FLOAT_EQ(stats.median_spacing, .5f * (1.f + std::sqrt(2.f)));
}

TEST(CloudClean, ProjectionCountDoesNotChangeCleaningDecisions) {
  auto a = NoisyWall(), b = a;
  for (int i = 0; i < 6400; i += 97) a[i].normal = b[i].normal = {0, 1, 0};
  CloudCleanOptions o;
  o.mls_iters = 0;
  auto s = CleanCloud(a, o);
  o.mls_iters = 2;
  auto t = CleanCloud(b, o);
  EXPECT_EQ(s.moved, 0u);
  EXPECT_EQ(s.removed_normal, t.removed_normal);
  EXPECT_GT(t.moved, 5000u);
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) ASSERT_EQ(a[i].rgb, b[i].rgb);
}

TEST(CloudClean, SparseSurfaceSurvivesBesideDenseWall) {
  auto wall = NoisyWall();
  for (auto p : NoisyWall(26)) {
    p.xyz[0] *= 7;
    p.xyz[1] *= 7;
    p.xyz[2] += 3;
    wall.push_back(p);
  }
  CleanCloud(wall);
  auto sparse =
      std::count_if(wall.begin(), wall.end(), [](const Point& p) { return p.xyz[2] > 2; });
  EXPECT_GE(sparse, 26 * 26 * .98);
}

DepthMap FlatMap(int w, int h) {
  DepthMap map;
  map.view_id = 17;
  map.camera.width = w;
  map.camera.height = h;
  map.camera.intrinsic = {100., 0, .5 * (w - 1), 0, 100., .5 * (h - 1), 0, 0, 1};
  map.camera.T_cw = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  map.depth.assign(w * h, 2.f);
  map.normal.assign(w * h * 3, 0.f);
  for (int i = 0; i < w * h; ++i) map.normal[i * 3 + 2] = -1.f;
  return map;
}

TEST(DepthRefine, HighCostWallPulledToLowCostBorder) {
  constexpr int size = 101;
  auto map = FlatMap(size, size);
  map.cost.assign(size * size, 0);
  for (int y = 8; y < size - 8; ++y) {
    for (int x = 8; x < size - 8; ++x) {
      float u = (x - 50) / 42.f, v = (y - 50) / 42.f;
      map.depth[y * size + x] += .024f * (1 - u * u) * (1 - v * v);
      map.cost[y * size + x] = 1.f;
    }
  }
  auto smooth = map;
  DepthRefineOptions o;
  o.plane_alpha = 0;
  RefineDepth(smooth, {}, {}, o);
  auto s = RefineDepth(map, {}, {});
  EXPECT_EQ(s.accepted, 1u);
  EXPECT_GT(s.pulled, 6000u);
  EXPECT_FLOAT_EQ(map.depth[0], 2.f);
  const int center = 50 * size + 50;
  RecordProperty("bilateral_center_error", std::to_string(smooth.depth[center] - 2.f));
  RecordProperty("refined_center_error", std::to_string(map.depth[center] - 2.f));
  EXPECT_GT(smooth.depth[center], 2.023f);
  EXPECT_NEAR(map.depth[center], 2.f + .45f * .024f, .0002f);
  EXPECT_FLOAT_EQ(map.normal[3 * center + 2], -1.f);
}

TEST(DepthRefine, UsesNeighborConfidenceWithoutRewritingCosts) {
  auto map = FlatMap(3, 1);
  map.depth = {2.04f, 2.f, 1.96f};
  map.cost = {0.f, 0.f, .35f};
  const auto original = map.cost;
  DepthRefineOptions o;
  o.bilateral_iters = 1;
  o.plane_alpha = 0;
  RefineDepth(map, {}, {}, o);
  float near = std::exp(-.5f), far = std::exp(-1.5f);
  EXPECT_NEAR(map.depth[1], 2.f + .04f * (near - far) / (1.f + near + far), 1.e-6);
  EXPECT_EQ(map.cost, original);
}

TEST(DepthRefine, RejectsNonplanarConnectedSurfaceAndInvalidInput) {
  auto map = FlatMap(100, 100);
  for (int i = 0; i < 10000; ++i) map.depth[i] += .12f * std::sin((i % 100) * .25f);
  auto original = map.depth;
  DepthRefineOptions o;
  o.bilateral_iters = 0;
  auto stats = RefineDepth(map, {}, {}, o);
  EXPECT_EQ(stats.regions, 1u);
  EXPECT_EQ(stats.accepted, 0u);
  EXPECT_EQ(map.depth, original);
  map.depth[750] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(RefineDepth(map, {}, {}, o), std::runtime_error);
}

TEST(DepthRefine, RejectsOverflowingPaddedGridAndSingularFloatRays) {
  auto map = FlatMap(2, 2);
  map.camera.width = map.camera.height = UINT32_MAX - 1;
  EXPECT_THROW(RefineDepth(map, {}, {}), std::invalid_argument);
  map = FlatMap(2, 2);
  map.camera.intrinsic[0] = 1.e-100;
  EXPECT_THROW(RefineDepth(map, {}, {}), std::invalid_argument);
}

TEST(DepthRefine, WorldNormalsAndSlantedPlaneUseCameraCoordinates) {
  constexpr int w = 31, h = 21;
  auto map = FlatMap(w, h);
  // R_cw rotates world +X to camera -Z, world +Z to camera +X.
  map.camera.T_cw = {0, 0, 1, 5, 0, 1, 0, -3, -1, 0, 0, 2, 0, 0, 0, 1};
  for (int i = 0; i < w * h; ++i) {
    map.normal[3 * i] = .8f;
    map.normal[3 * i + 2] = .6f;
    map.depth[i] = 1.6f / (.8f - .6f * (i % w - 15) * .01f);
  }
  auto original = map;
  RefineDepth(map, {}, {});
  for (int i = 0; i < w * h; ++i) {
    ASSERT_NEAR(map.depth[i], original.depth[i], 1.e-6);
    ASSERT_NEAR(map.normal[3 * i], .8f, 1.e-6);
    ASSERT_NEAR(map.normal[3 * i + 2], .6f, 1.e-6);
  }
}

TEST(DepthRefine, StrictEdgeDepthAndInvalidPixelBarriers) {
  constexpr int w = 60, h = 40;
  auto map = FlatMap(w, h);
  cv::Mat mask = cv::Mat::zeros(h, w, CV_8U);
  mask.col(17).setTo(255);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      if (x >= 17) map.depth[y * w + x] = x == 17 ? 2.01f : 2.025f;
      if (x >= 39) map.depth[y * w + x] = 2.2f;
    }
  map.depth[421] = 0;
  auto original = map;
  DepthRefineOptions o;
  o.bilateral_iters = 3;
  auto s = RefineDepth(map, mask, {}, o);
  EXPECT_EQ(s.valid, w * h - 1);
  EXPECT_EQ(s.accepted, 3u);
  EXPECT_EQ(original.depth, map.depth);
}

struct Scratch {
  fs::path dir;
  Scratch() {
    // Parallel CTest processes can observe the same steady-clock tick.
    auto pattern = (fs::current_path() / "post-test-XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot create test directory");
    dir = pattern;
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

TEST(SceneIo, OnlyResizesInputWhenAligningPriors) {
  Scratch files;
  const auto& dir = files.dir;
  fs::create_directory(dir / "cams");
  fs::create_directory(dir / "images");
  std::ofstream(dir / "pair.txt") << "1\n17\n0\n";
  std::ofstream(dir / "cams/00000017_cam.txt")
      << "extrinsic\n1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n"
         "intrinsic\n200 0 39.5\n0 200 29.5\n0 0 1\n1 0.01 200 3\n";
  cv::Mat im = cv::Mat::zeros(60, 80, CV_8U);
  ASSERT_TRUE(cv::imwrite((dir / "images/00000017.png").string(), im));
  auto legacy = io::LoadScene(dir, 1, {}, 40);
  EXPECT_EQ(legacy.pixels[0].size(), im.size());
  EXPECT_DOUBLE_EQ(legacy.scene.views[0].camera.intrinsic[0], 200);
  EXPECT_THROW(io::LoadScene(dir, 1, dir, 40), std::runtime_error);
  const auto map = FlatMap(40, 30);
  detail::WriteMap(dir / "00000017_depth.dmb", map.camera, 1, map.depth.data());
  im.col(41).setTo(255);
  ASSERT_TRUE(cv::imwrite((dir / "00000017_edge.png").string(), im));
  auto aligned = io::LoadScene(dir, 1, dir, 40);
  const auto& v = aligned.scene.views[0];
  ASSERT_EQ(aligned.pixels[0].size(), cv::Size(40, 30));
  EXPECT_DOUBLE_EQ(v.camera.intrinsic[2], 19.5);
  EXPECT_EQ(v.prior.width, v.image.width);
  ASSERT_NE(v.prior.edge, nullptr);
  EXPECT_EQ(v.prior.edge[20], 255);
}

TEST(CloudClean, BinaryPlyRoundTripAndTruncation) {
  Scratch files;
  auto ply = files.dir / "wall.ply";
  auto src = NoisyWall();
  WriteCloud(ply, src);
  EXPECT_THROW(WriteCloud(ply, src), std::runtime_error);
  auto dst = ReadCloud(ply);
  ASSERT_EQ(dst.size(), src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    ASSERT_EQ(src[i].xyz, dst[i].xyz);
    ASSERT_EQ(src[i].normal, dst[i].normal);
    ASSERT_EQ(src[i].rgb, dst[i].rgb);
  }
  fs::resize_file(ply, fs::file_size(ply) - 1);
  EXPECT_THROW(ReadCloud(ply), std::runtime_error);
}

TEST(CloudClean, ExclusiveOutputAcrossWritersAndDanglingSymlinks) {
  Scratch files;
  auto ply = files.dir / "new.ply";
  auto points = NoisyWall(5);
  auto write = [&] {
    try {
      WriteCloud(ply, points);
      return true;
    } catch (const std::runtime_error&) {
      return false;
    }
  };
  auto first = std::async(std::launch::async, write);
  const bool second = write();
  EXPECT_NE(first.get(), second);
  EXPECT_EQ(ReadCloud(ply).size(), points.size());
  const auto link = files.dir / "link.ply";
  fs::create_symlink("missing.ply", link);
  EXPECT_THROW(WriteCloud(link, points), std::runtime_error);
  EXPECT_FALSE(fs::exists(files.dir / "missing.ply"));
}

TEST(DepthRefine, ReadWriteCacheWithAndWithoutCost) {
  Scratch files;
  auto input = files.dir / "maps", output = files.dir / "out";
  auto map = FlatMap(40, 30);
  map.cost.assign(1200, .15f);
  {
    io::ReconstructionWriter writer(input, {true, true, true, false});
    ASSERT_TRUE(writer.OnDepth(map));
    map.view_id = 25;
    ASSERT_TRUE(writer.OnDepth(map));
    writer.Finish({});
  }
  fs::remove(input / "2333_00000025/costs.dmb");
  std::ofstream(input / "input_pairs.txt") << "2\n17\n1 25 1\n25\n1 17 1\n";
  auto s = RefineDepthDirectory(input, output, {}, {}, 2);
  EXPECT_EQ(s.views, 2u);
  EXPECT_EQ(s.with_cost, 1u);
  EXPECT_EQ(s.with_edge, 0u);
  auto read = [](const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path.string());
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  for (auto name : {"views.csv", "input_pairs.txt", "2333_00000017/costs.dmb",
                    "2333_00000017/depths_geom.dmb", "2333_00000025/normals.dmb"})
    EXPECT_EQ(read(input / name), read(output / name));
  EXPECT_FALSE(fs::exists(output / "2333_00000025/costs.dmb"));
  EXPECT_THROW(RefineDepthDirectory(input, input, {}, {}, 1), std::runtime_error);
  fs::resize_file(input / "2333_00000017/depths_geom.dmb", 16);
  EXPECT_THROW(RefineDepthDirectory(input, files.dir / "bad", {}, {}, 1), std::runtime_error);
}

TEST(DepthRefine, LegacyCameraScalingAndThinNativeEdge) {
  Scratch files;
  auto input = files.dir / "maps", output = files.dir / "out";
  auto map = FlatMap(40, 30);
  map.depth[20] = 2.02f;
  {
    io::ReconstructionWriter writer(input, {true, true, false, false});
    ASSERT_TRUE(writer.OnDepth(map));
    writer.Finish({});
  }
  fs::remove(input / "views.csv");
  fs::create_directory(files.dir / "cams");
  fs::create_directory(files.dir / "images");
  std::ofstream(files.dir / "pair.txt") << "1\n17\n0\n";
  std::ofstream(files.dir / "cams/00000017_cam.txt")
      << "extrinsic\n1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n"
         "intrinsic\n200 0 39.5\n0 200 29.5\n0 0 1\n1 0.01 200 3\n";
  cv::Mat im = cv::Mat::zeros(60, 80, CV_8U);
  ASSERT_TRUE(cv::imwrite((files.dir / "images/00000017.png").string(), im));
  im.col(41).setTo(255);
  ASSERT_TRUE(cv::imwrite((files.dir / "00000017_edge.png").string(), im));
  auto s = RefineDepthDirectory(input, output, files.dir, files.dir, 1);
  EXPECT_EQ(s.with_edge, 1u);
  std::ifstream csv(output / "views.csv");
  std::string line;
  ASSERT_TRUE(std::getline(csv, line));
  ASSERT_TRUE(std::getline(csv, line));
  EXPECT_EQ(line.find("17,40,30,100,100,19.5,14.5,"), 0u);
  std::ifstream depth(output / "2333_00000017/depths_geom.dmb", std::ios::binary);
  depth.seekg(16 + 20 * sizeof(float));
  float value = 0;
  ASSERT_TRUE(depth.read(reinterpret_cast<char*>(&value), sizeof(value)));
  EXPECT_FLOAT_EQ(value, 2.02f);
}
}  // namespace
}  // namespace acmmp::post
