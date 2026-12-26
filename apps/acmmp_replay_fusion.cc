// Replay only the CPU fusion pass on saved SDK depth/normal maps.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <opencv2/imgproc.hpp>
#include <sstream>

#include "core/reconstruction_internal.h"
#include "io/config_reader.h"
#include "io/scene_io.h"

namespace {
namespace fs = std::filesystem;
using namespace acmmp;

struct ReplayOptions {
  fs::path input, maps, output;
  Options options;
  bool reverse = false;
};

ReplayOptions ParseArguments(int argc, char** argv) {
  ReplayOptions run;
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 >= argc || !args.emplace(argv[i], argv[i + 1]).second)
      throw std::invalid_argument(argv[i]);
  }
  auto take = [&](const std::string& key) {
    auto entry = args.extract(key);
    if (entry.empty()) throw std::invalid_argument("missing " + key);
    return entry.mapped();
  };
  run.input = take("--input");
  run.maps = take("--maps");
  run.output = take("--output");
  if (args.count("--config")) {
    io::OutputOptions unused;
    io::LoadReconstructionConfig(take("--config"), run.options, unused);
  }
  if (args.count("--stage") && io::ParseInteger(take("--stage")) != 0)
    throw std::invalid_argument("only the original fusion stage (0) is supported");
  if (args.count("--cpu-threads"))
    run.options.cpu_threads = io::ParseInteger(take("--cpu-threads"));
  if (args.count("--host-memory-mb"))
    run.options.host_memory_budget_mb = io::ParseInteger(take("--host-memory-mb"));
  if (args.count("--reverse")) run.reverse = io::ParseFlag(take("--reverse"));
  if (args.count("--fusion-mode")) run.options.fusion_mode = io::ParseInteger(take("--fusion-mode"));
  if (args.count("--max-normal-angle"))
    run.options.max_normal_angle_deg = std::stof(take("--max-normal-angle"));
  if (args.count("--free-space-violations"))
    run.options.min_free_space_violations = io::ParseInteger(take("--free-space-violations"));
  if (args.count("--free-space-ratio"))
    run.options.free_space_ratio = std::stof(take("--free-space-ratio"));
  if (!args.empty()) throw std::invalid_argument(args.begin()->first);
  detail::ValidateOptions(run.options);
  if (!run.options.cpu_threads) run.options.cpu_threads = 4;
  run.options.cpu_threads =
      std::min(run.options.cpu_threads, int(std::max(1u, std::thread::hardware_concurrency())));
  return run;
}

cv::Mat ReadCachedMap(const fs::path& path, const Camera& cam, uint32_t channels) {
  std::ifstream file(path, std::ios::binary);
  uint32_t header[4];
  size_t bytes = size_t(cam.width) * cam.height * sizeof(float) * channels;
  if (!file.read(reinterpret_cast<char*>(header), sizeof header) || header[0] != 1 ||
      header[1] != cam.height || header[2] != cam.width || header[3] != channels ||
      fs::file_size(path) != sizeof header + bytes)
    throw std::runtime_error("invalid map header or length: " + path.string());
  cv::Mat m(cam.height, cam.width, CV_MAKETYPE(CV_32F, channels));
  if (!file.read(reinterpret_cast<char*>(m.data), std::streamsize(bytes)) ||
      !cv::checkRange(m, true))
    throw std::runtime_error("unreadable or non-finite map: " + path.string());
  return m;
}

// Validate ID, scaled intrinsics and pose, including when dimensions match but poses differ.
void ValidateCachedCameras(const fs::path& dir, Scene& scene) {
  std::ifstream file(dir / "views.csv");
  std::string line;
  if (!std::getline(file, line)) throw std::runtime_error("missing views.csv");
  for (auto& view : scene.views) {
    if (!std::getline(file, line)) throw std::runtime_error("short views.csv");
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    uint32_t id;
    int w, h;
    if (!(row >> id >> w >> h) || id != view.view_id || w <= 0 || h <= 0)
      throw std::runtime_error("invalid views.csv row for " + std::to_string(view.view_id));
    auto c = detail::ScaleCamera(view.camera, std::max(w, h));
    auto expect = [&](double x) {
      double saved;
      if (!(row >> saved) || !(std::abs(saved - x) <= 1.e-8 * std::max(1., std::abs(x))))
        throw std::runtime_error("mismatched camera for " + std::to_string(id));
    };
    if (w != int(c.width) || h != int(c.height))
      throw std::runtime_error("mismatched dimensions for " + std::to_string(id));
    for (int k : {0, 4, 2, 5}) expect(c.intrinsic[k]);
    for (double x : c.T_cw) expect(x);
    view.camera = c;
  }
  if (std::getline(file, line)) throw std::runtime_error("extra views.csv entries");
}

void WriteFusionSummary(const fs::path& dir, const Options& o, const Statistics& stats) {
  cv::FileStorage file((dir / "fusion.json").string(), cv::FileStorage::WRITE);
  if (!file.isOpened()) throw std::runtime_error("cannot write fusion report");
  file << "fusion_mode" << o.fusion_mode << "max_normal_angle_deg" << o.max_normal_angle_deg
       << "min_free_space_violations" << o.min_free_space_violations << "free_space_ratio"
       << o.free_space_ratio << "min_consistent_views" << o.min_consistent_views
       << "max_reprojection_error_px" << o.max_reprojection_error_px << "max_relative_depth_error"
       << o.max_relative_depth_error << "input_valid" << double(stats.valid_pixels) << "emitted"
       << double(stats.points);
}

void ReplayFusion(const ReplayOptions& run) {
  using namespace detail;
  auto start = Clock::now();
  const auto& o = run.options;
  auto input = io::LoadScene(run.input, o.cpu_threads);
  // Old caches predate the pair manifest. When present, compare the effective graph.
  if (fs::exists(run.maps / "input_pairs.txt")) {
    auto cached = io::ReadViewPairs(run.maps / "input_pairs.txt");
    if (cached.views.size() != input.scene.views.size())
      throw std::runtime_error("different cached view count");
    for (size_t i = 0; i < cached.views.size(); ++i) {
      const auto& a = cached.views[i];
      const auto& b = input.scene.views[i];
      if (a.view_id != b.view_id || a.source_view_ids != b.source_view_ids)
        throw std::runtime_error("different cached source views at " + std::to_string(b.view_id));
    }
  }
  auto refs = ValidateScene(input.scene, o);
  ValidateCachedCameras(run.maps, input.scene);
  if (run.reverse) {
    std::reverse(input.scene.views.begin(), input.scene.views.end());
    std::reverse(input.pixels.begin(), input.pixels.end());
    std::reverse(refs.begin(), refs.end());
    for (auto& list : refs)
      for (int& j : list) j = int(refs.size()) - 1 - j;
  }
  const auto& views = input.scene.views;
  // Peak map loading includes worker-local normal copies; the later reduction uses
  // an occupancy mask, one PLY batch and the resident depth, normal and color.
  size_t pixels = 0, input_bytes = 0, largest = 0, max_sources = 0, max_width = 0;
  for (const auto& v : views) {
    auto n = size_t(v.camera.width) * v.camera.height;
    largest = std::max(largest, n);
    max_width = std::max(max_width, size_t(v.camera.width));
    max_sources = std::max(max_sources, v.source_view_ids.size());
    input_bytes += size_t(v.image.stride) * v.image.height;
    pixels += n;
  }
  size_t load_bytes = input_bytes + 12 * largest * std::min(views.size(), size_t(o.cpu_threads));
  size_t reduce_bytes =
      pixels + 65536 * (sizeof(Point) + 27) + 32 * max_sources * sizeof(int) * max_width;
  size_t required = pixels * 23 + std::max(load_bytes, reduce_bytes);
  if (required > size_t(o.host_memory_budget_mb) * 1024 * 1024)
    throw Status{Error::kResource, "map replay exceeds host memory budget", "prepare"};
  std::vector<Frame> frames(views.size());
  std::vector<Maps> maps(views.size());
  Statistics stats;
  stats.threads = o.cpu_threads;
  ThreadPool pool(stats.threads);
  pool.For(int(views.size()), [&](int i) {
    const auto& v = views[i];
    auto& f = frames[i];
    f.camera = v.camera;
    f.lens = ToLens(v.camera);
    cv::resize(input.pixels[i], f.color, {f.lens.width, f.lens.height});
    input.pixels[i].release();
    std::ostringstream name;
    name << "2333_" << std::setw(8) << std::setfill('0') << v.view_id;
    auto dir = run.maps / name.str();
    auto& m = maps[i];
    m.depth = ReadCachedMap(dir / "depths_geom.dmb", v.camera, 1);
    auto normals = ReadCachedMap(dir / "normals.dmb", v.camera, 3);
    if (fs::is_regular_file(dir / "costs.dmb"))
      m.cost = ReadCachedMap(dir / "costs.dmb", v.camera, 1);
    m.packed.create(m.depth.size(), CV_32FC4);
    for (size_t q = 0; q < m.depth.total(); ++q) {
      float z = m.depth.ptr<float>()[q];
      if (z < 0) throw std::runtime_error("negative depth in " + dir.string());
      auto n = normals.ptr<cv::Vec3f>()[q];
      m.packed.ptr<cv::Vec4f>()[q] = {n[0], n[1], n[2], z};
    }
  });
  io::ReconstructionWriter writer(run.output, {false, false, false, true});
  for (size_t i = 0; i < views.size(); ++i) {
    stats.pixels += maps[i].depth.total();
    stats.valid_pixels += cv::countNonZero(maps[i].depth);
    DepthMap row;
    row.view_id = views[i].view_id;
    row.camera = frames[i].camera;
    Check(writer.OnDepth(row));
  }
  stats.prepare_ms = Ms(start);
  std::atomic<bool> cancel{false};
  auto t = Clock::now();
  FuseDepthMaps(frames, maps, refs, o, pool, writer, stats, cancel);
  stats.fusion_ms = Ms(t) - stats.output_ms;
  stats.total_ms = Ms(start);
  writer.Finish(stats);
  WriteFusionSummary(run.output, o, stats);
  std::cout << "F0 points=" << stats.points << " fusion_ms=" << stats.fusion_ms
            << " total_ms=" << stats.total_ms << "\n";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1 || std::string(argv[1]) == "--help") {
    std::cout << "acmmp_replay_fusion --input DIR --maps DIR --output NEW_DIR "
                 "[--cpu-threads N] [--host-memory-mb MB] [--config YAML] [--reverse 1] "
                 "[--fusion-mode 0|1] [--max-normal-angle DEG] [--free-space-violations N] "
                 "[--free-space-ratio F]\n";
    return argc == 1 ? 1 : 0;
  }
  try {
    cv::setNumThreads(1);
    ReplayFusion(ParseArguments(argc, argv));
    return 0;
  } catch (const acmmp::Status& s) {
    std::cerr << s.stage << " view=" << s.view_id << " error=" << int(s.code) << " " << s.message
              << "\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
  }
  return 2;
}
