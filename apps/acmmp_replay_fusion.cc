// Replay only the CPU fusion pass on saved SDK depth/normal maps.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <type_traits>

#include "core/reconstruction_internal.h"
#include "io/config_reader.h"
#include "io/scene_io.h"
#include "patchmatch/apd_config.h"

namespace {
namespace fs = std::filesystem;
using namespace acmmp;

struct ReplayOptions {
  fs::path input, maps, output, priors;
  Options options;
  AccuracyOptions accuracy;
  bool reverse = false;
};

std::string Flag(std::string field) {
  std::replace(field.begin(), field.end(), '_', '-');
  return "--" + field;
}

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
  auto& f = run.options.fusion;
  if (args.count("--priors")) run.priors = take("--priors");
  if (args.count("--config")) {
    auto path = take("--config");
    if (path.empty()) throw std::invalid_argument("empty --config");
    io::OutputOptions output;
    PerformanceOptions performance;
    io::LoadPatchMatchConfig(path, run.options, output, performance, run.accuracy);
  } else if (!run.priors.empty()) {
    io::OutputOptions output;
    PerformanceOptions performance;
    io::LoadPatchMatchConfig({}, run.options, output, performance, run.accuracy);
  }
  if (args.count("--cpu-threads"))
    run.options.cpu_threads = io::ParseInteger(take("--cpu-threads"));
  if (args.count("--host-memory-mb"))
    run.options.host_memory_budget_mb = io::ParseInteger(take("--host-memory-mb"));
  if (args.count("--reverse")) run.reverse = io::ParseFlag(take("--reverse"));
  if (args.count("--fusion-mode"))
    run.options.fusion_mode = io::ParseInteger(take("--fusion-mode"));
  if (args.count("--max-normal-angle"))
    run.options.max_normal_angle_deg = io::ParseFloat(take("--max-normal-angle"));
  if (args.count("--free-space-violations"))
    run.options.min_free_space_violations = io::ParseInteger(take("--free-space-violations"));
  else if (args.count("--min-free-space-violations"))
    run.options.min_free_space_violations = io::ParseInteger(take("--min-free-space-violations"));
  if (args.count("--free-space-ratio"))
    run.options.free_space_ratio = io::ParseFloat(take("--free-space-ratio"));
  if (args.count("--min-consistent-views"))
    run.options.min_consistent_views = io::ParseInteger(take("--min-consistent-views"));
  if (args.count("--max-relative-depth-error"))
    run.options.max_relative_depth_error = io::ParseFloat(take("--max-relative-depth-error"));
  if (args.count("--max-reprojection-error-px"))
    run.options.max_reprojection_error_px = io::ParseFloat(take("--max-reprojection-error-px"));
  auto override_field = [&](const char* key, auto& field) {
    auto flag = Flag(key);
    if (!args.count(flag)) return;
    using T = std::decay_t<decltype(field)>;
    if constexpr (std::is_same_v<T, int>)
      field = io::ParseInteger(take(flag));
    else if constexpr (std::is_same_v<T, bool>)
      field = io::ParseFlag(take(flag));
    else
      field = io::ParseFloat(take(flag));
  };
  io::FusionFields(f, override_field);
  if (!args.empty()) throw std::invalid_argument(args.begin()->first);
  detail::ValidateOptions(run.options);
  detail::ValidateAccuracyOptions(run.options, run.accuracy);
  if (!run.options.cpu_threads) run.options.cpu_threads = 4;
  run.options.cpu_threads =
      std::min(run.options.cpu_threads, int(std::max(1u, std::thread::hardware_concurrency())));
  return run;
}

// LoadScene can downsample full-resolution priors using the same pixel centers and
// conservative edge footprints as reconstruction. Derive its cap from the cache,
// even when replay uses a different config. ValidateCachedCameras checks each row.
int CachedMaxEdge(const fs::path& dir, size_t budget, size_t prior_bytes) {
  std::ifstream file(dir / "views.csv");
  std::string line;
  std::getline(file, line);
  int edge = 0;
  size_t pixels = 0;
  while (std::getline(file, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    uint32_t id;
    int w, h;
    if (!(row >> id >> w >> h) || w <= 0 || h <= 0)
      throw std::runtime_error("invalid cached dimensions");
    // At least 23 bytes per RGB + packed MVS + depth pixel plus loaded priors.
    if (size_t(w) * h > budget / (23 + prior_bytes) - pixels)
      throw Status{Error::kResource, "map replay exceeds host memory budget", "prepare"};
    pixels += size_t(w) * h;
    edge = std::max({edge, w, h});
  }
  if (!edge) throw std::runtime_error("missing or empty views.csv");
  return edge;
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

void ReplayFusion(const ReplayOptions& run) {
  using namespace detail;
  auto start = Clock::now();
  auto o = run.options;
  const bool load_priors = io::UseFusionPriors(o, run.accuracy, run.priors);
  const bool edge_only = o.fusion_mode == 1 && !run.priors.empty() && !load_priors &&
                         (o.fusion.subpixel_match || o.fusion.max_depth_grad_rel > 0 ||
                          o.fusion.weak_tex_max_rel_depth_error > o.max_relative_depth_error);
  const size_t budget = size_t(o.host_memory_budget_mb) * 1024 * 1024;
  // Cross-checks read depth, confidence and optional edges, but no prior normal.
  const size_t prior_bytes = load_priors ? (o.fusion.prior_completion ? 21 : 9) : int(edge_only);
  auto input = load_priors ? io::LoadScene(run.input, o.cpu_threads, run.priors,
                                           CachedMaxEdge(run.maps, budget, prior_bytes),
                                           o.fusion.prior_completion)
                           : io::LoadScene(run.input, o.cpu_threads);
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
  if (load_priors) io::AttachFusionPriors(input.scene, o);
  if (edge_only) {
    input.prior_edges.resize(views.size());
    o.fusion.priors.resize(views.size());
  }
  // Peak map loading includes worker-local normal copies. Independent
  // fusion accounts for its candidate runs and grid after loading the maps.
  size_t pixels = 0, input_bytes = 0, largest = 0, strip_bytes = 0;
  size_t worker_bytes = 0;
  for (const auto& v : views) {
    auto n = size_t(v.camera.width) * v.camera.height;
    largest = std::max(largest, n);
    if (edge_only) worker_bytes = std::max(worker_bytes, size_t(v.image.width) * v.image.height);
    const auto strip =
        PlanFusionStrip(o, v.camera.width, v.camera.height, v.source_view_ids.size());
    strip_bytes = std::max(strip_bytes, strip.bytes);
    input_bytes += size_t(v.image.stride) * v.image.height;
    pixels += n;
  }
  worker_bytes = std::max(worker_bytes, 12 * largest);
  size_t load_bytes = input_bytes + worker_bytes * std::min(views.size(), size_t(o.cpu_threads));
  size_t reduce_bytes = pixels + 65536 * (sizeof(Point) + 27) + strip_bytes;
  // All weighted modes can load a cost plane, including the basic weighted average.
  size_t map_bytes = pixels * (23 + prior_bytes + (o.fusion_mode == 1 ? sizeof(float) : 0));
  if (o.fusion_mode == 1 && o.fusion.decouple_support_dedup)
    reduce_bytes = 65536 * (sizeof(Point) + 27) + (1u << 20);
  if (map_bytes + std::max(load_bytes, reduce_bytes) > budget)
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
    name << std::setw(8) << std::setfill('0') << v.view_id;
    if (edge_only) {
      auto edge_path = run.priors / (name.str() + "_edge.png");
      uint8_t* edge_ptr = nullptr;
      if (fs::is_regular_file(edge_path)) {
        auto& mask = input.prior_edges[i];
        mask =
            io::ReadPriorEdge(edge_path, {int(v.image.width), int(v.image.height)}, f.color.size());
        edge_ptr = mask.ptr<uint8_t>();
      }
      o.fusion.priors[i] = {nullptr, nullptr, nullptr, edge_ptr, v.camera.width, v.camera.height};
    }
    auto dir = run.maps / ("2333_" + name.str());
    auto& m = maps[i];
    m.depth = ReadCachedMap(dir / "depths_geom.dmb", v.camera, 1);
    auto normals = ReadCachedMap(dir / "normals.dmb", v.camera, 3);
    if (o.fusion_mode == 1 && fs::is_regular_file(dir / "costs.dmb"))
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
  size_t cost_views = 0;
  for (size_t i = 0; i < views.size(); ++i) {
    cost_views += !maps[i].cost.empty();
    stats.pixels += maps[i].depth.total();
    stats.valid_pixels += cv::countNonZero(maps[i].depth);
    DepthMap row;
    row.view_id = views[i].view_id;
    row.camera = frames[i].camera;
    Check(writer.OnDepth(row));
  }
  if (o.fusion_mode == 1 && (o.fusion.high_cost_thresh > 0 || o.fusion.max_depth_grad_rel > 0) &&
      cost_views < views.size())
    std::cerr << "Cost maps available for " << cost_views << "/" << views.size()
              << " views. Skipping cost gates where unavailable.\n";
  stats.prepare_ms = Ms(start);
  std::atomic<bool> cancel{false};
  auto t = Clock::now();
  FuseDepthMaps(frames, maps, refs, o, pool, writer, stats, cancel, run.accuracy, &writer.sample);
  stats.fusion_ms = Ms(t) - stats.output_ms;
  stats.total_ms = Ms(start);
  writer.Finish(stats);
  writer.WriteFusionSummary(o, run.accuracy, stats, cost_views);
  std::cout << (o.fusion_mode == 1 ? "Weighted" : "F0") << " points=" << stats.points
            << " fusion_ms=" << stats.fusion_ms << " total_ms=" << stats.total_ms << "\n";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1 || std::string(argv[1]) == "--help") {
    std::cout << "acmmp_replay_fusion --input DIR --maps DIR --output NEW_DIR [--priors DIR] "
                 "[--cpu-threads N] [--host-memory-mb MB] [--config YAML] [--reverse 1] "
                 "[--fusion-mode 0|1] [--max-normal-angle DEG] [--free-space-violations N] "
                 "[--free-space-ratio F] [--min-consistent-views N] "
                 "[--max-relative-depth-error F] [--max-reprojection-error-px F]\n"
                 "With --priors and no --config, use the indoor V5 preset. Aligned depth "
                 "and confidence enable prior checks. Without priors only this check is skipped.\n"
                 "Verified completion requires --prior-completion 1, normals and edges.\n"
                 "View counts exclude the reference. Zero disables min-view-cos, "
                 "max-depth-grad-rel, high-cost-thresh, max-free-space-violation-ratio "
                 "and weak-tex-max-rel-depth-error.\n"
                 "Use 0/1 for switches. Plane limits use source depth ratio and/or meters "
                 "(metric scenes only). Zero disables each cap and the variance gate.\n"
                 "Decoupled dedup uses one pixel footprint when --dedup-cell-scale is zero.\n";
    Options defaults;
    auto show = [](const char* key, auto value) {
      std::cout << "  " << Flag(key) << " (default " << value << ")\n";
    };
    io::FusionFields(defaults.fusion, show);
    return argc == 1 ? 1 : 0;
  }
  try {
    // Keep OpenCV serial without creating a one-worker TBB arena.
    cv::setNumThreads(0);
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
