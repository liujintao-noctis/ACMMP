// The COLMAP adapter sends tracks, integer-centered pixels and calibrated pinhole poses on stdin.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

#include "acmmp/view_selection.h"
#include "io/config_reader.h"
#include "io/seed_cli.h"
#include "runtime/thread_pool.h"

namespace {
using namespace acmmp;
namespace fs = std::filesystem;

SelectionOptions LoadSelectionOptions(const fs::path& path) {
  cv::FileStorage file(path.string(), cv::FileStorage::READ);
  if (!file.isOpened()) throw std::invalid_argument("cannot read selection config");
  SelectionOptions o;
  auto f = file["frame_selection"], m = file["view_matching"];
  std::string mode = "auto", scoring = "valid_shared_points";
  io::ReadConfigValue(f, "mode", mode);
  io::ReadConfigValue(m, "scoring_mode", scoring);
  if (mode == "fixed")
    o.mode = SelectionMode::kFixed;
  else if (mode == "all")
    o.mode = SelectionMode::kAll;
  else if (mode != "auto")
    throw std::invalid_argument("unknown frame_selection.mode");
  if (scoring == "combined")
    o.scoring_mode = PairScoring::kCombined;
  else if (scoring != "valid_shared_points")
    throw std::invalid_argument("unknown scoring_mode");
#define FIELD(section, field) io::ReadConfigValue(section, #field, o.field)
  FIELD(file["runtime"], cpu_threads);
  FIELD(f, max_reference_views);
  FIELD(f, target_supported_track_ratio);
  FIELD(f, min_valid_points);
  FIELD(f, max_reprojection_error_px);
  FIELD(f, grid_cols);
  FIELD(f, grid_rows);
  FIELD(f, min_occupied_cells);
  FIELD(m, min_source_views);
  FIELD(m, max_source_views);
  FIELD(m, min_shared_points);
  FIELD(m, min_shared_cells);
  FIELD(m, min_pair_score);
  FIELD(m, min_triangulation_angle_p75_deg);
  FIELD(m, preferred_angle_min_deg);
  FIELD(m, preferred_angle_max_deg);
  FIELD(m, max_weighted_angle_deg);
  FIELD(m, use_timestamp);
  FIELD(m, complementary_selection);
  FIELD(m, first_support_weight);
  FIELD(m, second_support_weight);
  FIELD(m, redundant_support_weight);
  FIELD(m, coverage_gain_weight);
#undef FIELD
  return o;
}

void ReadSparseScene(std::istream& in, int threads, SparseScene& s, std::vector<cv::Mat>& images) {
  size_t points, views;
  in.exceptions(std::ios::badbit | std::ios::failbit);
  in >> points >> views;
  s.points.resize(points);
  for (auto& p : s.points) in >> p.point_id >> p.xyz[0] >> p.xyz[1] >> p.xyz[2];
  s.views.resize(views);
  images.resize(views);
  std::vector<std::string> paths(views);
  for (size_t i = 0; i < views; ++i) {
    RegisteredView& v = s.views[i];
    std::string time;
    in >> v.view_id >> std::quoted(paths[i]) >> time >> v.camera.width >> v.camera.height;
    if (time != "-") v.timestamp_us = io::ParseInteger<int64_t>(time);
    for (double& x : v.camera.intrinsic) in >> x;
    for (double& x : v.camera.T_cw) in >> x;
    size_t count;
    in >> v.camera.depth_min >> v.camera.depth_max >> count;
    for (size_t k = 0; k < count; ++k) {
      Observation obs;
      obs.view_id = v.view_id;
      in >> obs.point_id >> obs.u >> obs.v;
      s.observations.push_back(obs);
    }
  }
  const int available = std::max(1u, std::thread::hardware_concurrency());
  detail::ThreadPool pool(std::clamp(threads ? threads : 4, 1, available));
  pool.For(int(views), [&](int i) {
    cv::Mat& im = images[i];
    im = cv::imread(paths[i], cv::IMREAD_GRAYSCALE | cv::IMREAD_IGNORE_ORIENTATION);
    if (im.empty()) throw std::runtime_error("cannot read " + paths[i]);
    s.views[i].image = {im.data, uint32_t(im.cols), uint32_t(im.rows), uint32_t(im.step[0]),
                        PixelFormat::kGray8};
  });
}

void WriteSelectionReport(const fs::path& dir, const SelectionReport& r, double elapsed) {
  if (!fs::create_directories(dir)) throw std::runtime_error("selection output already exists");
  auto table = [&](const char* name, const char* header) {
    std::ofstream f;
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.open(dir / name);
    f << header << '\n' << std::setprecision(14);
    return f;
  };
  auto views = table("frames.csv",
                     "view_id,valid_points,occupied_cells,eligible_neighbors,sharpness,exposure,"
                     "quality,component,selected,reason");
  for (auto& v : r.views)
    views << v.view_id << ',' << v.valid_points << ',' << v.occupied_cells << ','
          << v.eligible_neighbors << ',' << v.sharpness << ',' << v.exposure << ',' << v.quality
          << ',' << v.component << ',' << v.selected << ',' << v.reason << '\n';
  auto pairs = table("pairs.csv",
                     "i,j,shared,cells_i,cells_j,p75_deg,median_deg,axis_deg,observed_overlap,pose_"
                     "overlap,angle_factor,dt_s,score,reason");
  for (auto& p : r.pairs) {
    pairs << p.view_id << ',' << p.other_id << ',' << p.shared_points << ',' << p.cells_i << ','
          << p.cells_j << ',' << p.p75_deg << ',' << p.median_deg << ',' << p.axis_deg << ','
          << p.observed_overlap << ',' << p.pose_overlap << ',' << p.angle_factor << ',';
    if (p.dt_s) pairs << *p.dt_s;
    pairs << ',' << p.score << ',' << p.reason << '\n';
  }
  auto edges = table("sources.csv",
                     "view_id,source_id,round,first,second,redundant,base_score,gain,score,bridge");
  for (auto& a : r.sources)
    edges << a.view_id << ',' << a.source_id << ',' << a.round << ',' << a.first << ',' << a.second
          << ',' << a.redundant << ',' << a.base_score << ',' << a.gain << ',' << a.score << ','
          << a.bridge << '\n';
  views.close();
  pairs.close();
  edges.close();
  cv::FileStorage stats((dir / "selection.json").string(), cv::FileStorage::WRITE);
  if (!stats.isOpened()) throw std::runtime_error("cannot write selection statistics");
  stats << "input" << int(r.views.size()) << "eligible" << r.eligible_views << "selected"
        << r.selected_views << "components" << r.components << "edges" << int(r.sources.size())
        << "full_tracks" << r.full_supported_tracks << "supported_tracks" << r.supported_tracks
        << "retained_tracks" << r.retained_tracks << "retained_ratio" << r.supported_track_ratio
        << "selection_ms" << elapsed;
}
#ifdef ACMMP_HAS_GS_SEED
int SelectForPriors(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; i += 2)
    if (i + 1 >= argc || !*argv[i + 1] || !args.emplace(argv[i], argv[i + 1]).second)
      throw std::invalid_argument(argv[i]);
  auto take = [&](const char* key) {
    auto arg = args.extract(key);
    if (arg.empty()) throw std::invalid_argument(std::string("missing ") + key);
    return arg.mapped();
  };
  if (take("--profile") != "gs-seed") throw std::invalid_argument("expected --profile gs-seed");
  const auto input = take("--input"), output = take("--output");
  const auto settings = seed::TakeSettings(args);
  if (!args.empty()) throw std::invalid_argument(args.begin()->first);
  auto data = seed::ReadTrainingSet(input, settings, 4);
  seed::WritePriorScene(input, output, data);
  std::cout << data.selected.views.size() << " keyframes from " << data.sparse.views.size()
            << " training views\n";
  return 0;
}
#endif
}  // namespace
int main(int argc, char** argv) {
  if (argc < 3) {
    std::cout << "acmmp_select_views CONFIG REPORT_DIR < sparse_input.txt\n";
#ifdef ACMMP_HAS_GS_SEED
    std::cout << "acmmp_select_views --profile gs-seed --input DIR --output NEW_DIR "
                 "[--gs-seed-keyframes N] [--gs-seed-sfm TXT_DIR] [--gs-seed-split JSON]\n"
                 "Prepare keyframe pairs, image and camera links, and sparse.csv for priors.\n";
#endif
    return argc == 2 && std::string(argv[1]) == "--help" ? 0 : 1;
  }
  try {
    // Avoid starting a TBB arena for the geometry-only seed selector.
    cv::setNumThreads(argc == 3 ? 1 : 0);
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
#ifdef ACMMP_HAS_GS_SEED
    if (argc > 3) return SelectForPriors(argc, argv);
#else
    if (argc > 3) throw std::invalid_argument("expected CONFIG REPORT_DIR");
#endif
    auto opts = LoadSelectionOptions(argv[1]);
    acmmp::SparseScene scene;
    std::vector<cv::Mat> images;
    ReadSparseScene(std::cin, opts.cpu_threads, scene, images);
    acmmp::Scene prepared;
    acmmp::SelectionReport report;
    auto start = std::chrono::steady_clock::now();
    auto status = acmmp::PrepareScene(scene, opts, prepared, report);
    double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    WriteSelectionReport(argv[2], report, ms);
    if (!status) {
      std::cerr << status.stage << " view=" << status.view_id << " " << status.message << "\n";
      return 2;
    }
    std::cout << report.selected_views << " views, " << report.sources.size() << " edges, " << ms
              << " ms\n";
  } catch (const acmmp::Status& s) {
    std::cerr << s.stage << " view=" << s.view_id << " " << s.message << "\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
