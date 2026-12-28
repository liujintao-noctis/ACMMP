#include <chrono>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "io/config_reader.h"
#include "io/scene_io.h"
#include "io/seed_cli.h"
#include "post/cloud_clean_mls.h"
#include "post/depth_planar_refine.h"

namespace {
using namespace acmmp;
namespace fs = std::filesystem;

const char kHelp[] = R"(acmmp_post_cloud --mode depth-refine --in MAPS --out NEW_MAPS
    [--scene SCENE] [--priors EDGE_DIR] [--bilateral-iters 2] [--alpha 0.55]
    [--sigma-normal 0.02] [--sigma-cost 0.35] [--threads 6]
  SCENE supplies texture and can provide calibration if views.csv is absent.
  EDGE_DIR contains NNNNNNNN_edge.png masks. Costs are used when available.
  Pass NEW_MAPS to acmmp_replay_fusion --maps.

acmmp_post_cloud --mode cloud-clean-mls --in INPUT.ply --out NEW.ply
    [--mls-iters 1] [--sor-sigma 3] [--normal-angle 35] [--min-cluster 150] [--threads 6]
  Reads binary ACMMP XYZ, normal and RGB records. Angles are degrees.
  Use 0 MLS passes for cleaning alone, or minimum cluster size 0 to disable island removal.
)";

class Arguments {
 public:
  Arguments(int argc, char** argv) {
    for (int i = 1; i < argc; i += 2)
      if (i + 1 >= argc || !*argv[i + 1] || !args_.emplace(argv[i], argv[i + 1]).second)
        throw std::invalid_argument("duplicate or incomplete option " + std::string(argv[i]));
  }
  std::string Take(const std::string& key) {
    auto node = args_.extract(key);
    if (node.empty()) throw std::invalid_argument("missing " + key);
    return node.mapped();
  }
  fs::path Path(const std::string& key) { return args_.count(key) ? Take(key) : ""; }
  void Read(const std::string& key, int& value) {
    if (args_.count(key)) value = io::ParseInteger(Take(key));
  }
  void Read(const std::string& key, float& value) {
    if (args_.count(key)) value = io::ParseFloat(Take(key));
  }
#ifdef ACMMP_HAS_GS_SEED
  seed::Settings SeedSettings() { return seed::TakeSettings(args_); }
#endif
  void Done() const {
    if (!args_.empty()) throw std::invalid_argument("unknown option " + args_.begin()->first);
  }

 private:
  std::map<std::string, std::string> args_;
};

#ifdef ACMMP_HAS_GS_SEED
// Replay a completed dense reconstruction. Do not assign support or colors
// to an arbitrary PLY without its measured camera Z and world normals.
void ReplaySeeds(Arguments& args, const fs::path& input, const fs::path& output, int threads) {
  auto scene = args.Take("--scene");
  auto settings = args.SeedSettings();
  args.Done();
  if (fs::exists(fs::symlink_status(output))) throw std::invalid_argument("output already exists");
  auto train = seed::ReadTrainingSet(scene, settings, threads);
  auto pairs = io::ReadViewPairs(input / "input_pairs.txt");
  auto& views = train.selected.views;
  if (pairs.views.size() != views.size())
    throw std::invalid_argument("keyframe count differs from maps");
  std::set<uint32_t> selected;
  for (auto& v : views) selected.insert(v.view_id);
  for (size_t i = 0; i < views.size(); ++i) {
    const auto& v = pairs.views[i];
    if (v.view_id != views[i].view_id || v.source_view_ids.empty())
      throw std::invalid_argument("unexpected dense pair list");
    std::set<uint32_t> seen;
    for (uint32_t id : v.source_view_ids)
      if (id == v.view_id || !selected.count(id) || !seen.insert(id).second)
        throw std::invalid_argument("invalid dense source ID");
  }
  auto saved = post::ReadDenseMaps(input);
  if (saved.size() != views.size()) throw std::invalid_argument("missing dense views");
  int edge = 0;
  for (const auto& m : saved) edge = std::max(edge, int(std::max(m.camera.width, m.camera.height)));
  std::vector<seed::SeedMap> maps;
  for (size_t i = 0; i < saved.size(); ++i) {
    auto& m = saved[i];
    auto& c = m.camera;
    auto expected = detail::ScaleCamera(views[i].camera, edge);
    auto same = [](double a, double b) { return std::abs(a - b) < 1.e-7; };
    if (m.view_id != views[i].view_id || c.width != expected.width || c.height != expected.height ||
        !std::equal(c.T_cw.begin(), c.T_cw.end(), expected.T_cw.begin(), same) ||
        !std::equal(c.intrinsic.begin(), c.intrinsic.end(), expected.intrinsic.begin(), same))
      throw std::invalid_argument("dense calibration or view ID mismatch");
    cv::Size size(c.width, c.height);
    maps.push_back(
        {c, cv::Mat(size, CV_32FC1, m.depth.data()), cv::Mat(size, CV_32FC3, m.normal.data()), {}});
  }
  detail::ThreadPool pool(threads);
  auto cloud =
      seed::ProcessFused(train, post::ReadCloud(input / "ACMMP_model.ply"), std::move(maps), pool);
  seed::WriteBundle(output, train, edge, cloud);
  std::cout << "seeds=" << cloud.seeds.size() << " fallback=" << cloud.fallback.size();
}
#endif

void Run(Arguments args) {
  auto mode = args.Take("--mode");
  cv::setNumThreads(mode == "gs-seed" ? 0 : 1);
  const fs::path input = args.Take("--in"), output = args.Take("--out");
  int threads = 6;
  args.Read("--threads", threads);
  if (threads < 1 || threads > 6) throw std::invalid_argument("--threads must be 1..6");
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  auto seconds = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  };
  if (mode == "depth-refine") {
    post::DepthRefineOptions options;
    auto scene = args.Path("--scene"), priors = args.Path("--priors");
    args.Read("--bilateral-iters", options.bilateral_iters);
    args.Read("--alpha", options.plane_alpha);
    args.Read("--sigma-normal", options.sigma_normal);
    args.Read("--sigma-cost", options.sigma_cost);
    args.Done();
    auto s = post::RefineDepthDirectory(input, output, scene, priors, threads, options);
    std::cout << "views=" << s.views << " with_cost=" << s.with_cost << " with_edge=" << s.with_edge
              << " valid=" << s.valid << " large_regions=" << s.regions
              << " accepted_planes=" << s.accepted << " pulled=" << s.pulled;
#ifdef ACMMP_HAS_GS_SEED
  } else if (mode == "gs-seed") {
    ReplaySeeds(args, input, output, threads);
#endif
  } else if (mode == "cloud-clean-mls") {
    post::CloudCleanOptions options;
    options.threads = threads;
    args.Read("--mls-iters", options.mls_iters);
    args.Read("--sor-sigma", options.sor_sigma);
    args.Read("--normal-angle", options.normal_angle);
    args.Read("--min-cluster", options.min_cluster);
    args.Done();
    if (fs::exists(fs::symlink_status(output)))
      throw std::runtime_error("output already exists: " + output.string());
    auto points = post::ReadCloud(input);
    const auto loaded = Clock::now();
    auto s = post::CleanCloud(points, options);
    const auto cleaned = Clock::now();
    post::WriteCloud(output, points);
    std::cout << "points=" << s.input << " spacing=" << s.median_spacing
              << " radius_removed=" << s.removed_radius << " sor_removed=" << s.removed_statistical
              << " normal_removed=" << s.removed_normal << " cluster_removed=" << s.removed_cluster
              << " moved=" << s.moved << " kept=" << s.output
              << " read_s=" << seconds(start, loaded) << " clean_s=" << seconds(loaded, cleaned)
              << " write_s=" << seconds(cleaned, Clock::now());
  } else {
    throw std::invalid_argument("unknown mode " + mode);
  }
  std::cout << " threads=" << threads << " elapsed_s=" << seconds(start, Clock::now()) << "\n";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1 || std::string(argv[1]) == "--help") {
    std::cout << kHelp;
#ifdef ACMMP_HAS_GS_SEED
    std::cout << "\nacmmp_post_cloud --mode gs-seed --in DENSE_DIR --scene TRAIN_DIR "
                 "--out NEW_DIR [--gs-seed-keyframes N] [--gs-seed-sfm TXT_DIR] "
                 "[--gs-seed-split JSON] [--threads 6]\n"
                 "  Recheck an existing cloud against matching keyframe maps.\n";
#endif
    return argc == 1;
  }
  try {
    Run(Arguments(argc, argv));
    return 0;
  } catch (const acmmp::Status& s) {
    std::cerr << s.stage << " view=" << s.view_id << " " << s.message << "\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
  }
  return 2;
}
