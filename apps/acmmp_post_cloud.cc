#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

#include "io/config_reader.h"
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
    if (!args_.count(key)) return;
    auto s = Take(key);
    size_t used = 0;
    value = std::stof(s, &used);
    if (used != s.size() || !std::isfinite(value)) throw std::invalid_argument("invalid " + key);
  }
  void Done() const {
    if (!args_.empty()) throw std::invalid_argument("unknown option " + args_.begin()->first);
  }

 private:
  std::map<std::string, std::string> args_;
};

void Run(Arguments args) {
  auto mode = args.Take("--mode");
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
    return argc == 1;
  }
  try {
    cv::setNumThreads(1);
    Run(Arguments(argc, argv));
    return 0;
  } catch (const acmmp::Status& s) {
    std::cerr << s.stage << " view=" << s.view_id << " " << s.message << "\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
  }
  return 2;
}
