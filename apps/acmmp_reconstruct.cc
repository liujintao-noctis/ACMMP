#include <algorithm>
#include <iostream>
#include <map>
#include <thread>

#include "io/seed_cli.h"
#include "patchmatch/apd_config.h"

#ifdef ACMMP_HAS_GS_SEED
namespace {
using namespace acmmp;
namespace fs = std::filesystem;

int RunSeed(const fs::path& input, const fs::path& output, const fs::path& priors,
            const seed::Settings& settings, Options options, PerformanceOptions performance,
            const AccuracyOptions& accuracy, bool default_size, int threads) {
  if (output.empty() || fs::exists(fs::symlink_status(output)))
    throw std::invalid_argument("gs-seed needs a new output directory");
  const auto start = detail::Clock::now();
  auto training = seed::ReadTrainingSet(input, settings, threads);
  if (default_size) options.max_image_size = training.sparse.views.size() <= 60 ? 1600 : 960;
  if (!options.max_image_size) {
    for (const auto& v : training.selected.views)
      options.max_image_size =
          std::max(options.max_image_size, int(std::max(v.camera.width, v.camera.height)));
  }
  options.save_intermediate = false;
  options.save_triangulation = false;
  performance.depth_metadata_only = true;
  // Internal memory-budget spills are unlinked immediately. Keep them on the
  // destination volume, and never ask the dense writer to materialize maps.
  const auto parent = fs::absolute(output).parent_path();
  fs::create_directories(parent);
  options.scratch_directory = parent.string();
  const double select_ms = detail::Ms(start);
  const bool fusion_priors = io::UseFusionPriors(options, accuracy, priors);
  auto data =
      io::LoadSelectedScene(input, training.selected, threads, priors, options.max_image_size);
  if (fusion_priors) io::AttachFusionPriors(data.scene, options);
  Reconstructor engine;
  detail::Check(engine.Initialize(options, performance, accuracy));
  Statistics stats;
  seed::SeedSink sink(training);
  const auto status = engine.Reconstruct(data.scene, sink, stats);
  if (!status) {
    std::cerr << status.stage << " view=" << status.view_id << " error=" << int(status.code) << " "
              << status.message << "\n";
    return 2;
  }
  auto write_start = detail::Clock::now();
  seed::WriteBundle(output, training, options.max_image_size, sink.cloud);
  const auto write_ms = detail::Ms(write_start);
  std::cout << "gs-seed training=" << training.sparse.views.size()
            << " keyframes=" << training.selected.views.size() << " raw=" << stats.points
            << " seeds=" << sink.cloud.seeds.size() << " fallback=" << sink.cloud.fallback.size()
            << " select_ms=" << select_ms << " engine_ms=" << stats.total_ms
            << " fusion_ms=" << stats.fusion_ms << " output_ms=" << stats.output_ms
            << " write_ms=" << write_ms << " scratch_bytes=" << stats.scratch_bytes
            << " total_ms=" << detail::Ms(start) << "\n";
  return 0;
}
}  // namespace
#endif

int main(int argc, char** argv) {
  using namespace acmmp;
  try {
    if (argc == 1 || std::string(argv[1]) == "--help") {
      std::cout
          << "acmmp_reconstruct --input DIR --output NEW_DIR [--config YAML] [--cpu-threads "
             "N] [--gpu-streams N] [--gpu-memory-mb N] [--host-memory-mb N] [--profile "
             "dense|gs-seed|FILE] [--profile-file FILE] "
             "[--max-size N] "
             "[--device N] [--save-cost 0|1] [--priors DIR] [--fusion-mode 0|1] "
             "[--edge-aware-prior 0|1] [--low-light-clahe 0|1] [--use-external-prior 0|1] "
             "[--ext-edge-mask 0|1] [--ext-completion 0|1] [--ext-weight F] [--ext-apd 0|1] "
             "[--apd-taps 9|13|25] [--apd-trigger-cost F] [--apd-min-conf F] "
             "[--apd-plane-rel F] [--apd-num-anchors N] [--apd-max-radius N] "
             "[--apd-strong-var F] [--apd-center-weight F] [--ext-low-tex-var F] "
             "[--ext-cost-thresh F] [--ext-diffuse 0|1] [--ext-protect-converged 0|1] "
             "[--center-cross 0|1] [--adaptive-propagation 0|1] [--spherical-refinement 0|1]\n"
             "ACMMP DIR\n"
             "With --priors and no --config, use the indoor V5 preset (9-tap APD, "
             "1600 px, weighted fusion). Otherwise the general defaults use native "
             "resolution and F0.\n"
             "Prior protection defaults on for 9/13-tap APD and off otherwise.\n"
             "--max-size 0 keeps native resolution. Use 2..65535 to cap the long edge. "
             "At most four pyramid levels.\n";
      std::cout << "Default profile: dense. --profile FILE still selects a runtime tuning file.\n"
                   "Use --profile-file FILE with either profile or for reserved filenames.\n";
#ifdef ACMMP_HAS_GS_SEED
      std::cout
          << "gs-seed: [--gs-seed-keyframes N] [--gs-seed-sfm TXT_DIR] "
             "[--gs-seed-split JSON]\n"
             "Train-only COLMAP text in sparse/0, optional split.json. Select 56 frames "
             "at 960 px, or keep up to 60 at 1600 px. Outputs a v1 bundle without DMB maps.\n";
#else
      std::cout << "gs-seed is disabled in this build.\n";
#endif
      return argc == 1 ? 1 : 0;
    }
    std::map<std::string, std::string> args;
    bool legacy = argc == 2 && std::string(argv[1]).rfind("--", 0) != 0;
    if (legacy) {
      args["--input"] = argv[1];
      args["--output"] = std::string(argv[1]) + "/ACMMP";
    } else
      for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc || !args.emplace(argv[i], argv[i + 1]).second)
          throw std::invalid_argument(argv[i]);
      }
    auto get = [&](const char* key) {
      auto arg = args.extract(key);
      if (arg.empty()) throw std::invalid_argument(std::string("missing ") + key);
      return arg.mapped();
    };
    auto input = get("--input"), output = get("--output");
    Options options;
    if (std::filesystem::is_regular_file(std::filesystem::path(input) / "selection/selection.json"))
      options.top_k = 0;
    io::OutputOptions flags;
    PerformanceOptions performance;
    AccuracyOptions accuracy;
    flags.save_cost = legacy;
    std::filesystem::path priors_dir;
    if (args.count("--priors")) priors_dir = get("--priors");
    const auto profile = args.count("--profile") ? get("--profile") : "dense";
    const auto mode =
        profile == "gs-seed" ? ReconstructionProfile::kGsSeed : ReconstructionProfile::kDense;
    const bool tuning = mode == ReconstructionProfile::kDense && profile != "dense";
    if (mode == ReconstructionProfile::kGsSeed) {
#ifndef ACMMP_HAS_GS_SEED
      throw std::invalid_argument("rebuild with ACMMP_ENABLE_GS_SEED=ON");
#else
      if (args.count("--save-cost") && io::ParseFlag(args.at("--save-cost")))
        throw std::invalid_argument("gs-seed does not save cost maps");
#endif
    }
    const bool config = args.count("--config") != 0;
    if (config) {
      auto path = get("--config");
      if (path.empty()) throw std::invalid_argument("empty --config");
      io::LoadPatchMatchConfig(path, options, flags, performance, accuracy);
    } else if (!priors_dir.empty() || mode == ReconstructionProfile::kGsSeed) {
      io::LoadPatchMatchConfig({}, options, flags, performance, accuracy);
    }
    auto num = [&](const char* key, int& x) {
      if (args.count(key)) x = io::ParseInteger(get(key));
    };
    num("--cpu-threads", options.cpu_threads);
    num("--gpu-streams", options.gpu_streams);
    num("--gpu-memory-mb", options.gpu_memory_budget_mb);
    num("--host-memory-mb", options.host_memory_budget_mb);
    num("--device", options.device_id);
#ifdef ACMMP_HAS_GS_SEED
    const bool default_size = !config && !args.count("--max-size");
    seed::Settings settings;
    if (mode == ReconstructionProfile::kGsSeed) settings = seed::TakeSettings(args);
#endif
    num("--max-size", options.max_image_size);
    if (tuning) options.profile_path = profile;
    if (args.count("--profile-file")) {
      if (tuning) throw std::invalid_argument("duplicate runtime profile");
      options.profile_path = get("--profile-file");
      if (options.profile_path.empty()) throw std::invalid_argument("empty --profile-file");
    }
    if (args.count("--save-cost")) flags.save_cost = io::ParseFlag(get("--save-cost"));
    num("--fusion-mode", options.fusion_mode);
    if (args.count("--edge-aware-prior"))
      options.edge_aware_planar_prior = io::ParseFlag(get("--edge-aware-prior"));
    if (args.count("--low-light-clahe"))
      options.low_light_clahe = io::ParseFlag(get("--low-light-clahe"));
    if (args.count("--use-external-prior"))
      options.use_external_prior = io::ParseFlag(get("--use-external-prior"));
    if (args.count("--ext-edge-mask"))
      options.external_prior_edge_mask = io::ParseFlag(get("--ext-edge-mask"));
    if (args.count("--ext-completion"))
      options.external_prior_completion = io::ParseFlag(get("--ext-completion"));
    if (args.count("--ext-apd")) options.external_prior_apd = io::ParseFlag(get("--ext-apd"));
    num("--apd-taps", options.apd_taps);
    num("--apd-num-anchors", options.apd_num_anchors);
    num("--apd-max-radius", options.apd_max_radius);
    auto real = [&](const char* key, float& x) {
      if (args.count(key)) x = io::ParseFloat(get(key));
    };
    real("--ext-weight", options.external_prior_weight);
    real("--apd-trigger-cost", options.apd_trigger_cost);
    real("--apd-min-conf", options.apd_min_conf);
    real("--apd-plane-rel", options.apd_plane_rel);
    real("--apd-strong-var", options.apd_strong_var);
    real("--apd-center-weight", options.apd_center_weight);
    real("--ext-low-tex-var", options.external_prior_low_tex_var);
    real("--ext-cost-thresh", options.external_prior_cost_thresh);
    if (args.count("--ext-diffuse"))
      options.external_prior_diffuse = io::ParseFlag(get("--ext-diffuse"));
    if (args.count("--ext-protect-converged"))
      io::SetPriorProtection(options, io::ParseFlag(get("--ext-protect-converged")));
    if (args.count("--center-cross")) options.center_cross = io::ParseFlag(get("--center-cross"));
    if (args.count("--adaptive-propagation"))
      options.adaptive_propagation = io::ParseFlag(get("--adaptive-propagation"));
    if (args.count("--spherical-refinement"))
      options.spherical_refinement = io::ParseFlag(get("--spherical-refinement"));
    if (!args.empty()) throw std::invalid_argument(args.begin()->first);
    options.scratch_directory = output;
    performance.depth_metadata_only = !flags.save_depth && !flags.save_normal && !flags.save_cost;
    options.diagnostics_directory = output + "/intermediate";
    // Keep OpenCV serial without creating a one-worker TBB arena.
    cv::setNumThreads(0);
    detail::ValidateOptions(options);
    detail::ValidateAccuracyOptions(options, accuracy);
    const int threads =
        options.cpu_threads
            ? std::min(options.cpu_threads, int(std::max(1u, std::thread::hardware_concurrency())))
            : 4;
#ifdef ACMMP_HAS_GS_SEED
    if (mode == ReconstructionProfile::kGsSeed)
      return RunSeed(input, output, priors_dir, settings, options, performance, accuracy,
                     default_size, threads);
#endif
    const bool fusion_priors = io::UseFusionPriors(options, accuracy, priors_dir);
    auto data = io::LoadScene(input, threads, priors_dir, options.max_image_size);
    if (fusion_priors) io::AttachFusionPriors(data.scene, options);
    Reconstructor engine;
    Status status = engine.Initialize(options, performance, accuracy);
    if (!status) throw std::invalid_argument(status.message);
    io::ReconstructionWriter files(output, flags);
    std::filesystem::copy_file(std::filesystem::path(input) / "pair.txt",
                               std::filesystem::path(output) / "input_pairs.txt");
    Statistics stats;
    status = engine.Reconstruct(data.scene, files, stats);
    if (!status) {
      std::cerr << status.stage << " view=" << status.view_id << " error=" << int(status.code)
                << " " << status.message << "\n";
      return 2;
    }
    files.Finish(stats);
    files.WriteFusionSummary(options, accuracy, stats, stats.views.size());
    std::cout << stats.total_ms << " ms, " << stats.points << " points, " << stats.threads
              << " workers, " << stats.streams << " streams\n";
    return 0;
  } catch (const acmmp::Status& s) {
    std::cerr << s.stage << ": " << s.message << "\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
