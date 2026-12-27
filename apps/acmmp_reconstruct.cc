#include <algorithm>
#include <iostream>
#include <map>
#include <thread>

#include "patchmatch/apd_config.h"
int main(int argc, char** argv) {
  using namespace acmmp;
  try {
    if (argc == 1 || std::string(argv[1]) == "--help") {
      std::cout << "acmmp_reconstruct --input DIR --output NEW_DIR [--config YAML] [--cpu-threads "
                   "N] [--gpu-streams N] [--gpu-memory-mb N] [--host-memory-mb N] [--profile FILE] "
                   "[--max-size N] "
                   "[--device N] [--save-cost 0|1] [--priors DIR] [--fusion-mode 0|1] "
                   "[--edge-aware-prior 0|1] [--low-light-clahe 0|1] [--use-external-prior 0|1] "
                   "[--ext-edge-mask 0|1] [--ext-completion 0|1] [--ext-weight F] [--ext-apd 0|1] "
                   "[--apd-taps 9|13|25] [--apd-trigger-cost F] [--apd-min-conf F] "
                   "[--apd-plane-rel F] [--apd-num-anchors N] [--apd-max-radius N] "
                   "[--apd-strong-var F] [--apd-center-weight F] [--ext-low-tex-var F] "
                   "[--ext-cost-thresh F] [--ext-diffuse 0|1] [--ext-protect-converged 0|1] "
                   "[--center-cross 0|1] [--adaptive-propagation 0|1] [--spherical-refinement 0|1] "
                   "[--compact-protected-apd-update 0|1] [--joint-prior-penalty F] "
                   "[--adaptive-joint-score 0|1] [--high-coverage-conflict-depth-ratio F]\n"
                   "ACMMP DIR\n"
                   "Use 9 or 13 taps for soft-gated APD. 25 preserves legacy APD (default).\n"
                   "Prior protection defaults on for 9/13-tap APD and off otherwise.\n"
                   "--max-size 0 preserves input resolution (default). Use 2..65535 to cap "
                   "the long edge. At most four pyramid levels.\n";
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
    if (args.count("--config"))
      io::LoadPatchMatchConfig(get("--config"), options, flags, &performance, &accuracy);
    auto num = [&](const char* key, int& x) {
      if (args.count(key)) x = io::ParseInteger(get(key));
    };
    num("--cpu-threads", options.cpu_threads);
    num("--gpu-streams", options.gpu_streams);
    num("--gpu-memory-mb", options.gpu_memory_budget_mb);
    num("--host-memory-mb", options.host_memory_budget_mb);
    num("--device", options.device_id);
    num("--max-size", options.max_image_size);
    if (args.count("--profile")) options.profile_path = get("--profile");
    if (args.count("--save-cost")) flags.save_cost = io::ParseFlag(get("--save-cost"));
    std::filesystem::path priors_dir;
    if (args.count("--priors")) priors_dir = get("--priors");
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
    if (args.count("--ext-apd"))
      options.external_prior_apd = io::ParseFlag(get("--ext-apd"));
    if (args.count("--compact-protected-apd-update"))
      performance.compact_protected_apd_update =
          io::ParseFlag(get("--compact-protected-apd-update"));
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
    real("--joint-prior-penalty", accuracy.joint_prior_penalty);
    real("--high-coverage-conflict-depth-ratio", accuracy.high_coverage_conflict_depth_ratio);
    if (args.count("--adaptive-joint-score"))
      accuracy.adaptive_joint_score = io::ParseFlag(get("--adaptive-joint-score"));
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
    Reconstructor engine;
    Status status = engine.Initialize(options, performance, accuracy);
    if (!status) throw std::invalid_argument(status.message);
    const bool complete = options.fusion_mode == 1 && options.fusion.prior_completion;
    const bool fusion_priors = complete || accuracy.joint_prior_penalty > 0.f;
    if (accuracy.joint_prior_penalty > 0.f && priors_dir.empty())
      throw std::invalid_argument("joint_prior_penalty requires --priors DIR");
    if (complete && priors_dir.empty())
      throw std::invalid_argument("verified prior completion requires --priors DIR");
    if (options.use_external_prior && priors_dir.empty())
      std::cerr << "No --priors directory supplied. Matching without external priors.\n";
    if (!options.use_external_prior && !fusion_priors && !priors_dir.empty())
      std::cerr << "Priors supplied but disabled. Use --use-external-prior 1 for matching.\n";
    auto data = io::LoadScene(
        input,
        options.cpu_threads
            ? std::min(options.cpu_threads, int(std::max(1u, std::thread::hardware_concurrency())))
            : 4,
        priors_dir, options.max_image_size);
    if (fusion_priors) {
      options.fusion.priors.reserve(data.scene.views.size());
      for (const auto& v : data.scene.views) {
        const auto& p = v.prior;
        if (!p.depth || !p.confidence || (complete && (!p.normal || !p.edge)))
          throw std::invalid_argument("incomplete fusion priors for view " +
                                      std::to_string(v.view_id));
        options.fusion.priors.push_back(p);
      }
      status = engine.Initialize(options, performance, accuracy);
      if (!status) throw std::invalid_argument(status.message);
    }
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
    std::cout << stats.total_ms << " ms, " << stats.points << " points, " << stats.threads
              << " workers, " << stats.streams << " streams\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
