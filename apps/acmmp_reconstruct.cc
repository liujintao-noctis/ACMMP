#include <iostream>
#include <map>
#include <thread>

#include "io/config_reader.h"
#include "io/scene_io.h"
int main(int argc, char** argv) {
  using namespace acmmp;
  try {
    if (argc == 1 || std::string(argv[1]) == "--help") {
      std::cout << "acmmp_reconstruct --input DIR --output NEW_DIR [--config YAML] [--cpu-threads "
                   "N] [--gpu-streams N] [--gpu-memory-mb N] [--profile FILE] [--max-size N] "
                   "[--device N] [--save-cost 1] [--priors DIR] [--fusion-mode 0|1] "
                   "[--edge-aware-prior 0|1] [--low-light-clahe 0|1] [--use-external-prior 0|1] "
                   "[--ext-edge-mask 0|1] [--ext-completion 0|1] [--ext-weight F] [--ext-apd 0|1]\nACMMP DIR\n"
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
    flags.save_cost = legacy;
    if (args.count("--config")) io::LoadReconstructionConfig(get("--config"), options, flags);
    auto num = [&](const char* key, int& x) {
      if (args.count(key)) x = io::ParseInteger(get(key));
    };
    num("--cpu-threads", options.cpu_threads);
    num("--gpu-streams", options.gpu_streams);
    num("--gpu-memory-mb", options.gpu_memory_budget_mb);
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
    if (args.count("--ext-weight"))
      options.external_prior_weight = std::stof(get("--ext-weight"));
    if (args.count("--ext-apd"))
      options.external_prior_apd = io::ParseFlag(get("--ext-apd"));
    if (!args.empty()) throw std::invalid_argument(args.begin()->first);
    options.scratch_directory = output;
    options.diagnostics_directory = output + "/intermediate";
    cv::setNumThreads(1);
    Reconstructor engine;
    Status status = engine.Initialize(options);
    if (!status) throw std::invalid_argument(status.message);
    auto data = io::LoadScene(
        input,
        options.cpu_threads
            ? std::min(options.cpu_threads, int(std::max(1u, std::thread::hardware_concurrency())))
            : 4,
        priors_dir, options.max_image_size);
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
