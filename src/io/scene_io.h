#pragma once
#include <filesystem>
#include <fstream>
#include <opencv2/core.hpp>

#include "core/reconstruction_internal.h"
namespace acmmp::io {
namespace fs = std::filesystem;
struct SceneInput {
  Scene scene;
  std::vector<cv::Mat> pixels;
  std::vector<cv::Mat> prior_depths, prior_normals, prior_confs, prior_edges;
};
struct OutputOptions {
  bool save_depth = true, save_normal = true, save_cost = false, save_point_cloud = true;
};
Scene ReadViewPairs(const fs::path&);
Camera ReadCameraFile(const fs::path& scene, uint32_t id);
fs::path ImagePath(const fs::path& scene, uint32_t id);
SceneInput LoadSelectedScene(const fs::path& path, Scene views, int threads,
                             const fs::path& priors_dir, int max_edge,
                             bool load_prior_normals = true);
cv::Mat ReadPriorEdge(const fs::path&, cv::Size native, cv::Size target);
// max_edge aligns images and priors for the public View contract. Without
// priors the pyramid owns resizing, preserving the original sampling order.
SceneInput LoadScene(const fs::path&, int threads, const fs::path& priors_dir = {},
                     int max_edge = 0, bool load_prior_normals = true);
bool UseFusionPriors(const Options&, const AccuracyOptions&, const fs::path& priors_dir);
void AttachFusionPriors(const Scene&, Options&);
class ReconstructionWriter : public detail::ReportingSink {
 public:
  ReconstructionWriter(fs::path out, OutputOptions flags);
  Status OnDepth(const DepthMap&) override;
  Status OnPoints(const Point*, size_t) override;
  void Finish(const Statistics&);
  void WriteFusionSummary(const Options&, const AccuracyOptions&, const Statistics&,
                          size_t cost_views) const;

 private:
  fs::path dir_;
  OutputOptions flags_;
  std::ofstream ply_, index_;
  std::streampos count_pos_{};
  size_t count_ = 0;
};
}  // namespace acmmp::io
