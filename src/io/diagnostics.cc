#include "io/diagnostics.h"

#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace acmmp::detail {
namespace fs = std::filesystem;
void WriteMap(const fs::path& file, const Camera& c, int channels, const float* data) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(file, std::ios::binary);
  const uint32_t header[] = {1, c.height, c.width, uint32_t(channels)};
  out.write(reinterpret_cast<const char*>(header), sizeof(header));
  out.write(reinterpret_cast<const char*>(data),
            size_t(c.width) * c.height * channels * sizeof(float));
  out.close();
}
void DumpStage(const fs::path& root, int level, int round, uint32_t id, const Camera& camera,
               const cv::Mat& packed, const cv::Mat& cost) {
  auto dir = root / ("level_" + std::to_string(level)) / ("round_" + std::to_string(round)) /
             std::to_string(id);
  fs::create_directories(dir);
  cv::Mat depth, normal;
  cv::extractChannel(packed, depth, 3);
  cv::cvtColor(packed, normal, cv::COLOR_BGRA2BGR);
  WriteMap(dir / "depths.dmb", camera, 1, depth.ptr<float>());
  WriteMap(dir / "normals.dmb", camera, 3, normal.ptr<float>());
  WriteMap(dir / "costs.dmb", camera, 1, cost.ptr<float>());
}
void DumpMesh(const fs::path& root, int level, uint32_t id, const cv::Mat& mesh) {
  auto dir = root / ("level_" + std::to_string(level)) / "triangulation";
  fs::create_directories(dir);
  if (!cv::imwrite((dir / (std::to_string(id) + ".png")).string(), mesh))
    throw Status{Error::kIo, "mesh output failed", "prior", id};
}
}  // namespace acmmp::detail
