#pragma once

#include <filesystem>
#include <string>

#include "core/seed_cloud.h"

namespace acmmp::seed {
namespace fs = std::filesystem;

struct Settings {
  int keyframes = 0;
  fs::path sfm, split;
};

struct TrainingSet {
  std::string name, split_hash;
  std::vector<std::string> validation;
  SparseScene sparse;
  std::vector<fs::path> images;
  std::vector<std::string> hashes;
  std::vector<std::array<uint8_t, 3>> colors;
  std::vector<float> errors;
  std::vector<int64_t> offsets{0};
  std::vector<int32_t> keypoints;
  Scene selected;
};

std::string FileDigest(const fs::path& path);
TrainingSet ReadTrainingSet(const fs::path& input, const Settings& settings, int threads);
void WritePriorScene(const fs::path& input, const fs::path& output, const TrainingSet& data);
void WriteSeedPly(const fs::path& path, const std::vector<SeedPoint>& points);
void WriteBundle(const fs::path& output, const TrainingSet& data, int edge, const SeedCloud& cloud);

SeedCloud ProcessFused(const TrainingSet& data, std::vector<Point> points,
                       std::vector<SeedMap> maps, detail::ThreadPool& pool);

class SeedSink final : public detail::FusedMapsSink {
 public:
  explicit SeedSink(const TrainingSet& data) : data_(data) {}
  Status OnDepth(const DepthMap&) override { return {}; }
  Status OnPoints(const Point* points, size_t count) override;
  void OnFused(const std::vector<detail::Frame>& frames, const std::vector<detail::Maps>& maps,
               detail::ThreadPool& pool) override;
  SeedCloud cloud;

 private:
  const TrainingSet& data_;
  std::vector<Point> points_;
};
}  // namespace acmmp::seed
