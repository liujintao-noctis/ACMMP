#pragma once
#include <atomic>
#include <chrono>
#include <functional>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <vector>

#include "acmmp/acmmp.h"
#include "cuda/backend.h"
#include "runtime/thread_pool.h"

namespace acmmp::detail {
using Clock = std::chrono::steady_clock;
inline double Ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
inline void Check(Status status) {
  if (!status) throw status;
}
inline void Cancelled(const std::atomic<bool>& flag) {
  if (flag) throw Status{Error::kCancelled, "cancelled", "pipeline"};
}
using Neighbors = std::vector<std::vector<int>>;
struct PassDependencies {
  std::vector<int> pending;
  Neighbors next;
  explicit PassDependencies(const Neighbors& refs, bool ordered);
};
struct Frame {
  Camera camera;
  Lens lens;
  cv::Mat color, gray;
};
struct Maps {
  cv::Mat packed, cost, depth;
};
struct DepthMapStore {
  std::vector<Maps> data;
  std::shared_ptr<void> backing;
  size_t resident_bytes = 0;
  DepthMapStore(const std::vector<Frame>&, const std::string& scratch, Statistics&);
};
void SelectViews(const SparseScene&, const SelectionOptions&, Scene&, SelectionReport&);
Scene SelectSeedSubset(const SparseScene&, int budget);
void ValidateCamera(const Camera&, uint32_t view_id, bool derive_depth = false);
void ValidateCameraAndImage(const Camera&, const ImageView&, uint32_t view_id,
                            bool derive_depth = false);
Neighbors ValidateScene(const Scene&, const Options&);
void ValidateOptions(const Options&);
void ValidateAccuracyOptions(const Options&, const AccuracyOptions&);
AccuracyOptions EffectiveAccuracy(const Options&, AccuracyOptions);
void ValidateJointPriors(const Scene&, const Options&);
Camera ScaleCamera(Camera cam, int edge);
Lens ToLens(const Camera& cam);
Prior BuildPlanarPrior(const Maps& maps, const Lens& lens, cv::Mat* mesh = nullptr,
                       const cv::Mat* gray = nullptr, const Options* options = nullptr);
void PackExternalPrior(const PriorView& prior, const Lens& lens, const Options& options,
                       std::vector<float>& planes, std::vector<float>& meta);
struct FusionStripPlan {
  int rows;
  size_t bytes;
  bool refine;
};
FusionStripPlan PlanFusionStrip(const Options&, int width, int height, size_t sources);
struct JointScoreSample {
  size_t positions = 0, eligible = 0, passed = 0;
  float support_cap = 1.f;
  std::vector<uint8_t> high_coverage;
};
// CLI diagnostics travel with the sink for this run. Keep the public
// Statistics layout and ResultSink vtable unchanged for SDK 3.0 clients.
struct ReportingSink : ResultSink {
  ApdStatistics apd;
  JointScoreSample sample;
};
// Optional CLI sink. The final depth store can be memory mapped, so references
// to these views expire at the end of the callback.
struct FusedMapsSink : ReportingSink {
  virtual void OnFused(const std::vector<Frame>&, const std::vector<Maps>&, ThreadPool&) = 0;
};
// SDK 3.0 replay binaries link the original fusion entry point directly.
void FuseDepthMaps(const std::vector<Frame>&, const std::vector<Maps>&, const Neighbors&,
                   const Options&, ThreadPool&, ResultSink&, Statistics&, const std::atomic<bool>&);
void FuseDepthMaps(const std::vector<Frame>&, const std::vector<Maps>&, const Neighbors&,
                   const Options&, ThreadPool&, ResultSink&, Statistics&, const std::atomic<bool>&,
                   const AccuracyOptions&, JointScoreSample* sample = nullptr);
void RunReconstruction(const Scene&, Options, ResultSink&, Statistics&, const std::atomic<bool>&,
                       const PerformanceOptions&);
void RunReconstruction(const Scene&, Options, ResultSink&, Statistics&, const std::atomic<bool>&,
                       const PerformanceOptions&, const AccuracyOptions&);
}  // namespace acmmp::detail
