#include <mutex>

#include "core/reconstruction_internal.h"
#include "sdk/status_boundary.h"
namespace acmmp {
namespace {
class ResultCollector final : public ResultSink {
  Result& out_;

 public:
  explicit ResultCollector(Result& result) : out_(result) {}
  Status OnDepth(const DepthMap& map) override {
    out_.maps.push_back(map);
    return {};
  }
  Status OnPoints(const Point* p, size_t n) override {
    out_.points.insert(out_.points.end(), p, p + n);
    return {};
  }
};
}  // namespace
class Reconstructor::Impl {
 public:
  Options options;
  PerformanceOptions performance;
  AccuracyOptions accuracy;
  bool initialized = false;
  std::mutex mutex;
  std::atomic<bool> cancel{false};
};
Reconstructor::Reconstructor() : impl_(std::make_unique<Impl>()) {}
Reconstructor::~Reconstructor() = default;
Status Reconstructor::Initialize(const Options& o) {
  return Initialize(o, PerformanceOptions{}, AccuracyOptions{});
}
Status Reconstructor::Initialize(const Options& o, const PerformanceOptions& performance) {
  return Initialize(o, performance, AccuracyOptions{});
}
Status Reconstructor::Initialize(const Options& o, const PerformanceOptions& performance,
                                 const AccuracyOptions& accuracy) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock) return {Error::kBusy, "reconstruction running", "initialize"};
  impl_->initialized = false;
  return detail::InvokeSdk("initialize", [&] {
    detail::ValidateOptions(o);
    detail::ValidateAccuracyOptions(o, accuracy);
    if (performance.final_patchmatch_iterations < 0 ||
        performance.final_patchmatch_iterations > 1000 ||
        performance.final_geometric_iterations < -1 ||
        performance.final_geometric_iterations > 1000)
      throw Status{Error::kInvalidArgument, "invalid final iteration budget", "initialize"};
    impl_->options = o;
    impl_->performance = performance;
    impl_->accuracy = accuracy;
    impl_->initialized = true;
  });
}
Status Reconstructor::Reconstruct(const Scene& scene, ResultSink& sink, Statistics& stats) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock) return {Error::kBusy, "reconstruction running", "reconstruct"};
  stats = {};
  if (!impl_->initialized) return {Error::kNotInitialized, "call Initialize first", "reconstruct"};
  impl_->cancel = false;
  auto start = detail::Clock::now();
  auto s = detail::InvokeSdk("pipeline", [&] {
    detail::RunReconstruction(scene, impl_->options, sink, stats, impl_->cancel, impl_->performance,
                              impl_->accuracy);
  });
  stats.total_ms = detail::Ms(start);
  return s;
}
Status Reconstructor::Reconstruct(const Scene& scene, Result& result) {
  result = {};
  ResultCollector sink(result);
  auto status = Reconstruct(scene, sink, result.statistics);
  if (!status) result = {};
  return status;
}
void Reconstructor::Cancel() { impl_->cancel = true; }
}  // namespace acmmp
