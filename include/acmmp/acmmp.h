#pragma once
#include <memory>

#include "acmmp/acmmp_types.h"
#include "acmmp/view_selection.h"

namespace acmmp {
// Serialized on the calling thread. Borrowed data expires upon return.
// Depth is camera Z (0 = invalid). Normals are interleaved world XYZ.
class ResultSink {
 public:
  virtual ~ResultSink() = default;
  virtual Status OnDepth(const DepthMap& map) = 0;
  virtual Status OnPoints(const Point* points, size_t count) = 0;
};
class Reconstructor {
 public:
  Reconstructor();
  ~Reconstructor();
  Reconstructor(const Reconstructor&) = delete;
  Reconstructor& operator=(const Reconstructor&) = delete;
  // All overloads use the same indoor fusion defaults in mode 1. Mode 0
  // does not apply joint scoring. The third overload customizes the score.
  Status Initialize(const Options& options);
  Status Initialize(const Options& options, const PerformanceOptions& performance);
  Status Initialize(const Options& options, const PerformanceOptions& performance,
                    const AccuracyOptions& accuracy);
  Status Reconstruct(const Scene& scene, ResultSink& sink, Statistics& statistics);
  Status Reconstruct(const Scene& scene, Result& result);
  // Cooperative cancellation. May be invoked from another thread.
  void Cancel();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace acmmp
