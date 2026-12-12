#include "cuda/backend.h"
namespace acmmp::detail {
Device Probe(int) { throw Status{Error::kNoDevice, "SDK built without CUDA", "device"}; }
std::unique_ptr<Backend> CreateBackend(const Options&, Statistics&, int, int, int,
                                       const LevelPlan&) {
  throw Status{Error::kNoDevice, "SDK built without CUDA", "device"};
}
}  // namespace acmmp::detail
