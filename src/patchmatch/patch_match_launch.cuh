#pragma once
#include "patchmatch/patch_match_types.cuh"

namespace acmmp::detail {
struct UpdateLaunch {
  CudaTile block;
  size_t reference_shared_bytes = 0;
  bool supports_compact = false;  // Checked against device resources for this tile.
};

UpdateLaunch PlanPatchMatchLaunch(const Device&, const Options&, int width, int height,
                                  int min_sources, int max_sources, CudaUpdateConfig preferred);
// Returns the number of compact red/black update launches for this job.
int LaunchPatchMatch(Inputs* d, Buffers b, PatchMatchParams params, const Job& job, int iterations,
                     bool upsample, bool reject_unsupported, UpdateLaunch update, cudaStream_t s,
                     cudaEvent_t upsampled);
}  // namespace acmmp::detail
