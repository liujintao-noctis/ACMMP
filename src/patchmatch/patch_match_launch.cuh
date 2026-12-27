#pragma once
#include "patchmatch/patch_match_types.cuh"

namespace acmmp::detail {
struct UpdateLaunch {
  CudaTile block;
  size_t reference_shared_bytes = 0;
  bool compact_protected_apd_update = false;
};

UpdateLaunch PlanPatchMatchLaunch(const Device&, const Options&, int width, int height,
                                  int min_sources, int max_sources, CudaUpdateConfig preferred);
void LaunchPatchMatch(Inputs* d, Buffers b, PatchMatchParams params, const Job& job, int iterations,
                      bool upsample, bool reject_unsupported, UpdateLaunch update, cudaStream_t s,
                      cudaEvent_t upsampled);
}  // namespace acmmp::detail
