#pragma once
#include <cuda_runtime.h>

#include "cuda/backend.h"

namespace acmmp::detail {
struct CameraPair {
  float rotation[9], translation[3];
};

struct PatchMatchParams {
  int patch_size, num_images, radius_increment, top_k;
  float sigma_spatial, sigma_color, depth_min, depth_max;
  bool geom_consistency, planar_prior, hierarchy;
  unsigned long long seed;
  float4* reference;
  const CameraPair* pairs;
};
struct Inputs {
  Lens cameras[33];
  cudaTextureObject_t images[33], depths[33];
  CameraPair pairs[32];
};
// Persistent XORWOW state for uniform draws. cuRAND owns initialization
// and the sequence. The Box-Muller fields are used by its normal API.
struct UniformState {
  unsigned d;
  unsigned v[5];
};

struct Buffers {
  float4 *planes, *snapshot, *prior;
  float *cost, *previous, *snapshot_cost;
  UniformState* random;
  unsigned *selected, *mask;
};
}  // namespace acmmp::detail
