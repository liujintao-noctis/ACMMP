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
  bool use_ext_prior, ext_edge_mask, ext_completion;
  float ext_weight, ext_low_tex_var, ext_cost_thresh;
  float ext_depth_sigma_rel, ext_angle_sigma_rad, ext_depth_edge_rel, ext_completion_conf;
  const float4* ext_prior;
  const float4* ext_meta;
  bool has_initial_cost;
  int apd_max_radius, apd_num_anchors;
  float apd_strong_var, apd_center_weight, apd_plane_rel;
  const short2* apd_anchors;
  int apd_taps;
  float apd_trigger_cost, apd_min_conf;
  bool ext_diffuse;
  bool center_cross, adaptive_propagation, spherical_refinement;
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
  float4 *planes, *snapshot, *prior, *ext_prior, *ext_meta;
  float *cost, *previous, *snapshot_cost;
  UniformState* random;
  unsigned *selected, *mask;
  short2* apd_anchors;
};
}  // namespace acmmp::detail
