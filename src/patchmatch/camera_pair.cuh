#pragma once
#include "patchmatch/patch_match_types.cuh"

namespace acmmp::detail {

// This is executed once for each source slot. Keep the device arithmetic used
// by the per-hypothesis computation, including its order of operations.
__global__ void PrepareCameraPairs(Inputs* inputs, int sources) {
  int i = threadIdx.x;
  if (i >= sources) return;
  const auto& ref_camera = inputs->cameras[0];
  const auto& src_camera = inputs->cameras[i + 1];
  auto& pair = inputs->pairs[i];
  float ref_C[3];
  float src_C[3];
  ref_C[0] = -(ref_camera.R[0] * ref_camera.t[0] + ref_camera.R[3] * ref_camera.t[1] +
               ref_camera.R[6] * ref_camera.t[2]);
  ref_C[1] = -(ref_camera.R[1] * ref_camera.t[0] + ref_camera.R[4] * ref_camera.t[1] +
               ref_camera.R[7] * ref_camera.t[2]);
  ref_C[2] = -(ref_camera.R[2] * ref_camera.t[0] + ref_camera.R[5] * ref_camera.t[1] +
               ref_camera.R[8] * ref_camera.t[2]);
  src_C[0] = -(src_camera.R[0] * src_camera.t[0] + src_camera.R[3] * src_camera.t[1] +
               src_camera.R[6] * src_camera.t[2]);
  src_C[1] = -(src_camera.R[1] * src_camera.t[0] + src_camera.R[4] * src_camera.t[1] +
               src_camera.R[7] * src_camera.t[2]);
  src_C[2] = -(src_camera.R[2] * src_camera.t[0] + src_camera.R[5] * src_camera.t[1] +
               src_camera.R[8] * src_camera.t[2]);

  auto& R_relative = pair.rotation;
  float C_relative[3];
  auto& t_relative = pair.translation;
  R_relative[0] = src_camera.R[0] * ref_camera.R[0] + src_camera.R[1] * ref_camera.R[1] +
                  src_camera.R[2] * ref_camera.R[2];
  R_relative[1] = src_camera.R[0] * ref_camera.R[3] + src_camera.R[1] * ref_camera.R[4] +
                  src_camera.R[2] * ref_camera.R[5];
  R_relative[2] = src_camera.R[0] * ref_camera.R[6] + src_camera.R[1] * ref_camera.R[7] +
                  src_camera.R[2] * ref_camera.R[8];
  R_relative[3] = src_camera.R[3] * ref_camera.R[0] + src_camera.R[4] * ref_camera.R[1] +
                  src_camera.R[5] * ref_camera.R[2];
  R_relative[4] = src_camera.R[3] * ref_camera.R[3] + src_camera.R[4] * ref_camera.R[4] +
                  src_camera.R[5] * ref_camera.R[5];
  R_relative[5] = src_camera.R[3] * ref_camera.R[6] + src_camera.R[4] * ref_camera.R[7] +
                  src_camera.R[5] * ref_camera.R[8];
  R_relative[6] = src_camera.R[6] * ref_camera.R[0] + src_camera.R[7] * ref_camera.R[1] +
                  src_camera.R[8] * ref_camera.R[2];
  R_relative[7] = src_camera.R[6] * ref_camera.R[3] + src_camera.R[7] * ref_camera.R[4] +
                  src_camera.R[8] * ref_camera.R[5];
  R_relative[8] = src_camera.R[6] * ref_camera.R[6] + src_camera.R[7] * ref_camera.R[7] +
                  src_camera.R[8] * ref_camera.R[8];
  C_relative[0] = (ref_C[0] - src_C[0]);
  C_relative[1] = (ref_C[1] - src_C[1]);
  C_relative[2] = (ref_C[2] - src_C[2]);
  t_relative[0] = src_camera.R[0] * C_relative[0] + src_camera.R[1] * C_relative[1] +
                  src_camera.R[2] * C_relative[2];
  t_relative[1] = src_camera.R[3] * C_relative[0] + src_camera.R[4] * C_relative[1] +
                  src_camera.R[5] * C_relative[2];
  t_relative[2] = src_camera.R[6] * C_relative[0] + src_camera.R[7] * C_relative[1] +
                  src_camera.R[8] * C_relative[2];
}

__device__ void ComputeHomography(const Lens& ref_camera, const Lens& src_camera,
                                  const CameraPair& pair, const float4 plane_hypothesis, float* H) {
  const auto& R_relative = pair.rotation;
  const auto& t_relative = pair.translation;
  H[0] = R_relative[0] - t_relative[0] * plane_hypothesis.x / plane_hypothesis.w;
  H[1] = R_relative[1] - t_relative[0] * plane_hypothesis.y / plane_hypothesis.w;
  H[2] = R_relative[2] - t_relative[0] * plane_hypothesis.z / plane_hypothesis.w;
  H[3] = R_relative[3] - t_relative[1] * plane_hypothesis.x / plane_hypothesis.w;
  H[4] = R_relative[4] - t_relative[1] * plane_hypothesis.y / plane_hypothesis.w;
  H[5] = R_relative[5] - t_relative[1] * plane_hypothesis.z / plane_hypothesis.w;
  H[6] = R_relative[6] - t_relative[2] * plane_hypothesis.x / plane_hypothesis.w;
  H[7] = R_relative[7] - t_relative[2] * plane_hypothesis.y / plane_hypothesis.w;
  H[8] = R_relative[8] - t_relative[2] * plane_hypothesis.z / plane_hypothesis.w;

  float tmp[9];
  tmp[0] = H[0] / ref_camera.K[0];
  tmp[1] = H[1] / ref_camera.K[4];
  tmp[2] =
      -H[0] * ref_camera.K[2] / ref_camera.K[0] - H[1] * ref_camera.K[5] / ref_camera.K[4] + H[2];
  tmp[3] = H[3] / ref_camera.K[0];
  tmp[4] = H[4] / ref_camera.K[4];
  tmp[5] =
      -H[3] * ref_camera.K[2] / ref_camera.K[0] - H[4] * ref_camera.K[5] / ref_camera.K[4] + H[5];
  tmp[6] = H[6] / ref_camera.K[0];
  tmp[7] = H[7] / ref_camera.K[4];
  tmp[8] =
      -H[6] * ref_camera.K[2] / ref_camera.K[0] - H[7] * ref_camera.K[5] / ref_camera.K[4] + H[8];

  H[0] = src_camera.K[0] * tmp[0] + src_camera.K[2] * tmp[6];
  H[1] = src_camera.K[0] * tmp[1] + src_camera.K[2] * tmp[7];
  H[2] = src_camera.K[0] * tmp[2] + src_camera.K[2] * tmp[8];
  H[3] = src_camera.K[4] * tmp[3] + src_camera.K[5] * tmp[6];
  H[4] = src_camera.K[4] * tmp[4] + src_camera.K[5] * tmp[7];
  H[5] = src_camera.K[4] * tmp[5] + src_camera.K[5] * tmp[8];
  H[6] = src_camera.K[8] * tmp[6];
  H[7] = src_camera.K[8] * tmp[7];
  H[8] = src_camera.K[8] * tmp[8];
}

__device__ float2 WarpPixelToSource(const float* H, const int2 p) {
  float z = H[6] * p.x + H[7] * p.y + H[8];
  return make_float2((H[0] * p.x + H[1] * p.y + H[2]) / z, (H[3] * p.x + H[4] * p.y + H[5]) / z);
}

}  // namespace acmmp::detail
