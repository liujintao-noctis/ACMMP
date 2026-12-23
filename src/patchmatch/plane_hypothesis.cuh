#pragma once
#include <curand_kernel.h>

#include <type_traits>

#include "patchmatch/patch_match_types.cuh"

namespace acmmp::detail {
static_assert(std::is_same_v<decltype(curandState::d), decltype(UniformState::d)>,
              "UniformState::d must match curandState::d");
static_assert(sizeof(curandState::v) == sizeof(UniformState::v) &&
                  std::is_same_v<decltype(curandState::v), decltype(UniformState::v)>,
              "UniformState::v must match curandState::v");
__device__ __forceinline__ curandState LoadUniformState(const UniformState& packed) {
  curandState state{};
  state.d = packed.d;
#pragma unroll
  for (int i = 0; i < 5; ++i) state.v[i] = packed.v[i];
  return state;
}

__device__ __forceinline__ void SaveUniformState(const curandState& state, UniformState& packed) {
  packed.d = state.d;
#pragma unroll
  for (int i = 0; i < 5; ++i) packed.v[i] = state.v[i];
}

__device__ void SortSmallArray(float* d, int n) {
  int j;
  for (int i = 1; i < n; i++) {
    float tmp = d[i];
    for (j = i; j >= 1 && tmp < d[j - 1]; j--) d[j] = d[j - 1];
    d[j] = tmp;
  }
}

__device__ int FindMinCostIndex(const float* costs, const int n) {
  float min_cost = costs[0];
  int min_cost_idx = 0;
  for (int idx = 1; idx < n; ++idx) {
    if (costs[idx] <= min_cost) {
      min_cost = costs[idx];
      min_cost_idx = idx;
    }
  }
  return min_cost_idx;
}

__device__ int FindMaxCostIndex(const float* costs, const int n) {
  float max_cost = costs[0];
  int max_cost_idx = 0;
  for (int idx = 1; idx < n; ++idx) {
    if (costs[idx] >= max_cost) {
      max_cost = costs[idx];
      max_cost_idx = idx;
    }
  }
  return max_cost_idx;
}

__device__ void SetViewBit(unsigned int& input, const unsigned int n) {
  input |= (unsigned int)(1u << n);
}

__device__ int IsViewSet(unsigned int input, const unsigned int n) { return (input >> n) & 1; }

__device__ void Mat33DotVec3(const float mat[9], const float4 vec, float4* result) {
  result->x = mat[0] * vec.x + mat[1] * vec.y + mat[2] * vec.z;
  result->y = mat[3] * vec.x + mat[4] * vec.y + mat[5] * vec.z;
  result->z = mat[6] * vec.x + mat[7] * vec.y + mat[8] * vec.z;
}

__device__ float Vec3DotVec3(const float4 vec1, const float4 vec2) {
  return vec1.x * vec2.x + vec1.y * vec2.y + vec1.z * vec2.z;
}

template <bool PriorSeed = false>
__device__ void NormalizeVec3(float4* vec) {
  float normSquared;
  if constexpr (PriorSeed) {
    // Preserve the original Prior refinement's rounded x-square and its two FMAs.
    const float xy = __fmaf_rn(vec->y, vec->y, __fmul_rn(vec->x, vec->x));
    normSquared = __fmaf_rn(vec->z, vec->z, xy);
  } else {
    normSquared = vec->x * vec->x + vec->y * vec->y + vec->z * vec->z;
  }
  const float inverse_sqrt = rsqrtf(normSquared);
  vec->x *= inverse_sqrt;
  vec->y *= inverse_sqrt;
  vec->z *= inverse_sqrt;
}

__device__ bool TransformPDFToCDF(float* probs, const int num_probs) {
  float prob_sum = 0.0f;
  for (int i = 0; i < num_probs; ++i) {
    prob_sum += probs[i];
  }
  if (!(prob_sum > 0)) return false;
  const float inv_prob_sum = 1.0f / prob_sum;

  float cum_prob = 0.0f;
  for (int i = 0; i < num_probs; ++i) {
    const float prob = probs[i] * inv_prob_sum;
    cum_prob += prob;
    probs[i] = cum_prob;
  }
  return true;
}

__device__ void BackprojectToCamera(const Lens camera, const int2 p, const float depth, float* X) {
  X[0] = depth * (p.x - camera.K[2]) / camera.K[0];
  X[1] = depth * (p.y - camera.K[5]) / camera.K[4];
  X[2] = depth;
}

__device__ float4 GetViewDirection(const Lens camera, const int2 p, const float depth) {
  float X[3];
  BackprojectToCamera(camera, p, depth, X);
  float norm = sqrt(X[0] * X[0] + X[1] * X[1] + X[2] * X[2]);

  float4 view_direction;
  view_direction.x = X[0] / norm;
  view_direction.y = X[1] / norm;
  view_direction.z = X[2] / norm;
  view_direction.w = 0;
  return view_direction;
}

__device__ float PlaneOffsetAtDepth(const Lens camera, const int2 p, const float depth,
                                    const float4 normal) {
  float X[3];
  BackprojectToCamera(camera, p, depth, X);
  return -(normal.x * X[0] + normal.y * X[1] + normal.z * X[2]);
}

__device__ float SpatialGauss(float x1, float y1, float x2, float y2, float sigma, float mu = 0.0) {
  float dis = pow(x1 - x2, 2) + pow(y1 - y2, 2) - mu;
  return exp(-1.0 * dis / (2 * sigma * sigma));
}

__device__ float RangeGauss(float x, float sigma, float mu = 0.0) {
  float x_p = x - mu;
  return exp(-1.0 * (x_p * x_p) / (2 * sigma * sigma));
}

template <bool Refinement = false>
__device__ float DepthFromPlane(const Lens camera, const float4 plane_hypothesis, const int2 p) {
  if constexpr (Refinement) {
    // The refinement path rounds the z term before summing it with x-y.
    const float dx = p.x - camera.K[2];
    const float dy = (camera.K[0] / camera.K[4]) * (p.y - camera.K[5]);
    const float xy = __fmaf_rn(dy, plane_hypothesis.y, __fmul_rn(dx, plane_hypothesis.x));
    const float z = __fmul_rn(camera.K[0], plane_hypothesis.z);
    return -plane_hypothesis.w * camera.K[0] / __fadd_rn(xy, z);
  }
  return -plane_hypothesis.w * camera.K[0] /
         ((p.x - camera.K[2]) * plane_hypothesis.x +
          (camera.K[0] / camera.K[4]) * (p.y - camera.K[5]) * plane_hypothesis.y +
          camera.K[0] * plane_hypothesis.z);
}

__device__ float4 GenerateRandomNormal(const Lens camera, const int2 p, curandState* rand_state,
                                       const float depth) {
  float4 normal;
  float q1 = 1.0f;
  float q2 = 1.0f;
  float s = 2.0f;
  while (s >= 1.0f) {
    q1 = 2.0f * curand_uniform(rand_state) - 1.0f;
    q2 = 2.0f * curand_uniform(rand_state) - 1.0f;
    s = q1 * q1 + q2 * q2;
  }
  const float sq = sqrt(1.0f - s);
  normal.x = 2.0f * q1 * sq;
  normal.y = 2.0f * q2 * sq;
  normal.z = 1.0f - 2.0f * s;
  normal.w = 0;

  float4 view_direction = GetViewDirection(camera, p, depth);
  float dot_product =
      normal.x * view_direction.x + normal.y * view_direction.y + normal.z * view_direction.z;
  if (dot_product > 0.0f) {
    normal.x = -normal.x;
    normal.y = -normal.y;
    normal.z = -normal.z;
  }
  NormalizeVec3(&normal);
  return normal;
}

template <bool PriorSeed = false>
__device__ float4 GeneratePerturbedNormal(const Lens camera, const int2 p, const float4 normal,
                                          curandState* rand_state, const float perturbation) {
  float4 view_direction = GetViewDirection(camera, p, 1.0f);

  const float a1 = (curand_uniform(rand_state) - 0.5f) * perturbation;
  const float a2 = (curand_uniform(rand_state) - 0.5f) * perturbation;
  const float a3 = (curand_uniform(rand_state) - 0.5f) * perturbation;

  const float sin_a1 = sin(a1);
  const float sin_a2 = sin(a2);
  const float sin_a3 = sin(a3);
  const float cos_a1 = cos(a1);
  const float cos_a2 = cos(a2);
  const float cos_a3 = cos(a3);

  float R[9];
  R[0] = cos_a2 * cos_a3;
  R[1] = cos_a3 * sin_a1 * sin_a2 - cos_a1 * sin_a3;
  R[2] = sin_a1 * sin_a3 + cos_a1 * cos_a3 * sin_a2;
  R[3] = cos_a2 * sin_a3;
  R[4] = cos_a1 * cos_a3 + sin_a1 * sin_a2 * sin_a3;
  R[5] = cos_a1 * sin_a2 * sin_a3 - cos_a3 * sin_a1;
  R[6] = -sin_a2;
  R[7] = cos_a2 * sin_a1;
  R[8] = cos_a1 * cos_a2;

  float4 normal_perturbed{};
  Mat33DotVec3(R, normal, &normal_perturbed);

  if (Vec3DotVec3(normal_perturbed, view_direction) >= 0.0f) {
    normal_perturbed = normal;
  }

  NormalizeVec3<PriorSeed>(&normal_perturbed);
  return normal_perturbed;
}

__device__ float4 GenerateRandomPlaneHypothesis(const Lens camera, const int2 p,
                                                curandState* rand_state, const float depth_min,
                                                const float depth_max) {
  float depth = curand_uniform(rand_state) * (depth_max - depth_min) + depth_min;
  float4 plane_hypothesis = GenerateRandomNormal(camera, p, rand_state, depth);
  plane_hypothesis.w = PlaneOffsetAtDepth(camera, p, depth, plane_hypothesis);
  return plane_hypothesis;
}

}  // namespace acmmp::detail
