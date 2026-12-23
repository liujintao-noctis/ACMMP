#pragma once
#include "patchmatch/matching_cost.cuh"

namespace acmmp::detail {
template <bool CachedGray>
__device__ void RefinePlane(const cudaTextureObject_t* images,
                            const cudaTextureObject_t* depth_images, const Lens* cameras,
                            float4* plane_hypothesis, float* depth, float* cost,
                            curandState* rand_state, const float* view_weights,
                            const float weight_norm, float4* prior_planes,
                            unsigned int* plane_masks, float* restricted_cost,
                            unsigned int& support, const int2 p, const PatchMatchParams params,
                            const ReferenceTile& tile) {
  float perturbation = 0.02f;
  const int center = p.y * cameras[0].width + p.x;

  float gamma = 0.5f;
  float depth_sigma = (params.depth_max - params.depth_min) / 64.0f;
  float two_depth_sigma_squared = 2 * depth_sigma * depth_sigma;
  float angle_sigma = M_PI * (5.0f / 180.0f);
  float two_angle_sigma_squared = 2 * angle_sigma * angle_sigma;
  float beta = 0.18f;
  float depth_prior = 0.0f;

  float depth_rand;
  float4 plane_hypothesis_rand;
  if (params.planar_prior && plane_masks[center] > 0) {
    depth_prior = DepthFromPlane(cameras[0], prior_planes[center], p);
    depth_rand = curand_uniform(rand_state) * 6 * depth_sigma + (depth_prior - 3 * depth_sigma);
    plane_hypothesis_rand =
        GeneratePerturbedNormal<true>(cameras[0], p, prior_planes[center], rand_state, angle_sigma);
  } else {
    depth_rand =
        curand_uniform(rand_state) * (params.depth_max - params.depth_min) + params.depth_min;
    plane_hypothesis_rand = GenerateRandomNormal(cameras[0], p, rand_state, *depth);
  }

  const float lo = fmaxf(params.depth_min, (1 - perturbation) * (*depth));
  const float hi = fminf(params.depth_max, (1 + perturbation) * (*depth));
  float depth_perturbed = lo + curand_uniform(rand_state) * (hi - lo);
  float4 plane_hypothesis_perturbed =
      GeneratePerturbedNormal(cameras[0], p, *plane_hypothesis, rand_state, perturbation * M_PI);

  const int num_planes = 5;
  float depths[num_planes] = {depth_rand, *depth, depth_rand, *depth, depth_perturbed};
  float4 normals[num_planes] = {*plane_hypothesis, plane_hypothesis_rand, plane_hypothesis_rand,
                                plane_hypothesis_perturbed, *plane_hypothesis};

  for (int i = 0; i < num_planes; ++i) {
    float4 temp_plane_hypothesis = normals[i];
    temp_plane_hypothesis.w = PlaneOffsetAtDepth(cameras[0], p, depths[i], temp_plane_hypothesis);

    float temp_cost = 0.0f;
    unsigned int valid_views = 0;
    for (int j = 0; j < params.num_images - 1; ++j) {
      if (view_weights[j] > 0) {
        float ncc =
            BilateralNccCost<CachedGray>(images[0], cameras[0], images[j + 1], cameras[j + 1],
                                         j + 1, p, temp_plane_hypothesis, params, tile);
        if (ncc < 2.f) SetViewBit(valid_views, j);
        if (params.geom_consistency) {
          temp_cost += view_weights[j] *
                       (ncc + 0.2f * GeometricConsistencyCost<true>(depth_images[j + 1], cameras[0],
                                                                    cameras[j + 1],
                                                                    temp_plane_hypothesis, p));
        } else {
          temp_cost += view_weights[j] * ncc;
        }
      }
    }
    temp_cost /= weight_norm;

    const float depth_before = DepthFromPlane<true>(cameras[0], temp_plane_hypothesis, p);

    if (params.planar_prior && plane_masks[center] > 0) {
      float depth_diff = depths[i] - depth_prior;
      float angle_cos = Vec3DotVec3(prior_planes[center], temp_plane_hypothesis);
      float angle_diff = acosf(fminf(1.f, fmaxf(-1.f, angle_cos)));
      float prior = gamma + exp(-depth_diff * depth_diff / two_depth_sigma_squared) *
                                exp(-angle_diff * angle_diff / two_angle_sigma_squared);
      float restricted_temp_cost = exp(-temp_cost * temp_cost / beta) * prior;
      if (depth_before >= params.depth_min && depth_before <= params.depth_max &&
          restricted_temp_cost > *restricted_cost) {
        *depth = depth_before;
        *plane_hypothesis = temp_plane_hypothesis;
        *cost = temp_cost;
        support = valid_views;
        *restricted_cost = restricted_temp_cost;
      }
    } else {
      if (depth_before >= params.depth_min && depth_before <= params.depth_max &&
          temp_cost < *cost) {
        *depth = depth_before;
        *plane_hypothesis = temp_plane_hypothesis;
        *cost = temp_cost;
        support = valid_views;
      }
    }
  }
}

}  // namespace acmmp::detail
