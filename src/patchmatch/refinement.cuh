#pragma once
#include "patchmatch/matching_cost.cuh"
#include "patchmatch/refinement_math.h"

namespace acmmp::detail {
__device__ float LocalDepthRadius(const Lens* cameras, int2 p, float depth,
                                  const PatchMatchParams& params, const float* weights) {
  const float u = (p.x - cameras[0].K[2]) / cameras[0].K[0];
  const float v = (p.y - cameras[0].K[5]) / cameras[0].K[4];
  float mass = 0.f, motion = 0.f;
  for (int j = 0; j < params.num_images - 1; ++j) {
    if (weights[j] <= 0.f) continue;
    const auto& pair = params.pairs[j];
    const float* r = pair.rotation;
    const auto& c = cameras[j + 1];
    float sensitivity = ProjectionSensitivitySquared(
        r[0] * u + r[1] * v + r[2], r[3] * u + r[4] * v + r[5], r[6] * u + r[7] * v + r[8],
        pair.translation, c.K[0], c.K[4], depth);
    if (!(sensitivity > 0.f && isfinite(sensitivity))) continue;
    mass += weights[j];
    motion += weights[j] * sensitivity;
  }
  // Only narrow the search when the selected views constrain depth.
  const float limit = .02f * depth;
  const float pixels = params.geom_consistency ? .75f : 1.5f;
  return motion > 0.f ? fminf(limit, pixels * sqrtf(mass / motion)) : limit;
}

__device__ __forceinline__ float ExtPriorFactor(float alpha, float ext_z, float4 ext_plane,
                                                float cand_z, float4 cand_plane,
                                                const PatchMatchParams& params) {
  const float sigma_d = fmaxf(1e-4f, params.ext_depth_sigma_rel * ext_z);
  const float sigma_a = params.ext_angle_sigma_rad;
  const float dz = cand_z - ext_z;
  const float angle_cos = Vec3DotVec3(ext_plane, cand_plane);
  const float angle = acosf(fminf(1.f, fmaxf(-1.f, angle_cos)));
  const float g =
      expf(-0.5f * ((dz * dz) / (sigma_d * sigma_d) + (angle * angle) / (sigma_a * sigma_a)));
  return (1.f - alpha) + alpha * (0.25f + 0.75f * g);
}

template <bool CachedGray, bool UseExtPrior = false, int ApdTaps = 0, bool Extended = false,
          bool CompactProtected = false>
__device__ void RefinePlane(const cudaTextureObject_t* images,
                            const cudaTextureObject_t* depth_images, const Lens* cameras,
                            float4* plane_hypothesis, float* depth, MatchScore* best,
                            curandState* rand_state, const float* view_weights,
                            const float weight_norm, float4* prior_planes,
                            unsigned int* plane_masks, float* restricted_cost,
                            unsigned int& support, const int2 p, const PatchMatchParams params,
                            const ReferenceTile& tile, bool protect_converged, float ext_alpha,
                            float ext_z, float4 ext_plane) {
  const bool protect = (CompactProtected && !Extended) || (UseExtPrior && protect_converged);
  constexpr bool fast_stencil = Extended && CompactProtected;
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
  const bool use_delaunay = !CompactProtected && params.planar_prior && plane_masks[center] > 0;
  const bool use_ext = UseExtPrior && ext_alpha > 0.02f;
  if (use_delaunay) {
    depth_prior = DepthFromPlane(cameras[0], prior_planes[center], p);
    depth_rand = curand_uniform(rand_state) * 6 * depth_sigma + (depth_prior - 3 * depth_sigma);
    plane_hypothesis_rand =
        GeneratePerturbedNormal<true>(cameras[0], p, prior_planes[center], rand_state, angle_sigma);
  } else if constexpr (UseExtPrior) {
    if (use_ext) {
      const float ext_sigma_d = fmaxf(1e-4f, params.ext_depth_sigma_rel * ext_z);
      depth_rand = fminf(
          params.depth_max,
          fmaxf(params.depth_min, ext_z + (curand_uniform(rand_state) - 0.5f) * 4.f * ext_sigma_d));
      plane_hypothesis_rand =
          GeneratePerturbedNormal(cameras[0], p, ext_plane, rand_state, params.ext_angle_sigma_rad);
    } else {
      depth_rand =
          curand_uniform(rand_state) * (params.depth_max - params.depth_min) + params.depth_min;
      plane_hypothesis_rand = GenerateRandomNormal(cameras[0], p, rand_state, *depth);
    }
  } else {
    depth_rand =
        curand_uniform(rand_state) * (params.depth_max - params.depth_min) + params.depth_min;
    plane_hypothesis_rand = GenerateRandomNormal(cameras[0], p, rand_state, *depth);
  }

  float lo = fmaxf(params.depth_min, (1 - perturbation) * (*depth));
  float hi = fminf(params.depth_max, (1 + perturbation) * (*depth));
  if (Extended && params.spherical_refinement) {
    float radius = LocalDepthRadius(cameras, p, *depth, params, view_weights);
    lo = fmaxf(lo, *depth - radius);
    hi = fminf(hi, *depth + radius);
  }
  float depth_perturbed = lo + curand_uniform(rand_state) * (hi - lo);
  float4 plane_hypothesis_perturbed;
  if (Extended && params.spherical_refinement) {
    // Same three draws as Euler perturbation. Concentrate around the current
    // normal and reduce the angular step on geometric consistency passes.
    float a = curand_uniform(rand_state);
    float b = curand_uniform(rand_state);
    float azimuth = curand_uniform(rand_state) * (2.f * float(M_PI));
    float angle = (a - b) * (params.geom_consistency ? .025f : .06f);
    auto n = SphericalStep(*plane_hypothesis, angle, azimuth);
    NormalizeVec3(&n);
    plane_hypothesis_perturbed =
        Vec3DotVec3(n, GetViewDirection(cameras[0], p, 1.f)) < 0.f ? n : *plane_hypothesis;
  } else {
    plane_hypothesis_perturbed =
        GeneratePerturbedNormal(cameras[0], p, *plane_hypothesis, rand_state, perturbation * M_PI);
  }

  // The sixth candidate is the unperturbed external plane. All proposals and
  // the incumbent use the same sampled sources, multiplicities and normalization.
  const int num_planes = use_ext ? 6 : 5;
  float depths[6] = {depth_rand, *depth, depth_rand, *depth, depth_perturbed, ext_z};
  float4 normals[6] = {*plane_hypothesis,          plane_hypothesis_rand, plane_hypothesis_rand,
                       plane_hypothesis_perturbed, *plane_hypothesis,     ext_plane};

  for (int i = 0; i < num_planes; ++i) {
    float4 temp_plane_hypothesis = normals[i];
    temp_plane_hypothesis.w = PlaneOffsetAtDepth(cameras[0], p, depths[i], temp_plane_hypothesis);

    MatchScore candidate;
    unsigned int valid_views = 0;
    for (int j = 0; j < params.num_images - 1; ++j) {
      if (view_weights[j] > 0) {
        float ncc = BilateralNccCost<CachedGray, UseExtPrior, ApdTaps, Extended, fast_stencil>(
            images[0], cameras[0], images[j + 1], cameras[j + 1], j + 1, p, temp_plane_hypothesis,
            params, tile);
        if (ncc < 2.f) SetViewBit(valid_views, j);
        candidate.Add<true>(view_weights[j], ncc, depth_images, cameras, j + 1,
                            temp_plane_hypothesis, p, params.geom_consistency, protect);
      }
    }
    candidate.Normalize(weight_norm, params.geom_consistency, protect);
    const float temp_cost = candidate.total;
    // A prior likelihood alone must never displace a better data fit.
    if (protect && (!valid_views || !ImprovesDataCost(temp_cost, best->total))) continue;
    const float depth_before = protect ? DepthFromPlane(cameras[0], temp_plane_hypothesis, p)
                                       : DepthFromPlane<true>(cameras[0], temp_plane_hypothesis, p);
    if (!(depth_before >= params.depth_min && depth_before <= params.depth_max)) continue;

    if (use_delaunay) {
      float depth_diff = (protect ? depth_before : depths[i]) - depth_prior;
      float angle_cos = Vec3DotVec3(prior_planes[center], temp_plane_hypothesis);
      float angle_diff = acosf(fminf(1.f, fmaxf(-1.f, angle_cos)));
      float prior = gamma + exp(-depth_diff * depth_diff / two_depth_sigma_squared) *
                                exp(-angle_diff * angle_diff / two_angle_sigma_squared);
      float restricted_temp_cost = exp(-temp_cost * temp_cost / beta) * prior;
      if (!(restricted_temp_cost > *restricted_cost)) continue;
      *restricted_cost = restricted_temp_cost;
    } else if constexpr (UseExtPrior) {
      if (use_ext) {
        float restricted_temp_cost =
            exp(-temp_cost * temp_cost / beta) * ExtPriorFactor(ext_alpha, ext_z, ext_plane,
                                                                protect ? depth_before : depths[i],
                                                                temp_plane_hypothesis, params);
        if (!(restricted_temp_cost > *restricted_cost)) continue;
        *restricted_cost = restricted_temp_cost;
      } else if (!(temp_cost < best->total)) {
        continue;
      }
    } else if (!(temp_cost < best->total)) {
      continue;
    }
    *depth = depth_before;
    *plane_hypothesis = temp_plane_hypothesis;
    *best = candidate;
    support = valid_views;
  }
}

}  // namespace acmmp::detail
