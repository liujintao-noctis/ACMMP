#pragma once
#include "patchmatch/matching_cost.cuh"
namespace acmmp::detail {
__device__ void RefinePlane(const cudaTextureObject_t* images,
                            const cudaTextureObject_t* depth_images, const Lens* cameras,
                            float4* plane_hypothesis, float* depth, float* cost,
                            curandState* rand_state, const float* view_weights,
                            const float weight_norm, float4* prior_planes,
                            unsigned int* plane_masks, float* restricted_cost,
                            unsigned int& support, const int2 p, const PatchMatchParams params) {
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
        GeneratePerturbedNormal(cameras[0], p, prior_planes[center], rand_state, angle_sigma);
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
        float ncc = BilateralNccCost(images[0], cameras[0], images[j + 1], cameras[j + 1], p,
                                     temp_plane_hypothesis, params);
        if (ncc < 2.f) SetViewBit(valid_views, j);
        if (params.geom_consistency) {
          temp_cost +=
              view_weights[j] *
              (ncc + 0.2f * GeometricConsistencyCost(depth_images[j + 1], cameras[0],
                                                     cameras[j + 1], temp_plane_hypothesis, p));
        } else {
          temp_cost += view_weights[j] * ncc;
        }
      }
    }
    temp_cost /= weight_norm;

    float depth_before = DepthFromPlane(cameras[0], temp_plane_hypothesis, p);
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

template <int Capacity>
__device__ void PropagateAndRefine(const cudaTextureObject_t* images,
                                   const cudaTextureObject_t* depths, const Lens* cameras,
                                   const float4* plane_hypotheses, const float* costs,
                                   float4* updated, float* new_costs, const float* pre_costs,
                                   curandState* rand_states, unsigned int* selected_views,
                                   float4* prior_planes, unsigned int* plane_masks, const int2 p,
                                   const PatchMatchParams params, const int iter) {
  int width = cameras[0].width;
  int height = cameras[0].height;
  if (p.x >= width || p.y >= height) {
    return;
  }

  const int center = p.y * width + p.x;
  int left_near = center - 1;
  int left_far = center - 3;
  int right_near = center + 1;
  int right_far = center + 3;
  int up_near = center - width;
  int up_far = center - 3 * width;
  int down_near = center + width;
  int down_far = center + 3 * width;

  // Adaptive CheckerboardPixel Sampling
  float cost_array[8][Capacity];
  // 0 -- up_near, 1 -- up_far, 2 -- down_near, 3 -- down_far, 4 -- left_near, 5 -- left_far, 6 --
  // right_near, 7 -- right_far
  bool flag[8] = {false};

  float costMin;
  int costMinPoint;

  // up_far
  if (p.y > 2) {
    flag[1] = true;

    costMin = costs[up_far];
    costMinPoint = up_far;
    for (int i = 1; i < 11; ++i) {
      if (p.y > 2 + 2 * i) {
        int pointTemp = up_far - 2 * i * width;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
    }
    up_far = costMinPoint;
    ComputeSourceCosts(images, cameras, p, plane_hypotheses[up_far], cost_array[1], params);
  }

  // down_far
  if (p.y < height - 3) {
    flag[3] = true;

    costMin = costs[down_far];
    costMinPoint = down_far;
    for (int i = 1; i < 11; ++i) {
      if (p.y < height - 3 - 2 * i) {
        int pointTemp = down_far + 2 * i * width;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
    }
    down_far = costMinPoint;
    ComputeSourceCosts(images, cameras, p, plane_hypotheses[down_far], cost_array[3], params);
  }

  // left_far
  if (p.x > 2) {
    flag[5] = true;

    costMin = costs[left_far];
    costMinPoint = left_far;
    for (int i = 1; i < 11; ++i) {
      if (p.x > 2 + 2 * i) {
        int pointTemp = left_far - 2 * i;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
    }
    left_far = costMinPoint;
    ComputeSourceCosts(images, cameras, p, plane_hypotheses[left_far], cost_array[5], params);
  }

  // right_far
  if (p.x < width - 3) {
    flag[7] = true;

    costMin = costs[right_far];
    costMinPoint = right_far;
    for (int i = 1; i < 11; ++i) {
      if (p.x < width - 3 - 2 * i) {
        int pointTemp = right_far + 2 * i;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
    }
    right_far = costMinPoint;
    ComputeSourceCosts(images, cameras, p, plane_hypotheses[right_far], cost_array[7], params);
  }

  // up_near
  if (p.y > 0) {
    flag[0] = true;

    costMin = costs[up_near];
    costMinPoint = up_near;
    for (int i = 0; i < 3; ++i) {
      if (p.y > 1 + i && p.x > i) {
        int pointTemp = up_near - (1 + i) * width - i;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
      if (p.y > 1 + i && p.x < width - 1 - i) {
        int pointTemp = up_near - (1 + i) * width + i;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
    }
    up_near = costMinPoint;
    ComputeSourceCosts(images, cameras, p, plane_hypotheses[up_near], cost_array[0], params);
  }

  // down_near
  if (p.y < height - 1) {
    flag[2] = true;

    costMin = costs[down_near];
    costMinPoint = down_near;
    for (int i = 0; i < 3; ++i) {
      if (p.y < height - 2 - i && p.x > i) {
        int pointTemp = down_near + (1 + i) * width - i;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
      if (p.y < height - 2 - i && p.x < width - 1 - i) {
        int pointTemp = down_near + (1 + i) * width + i;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
    }
    down_near = costMinPoint;
    ComputeSourceCosts(images, cameras, p, plane_hypotheses[down_near], cost_array[2], params);
  }

  // left_near
  if (p.x > 0) {
    flag[4] = true;

    costMin = costs[left_near];
    costMinPoint = left_near;
    for (int i = 0; i < 3; ++i) {
      if (p.x > 1 + i && p.y > i) {
        int pointTemp = left_near - (1 + i) - i * width;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
      if (p.x > 1 + i && p.y < height - 1 - i) {
        int pointTemp = left_near - (1 + i) + i * width;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
    }
    left_near = costMinPoint;
    ComputeSourceCosts(images, cameras, p, plane_hypotheses[left_near], cost_array[4], params);
  }

  // right_near
  if (p.x < width - 1) {
    flag[6] = true;

    costMin = costs[right_near];
    costMinPoint = right_near;
    for (int i = 0; i < 3; ++i) {
      if (p.x < width - 2 - i && p.y > i) {
        int pointTemp = right_near + (1 + i) - i * width;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
      if (p.x < width - 2 - i && p.y < height - 1 - i) {
        int pointTemp = right_near + (1 + i) + i * width;
        if (costs[pointTemp] < costMin) {
          costMin = costs[pointTemp];
          costMinPoint = pointTemp;
        }
      }
    }
    right_near = costMinPoint;
    ComputeSourceCosts(images, cameras, p, plane_hypotheses[right_near], cost_array[6], params);
  }
  const int positions[8] = {up_near,   up_far,   down_near,  down_far,
                            left_near, left_far, right_near, right_far};

  // Multi-hypothesis Joint View Selection
  float view_weights[Capacity] = {0.0f};
  float view_selection_priors[Capacity] = {0.0f};
  int neighbor_positions[4] = {center - width, center + width, center - 1, center + 1};
  for (int i = 0; i < 4; ++i) {
    if (flag[2 * i]) {
      for (int j = 0; j < params.num_images - 1; ++j) {
        if (IsViewSet(selected_views[neighbor_positions[i]], j) == 1) {
          view_selection_priors[j] += 0.9f;
        } else {
          view_selection_priors[j] += 0.1f;
        }
      }
    }
  }

  float sampling_probs[Capacity] = {0.0f};
  float cost_threshold = 0.8 * expf((iter) * (iter) / (-90.0f));
  for (int i = 0; i < params.num_images - 1; i++) {
    float count = 0;
    int count_false = 0;
    float tmpw = 0;
    for (int j = 0; j < 8; j++) {
      if (!flag[j]) continue;
      if (cost_array[j][i] < cost_threshold) {
        tmpw += expf(cost_array[j][i] * cost_array[j][i] / (-0.18f));
        count++;
      }
      if (cost_array[j][i] > 1.2f) {
        count_false++;
      }
    }
    if (count > 2 && count_false < 3) {
      sampling_probs[i] = tmpw / count;
    } else if (count_false < 3) {
      sampling_probs[i] = expf(cost_threshold * cost_threshold / (-0.32f));
    }
    sampling_probs[i] = sampling_probs[i] * view_selection_priors[i];
  }

  if (!TransformPDFToCDF(sampling_probs, params.num_images - 1)) return;
  for (int sample = 0; sample < 15; ++sample) {
    const float rand_prob = curand_uniform(&rand_states[center]) - FLT_EPSILON;

    for (int image_id = 0; image_id < params.num_images - 1; ++image_id) {
      const float prob = sampling_probs[image_id];
      if (prob > rand_prob) {
        view_weights[image_id] += 1.0f;
        break;
      }
    }
  }

  float weight_norm = 0;
  for (int i = 0; i < params.num_images - 1; ++i) {
    if (view_weights[i] > 0) {
      weight_norm += view_weights[i];
    }
  }

  if (!(weight_norm > 0)) return;
  float final_costs[8] = {};
  for (int i = 0; i < 8; ++i) {
    if (!flag[i]) {
      final_costs[i] = FLT_MAX;
      continue;
    }
    for (int j = 0; j < params.num_images - 1; ++j) {
      if (view_weights[j] > 0) {
        if (params.geom_consistency) {
          final_costs[i] += view_weights[j] * (cost_array[i][j] +
                                               0.2f * GeometricConsistencyCost(
                                                          depths[j + 1], cameras[0], cameras[j + 1],
                                                          plane_hypotheses[positions[i]], p));
        } else {
          final_costs[i] += view_weights[j] * cost_array[i][j];
        }
      }
    }
    final_costs[i] /= weight_norm;
  }

  const int min_cost_idx = FindMinCostIndex(final_costs, 8);

  float cost_now = 0.0f;
  unsigned int support = 0;
  for (int i = 0; i < params.num_images - 1; ++i) {
    if (view_weights[i] == 0) continue;
    float ncc = BilateralNccCost(images[0], cameras[0], images[i + 1], cameras[i + 1], p,
                                 plane_hypotheses[center], params);
    if (ncc < 2.f) SetViewBit(support, i);
    if (params.geom_consistency) {
      cost_now += view_weights[i] *
                  (ncc + 0.2f * GeometricConsistencyCost(depths[i + 1], cameras[0], cameras[i + 1],
                                                         plane_hypotheses[center], p));
    } else {
      cost_now += view_weights[i] * ncc;
    }
  }
  cost_now /= weight_norm;
  float4 plane_hypotheses_now = plane_hypotheses[center];
  float depth_now = DepthFromPlane(cameras[0], plane_hypotheses[center], p);
  float restricted_cost = 0.0f;
  int accepted_neighbor = -1;
  if (params.planar_prior && plane_masks[center]) {
    float restricted_final_costs[8] = {0.0f};
    float gamma = 0.5f;
    float depth_sigma = (params.depth_max - params.depth_min) / 64.0f;
    float two_depth_sigma_squared = 2 * depth_sigma * depth_sigma;
    float angle_sigma = M_PI * (5.0f / 180.0f);
    float two_angle_sigma_squared = 2 * angle_sigma * angle_sigma;
    float depth_prior = DepthFromPlane(cameras[0], prior_planes[center], p);
    float beta = 0.18f;

    for (int i = 0; i < 8; i++) {
      if (flag[i]) {
        float depth_now = DepthFromPlane(cameras[0], plane_hypotheses[positions[i]], p);
        float depth_diff = depth_now - depth_prior;
        float angle_cos = Vec3DotVec3(prior_planes[center], plane_hypotheses[positions[i]]);
        float angle_diff = acosf(fminf(1.f, fmaxf(-1.f, angle_cos)));
        float prior = gamma + exp(-depth_diff * depth_diff / two_depth_sigma_squared) *
                                  exp(-angle_diff * angle_diff / two_angle_sigma_squared);
        restricted_final_costs[i] = exp(-final_costs[i] * final_costs[i] / beta) * prior;
      }
    }
    const int max_cost_idx = FindMaxCostIndex(restricted_final_costs, 8);

    float restricted_cost_now = 0.0f;

    float depth_diff = depth_now - depth_prior;
    float angle_cos = Vec3DotVec3(prior_planes[center], plane_hypotheses[center]);
    float angle_diff = acosf(fminf(1.f, fmaxf(-1.f, angle_cos)));
    float prior = gamma + exp(-depth_diff * depth_diff / two_depth_sigma_squared) *
                              exp(-angle_diff * angle_diff / two_angle_sigma_squared);
    restricted_cost_now = exp(-cost_now * cost_now / beta) * prior;
    restricted_cost = restricted_cost_now;

    if (flag[max_cost_idx]) {
      float depth_before = DepthFromPlane(cameras[0], plane_hypotheses[positions[max_cost_idx]], p);

      if (depth_before >= params.depth_min && depth_before <= params.depth_max &&
          restricted_final_costs[max_cost_idx] > restricted_cost_now) {
        depth_now = depth_before;
        plane_hypotheses_now = plane_hypotheses[positions[max_cost_idx]];
        cost_now = final_costs[max_cost_idx];
        restricted_cost = restricted_final_costs[max_cost_idx];
        accepted_neighbor = max_cost_idx;
      }
    }
  } else if (flag[min_cost_idx]) {
    float depth_before = DepthFromPlane(cameras[0], plane_hypotheses[positions[min_cost_idx]], p);

    if (depth_before >= params.depth_min && depth_before <= params.depth_max &&
        final_costs[min_cost_idx] < cost_now) {
      depth_now = depth_before;
      plane_hypotheses_now = plane_hypotheses[positions[min_cost_idx]];
      cost_now = final_costs[min_cost_idx];
      accepted_neighbor = min_cost_idx;
    }
  }

  if (accepted_neighbor >= 0) {
    support = 0;
    for (int j = 0; j < params.num_images - 1; ++j)
      if (view_weights[j] > 0 && cost_array[accepted_neighbor][j] < 2.f) SetViewBit(support, j);
  }

  RefinePlane(images, depths, cameras, &plane_hypotheses_now, &depth_now, &cost_now,
              &rand_states[center], view_weights, weight_norm, prior_planes, plane_masks,
              &restricted_cost, support, p, params);

  if (!params.hierarchy || cost_now < pre_costs[center] - 0.1f) {
    // Commit the pixel as one unit, including after refinement. A rejected
    // hierarchical proposal must leave the previous support mask untouched.
    selected_views[center] = support;
    new_costs[center] = cost_now;
    updated[center] = plane_hypotheses_now;
  }
}

}  // namespace acmmp::detail
