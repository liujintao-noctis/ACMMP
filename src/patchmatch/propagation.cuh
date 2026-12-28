#pragma once
#include "patchmatch/refinement.cuh"
namespace acmmp::detail {
template <bool Horizontal, int Sign>
__device__ __forceinline__ int FindFarCandidate(const float* costs, int width, int height, int2 p) {
  const int coordinate = Horizontal ? p.x : p.y;
  const int size = Horizontal ? width : height;
  const int available = Sign < 0 ? coordinate : size - 1 - coordinate;
  if (available < 3) return -1;
  const int center = p.y * width + p.x;
  const int stride = Sign * (Horizontal ? 1 : width);
  int best = center + 3 * stride;
  float best_cost = costs[best];
  for (int distance = 5; distance <= 23 && distance <= available; distance += 2) {
    const int sample = center + distance * stride;
    const float cost = costs[sample];
    if (cost < best_cost) {
      best_cost = cost;
      best = sample;
    }
  }
  return best;
}

template <bool Horizontal, int Sign>
__device__ __forceinline__ int FindNearCandidate(const float* costs, int width, int height,
                                                 int2 p) {
  const int coordinate = Horizontal ? p.x : p.y;
  const int size = Horizontal ? width : height;
  const int available = Sign < 0 ? coordinate : size - 1 - coordinate;
  if (available == 0) return -1;
  int2 best = make_int2(p.x + (Horizontal ? Sign : 0), p.y + (Horizontal ? 0 : Sign));
  float best_cost = costs[best.y * width + best.x];
  const int cross = Horizontal ? p.y : p.x;
  const int cross_size = Horizontal ? height : width;
  for (int i = 0; i < 3 && i + 2 <= available; ++i) {
    const int along = Sign * (i + 2);
    // Keep the directional boundary checks and negative-then-positive order.
    for (int direction = -1; direction <= 1; direction += 2) {
      const int across = direction * i;
      if (direction < 0 ? cross <= i : cross >= cross_size - 1 - i) continue;
      const int2 q =
          make_int2(p.x + (Horizontal ? along : across), p.y + (Horizontal ? across : along));
      const float cost = costs[q.y * width + q.x];
      if (cost < best_cost) {
        best_cost = cost;
        best = q;
      }
    }
  }
  return best.y * width + best.x;
}

// HPM-style extension: visit progressively more distant parts of an
// unpromising sector. Read immutable snapshots only. The main update keeps
// eight hypotheses, and evaluates the replacement on the target's own patch.
__device__ int ExtendSector(int sector, int2 pt, int width, int height, int incumbent,
                            const float* costs, const PatchMatchParams& params) {
  constexpr int dx[8] = {-1, 0, 1, 0, -1, -1, 1, 1};
  constexpr int dy[8] = {-1, -1, 1, 1, 1, 0, -1, 0};
  int sx = dx[sector], sy = dy[sector];
  int limit = min(48, params.apd_max_radius);
  if (sx) limit = min(limit, sx < 0 ? pt.x : width - 1 - pt.x);
  if (sy) limit = min(limit, sy < 0 ? pt.y : height - 1 - pt.y);
  const int first = (sector & 1) ? 25 : 5;
  if (limit < first) return incumbent;
  const int center = pt.y * width + pt.x;
  const int stride = sy * width + sx;
  const bool guarded = params.ext_edge_mask && params.ext_meta;
  float last = guarded ? params.ext_meta[center].z : 0.f;
  if (guarded && (!(last > 0.f) || params.ext_meta[center].y > 0.f)) return incumbent;
  float best = costs[incumbent];
  int chosen = incumbent;
  for (int r = 1; r <= limit; ++r) {
    int q = center + r * stride;
    if (guarded) {
      const float4 m = params.ext_meta[q];
      if (!(m.z > 0.f) || m.y > 0.f || fabsf(m.z - last) > params.ext_depth_edge_rel * last) break;
      if (sx && sy && (params.ext_meta[q - sx].y > 0.f || params.ext_meta[q - sy * width].y > 0.f))
        break;
      last = m.z;
    }
    if (r < first || !(r & 1)) continue;
    const float cost = costs[q];
    if (cost < best) {
      best = cost;
      chosen = q;
      if (cost < .05f) break;
    }
  }
  return chosen;
}

template <int Capacity, bool CachedGray, bool UseExtPrior = false, int ApdTaps = 0,
          bool Extended = false, bool CompactProtected = false>
__device__ void PropagateAndRefine(const cudaTextureObject_t* images,
                                   const cudaTextureObject_t* depths, const Lens* cameras,
                                   const float4* plane_hypotheses, const float* costs,
                                   float4* updated, float* new_costs, float* pre_costs,
                                   UniformState* rand_states, unsigned int* selected_views,
                                   float4* prior_planes, unsigned int* plane_masks, const int2 p,
                                   const PatchMatchParams params, const int iter,
                                   const ReferenceTile& tile, bool protect_converged) {
  // Preserve the original runtime geometry path for extended updates. Folding
  // this flag into a constant changes fast-math rounding on SM61.
  const bool protect = (CompactProtected && !Extended) || (UseExtPrior && protect_converged);
  constexpr bool fast_stencil = Extended && CompactProtected;
  int width = cameras[0].width;
  int height = cameras[0].height;
  if (p.x >= width || p.y >= height) {
    return;
  }

  const int center = p.y * width + p.x;
  // Candidate order is also the tie order used when aggregating costs.
  int positions[8] = {FindNearCandidate<false, -1>(costs, width, height, p),
                      FindFarCandidate<false, -1>(costs, width, height, p),
                      FindNearCandidate<false, 1>(costs, width, height, p),
                      FindFarCandidate<false, 1>(costs, width, height, p),
                      FindNearCandidate<true, -1>(costs, width, height, p),
                      FindFarCandidate<true, -1>(costs, width, height, p),
                      FindNearCandidate<true, 1>(costs, width, height, p),
                      FindFarCandidate<true, 1>(costs, width, height, p)};
  float cost_array[8][Capacity];
  unsigned replacements = 0;
  for (int i = 0; i < 8; ++i) {
    if (positions[i] >= 0)
      ComputeSourceCosts<CachedGray, UseExtPrior, ApdTaps, Extended, fast_stencil>(
          images, cameras, p, plane_hypotheses[positions[i]], cost_array[i], params, tile);
    if (Extended && positions[i] >= 0 && params.adaptive_propagation && costs[center] > .1f) {
      const float threshold = 0.8f * expf(-float(iter * iter) / 90.f);
      int good = 0, bad = 0;
      for (int j = 0; j < params.num_images - 1; ++j) {
        good += cost_array[i][j] < threshold;
        bad += cost_array[i][j] > 1.2f;
      }
      if (!NeedsExtension(good, bad)) continue;
      int extended = ExtendSector(i, p, width, height, positions[i], costs, params);
      if (extended == positions[i]) continue;
      positions[i] = extended;
      if constexpr (fast_stencil)
        replacements |= 1u << i;
      else
        ComputeSourceCosts<CachedGray, UseExtPrior, ApdTaps, Extended>(
            images, cameras, p, plane_hypotheses[extended], cost_array[i], params, tile);
    }
  }
  if constexpr (fast_stencil) {
    // A sector reads only its own score and the immutable snapshot. Group
    // sparse retries across lanes, keeping the original slots and tie order.
    for (; replacements; replacements &= replacements - 1) {
      const int i = __ffs(replacements) - 1;
      ComputeSourceCosts<CachedGray, UseExtPrior, ApdTaps, Extended, true>(
          images, cameras, p, plane_hypotheses[positions[i]], cost_array[i], params, tile);
    }
  }

  // Multi-hypothesis Joint View Selection
  float view_weights[Capacity] = {0.0f};
  // Turn each view-selection prior into its sampling probability in place.
  // Reusing the array saves Capacity floats per thread in the update hot loop.
  float sampling_probs[Capacity] = {0.0f};
  int neighbor_positions[4] = {center - width, center + width, center - 1, center + 1};
  for (int i = 0; i < 4; ++i) {
    if (positions[2 * i] >= 0) {
      for (int j = 0; j < params.num_images - 1; ++j) {
        if (IsViewSet(selected_views[neighbor_positions[i]], j) == 1) {
          sampling_probs[j] += 0.9f;
        } else {
          sampling_probs[j] += 0.1f;
        }
      }
    }
  }

  float cost_threshold = 0.8 * expf((iter) * (iter) / (-90.0f));
  for (int i = 0; i < params.num_images - 1; i++) {
    float count = 0;
    int count_false = 0;
    float tmpw = 0;
    for (int j = 0; j < 8; j++) {
      if (positions[j] < 0) continue;
      if (cost_array[j][i] < cost_threshold) {
        tmpw += expf(cost_array[j][i] * cost_array[j][i] / (-0.18f));
        count++;
      }
      if (cost_array[j][i] > 1.2f) {
        count_false++;
      }
    }
    float probability = 0.f;
    if (count > 2 && count_false < 3) {
      probability = tmpw / count;
    } else if (count_false < 3) {
      probability = expf(cost_threshold * cost_threshold / (-0.32f));
    }
    sampling_probs[i] = probability * sampling_probs[i];
  }

  if (!TransformPDFToCDF(sampling_probs, params.num_images - 1)) return;
  curandState state = LoadUniformState(rand_states[center]);
  for (int sample = 0; sample < 15; ++sample) {
    const float rand_prob = curand_uniform(&state) - FLT_EPSILON;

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

  if (!(weight_norm > 0)) {
    SaveUniformState(state, rand_states[center]);
    return;
  }
  float final_costs[8] = {};
  // The per-source geometry loop inside this reduction is large. Keep the
  // eight candidates in order without replicating the whole body on Pascal.
  constexpr int kReductionUnroll = CompactProtected ? 1 : 8;
#pragma unroll kReductionUnroll
  for (int i = 0; i < 8; ++i) {
    if (positions[i] < 0) {
      final_costs[i] = FLT_MAX;
      continue;
    }
    MatchScore candidate;
    for (int j = 0; j < params.num_images - 1; ++j) {
      if (view_weights[j] == 0.f) continue;
      // Same objective as the center and refinement. Only reduce NCC separately
      // for the winning neighbor below, using the existing per-view samples.
      candidate.Add<false>(view_weights[j], cost_array[i][j], depths, cameras, j + 1,
                           plane_hypotheses[positions[i]], p, params.geom_consistency, false);
    }
    final_costs[i] = candidate.total / weight_norm;
  }

  const int min_cost_idx = FindMinCostIndex(final_costs, 8);

  MatchScore best;
  float& cost_now = best.total;
  unsigned int support = 0;
  for (int i = 0; i < params.num_images - 1; ++i) {
    if (view_weights[i] == 0) continue;
    float ncc = BilateralNccCost<CachedGray, UseExtPrior, ApdTaps, Extended, fast_stencil>(
        images[0], cameras[0], images[i + 1], cameras[i + 1], i + 1, p, plane_hypotheses[center],
        params, tile);
    if (ncc < 2.f) SetViewBit(support, i);
    best.Add<false>(view_weights[i], ncc, depths, cameras, i + 1, plane_hypotheses[center], p,
                    params.geom_consistency, protect);
  }
  best.Normalize(weight_norm, params.geom_consistency, protect);
  float4 plane_hypotheses_now = plane_hypotheses[center];
  float depth_now = DepthFromPlane(cameras[0], plane_hypotheses[center], p);
  float restricted_cost = 0.0f;
  int accepted_neighbor = -1;
  float ext_alpha = 0.0f;
  float ext_z = 0.0f;
  float4 ext_plane = {};
  if constexpr (UseExtPrior) {
    if (params.use_ext_prior && params.ext_meta != nullptr && params.ext_prior != nullptr) {
      const float4 em = params.ext_meta[center];
      if (em.x > 0.05f && em.z >= params.depth_min && em.z <= params.depth_max &&
          (!protect || em.y < 0.5f)) {
        const float var_ref = params.reference[center].w;
        const float tex_weak = fmaxf(0.0f, fminf(1.0f, 1.0f - var_ref / params.ext_low_tex_var));
        ext_alpha = params.ext_weight * em.x * tex_weak;
        ext_z = em.z;
        ext_plane = params.ext_prior[center];
      }
    }
  }
  const bool use_delaunay = !CompactProtected && params.planar_prior && plane_masks[center];
  const bool use_ext = UseExtPrior && !use_delaunay && ext_alpha > 0.02f;
  if (use_delaunay) {
    float restricted_final_costs[8] = {0.0f};
    float gamma = 0.5f;
    float depth_sigma = (params.depth_max - params.depth_min) / 64.0f;
    float two_depth_sigma_squared = 2 * depth_sigma * depth_sigma;
    float angle_sigma = M_PI * (5.0f / 180.0f);
    float two_angle_sigma_squared = 2 * angle_sigma * angle_sigma;
    float depth_prior = DepthFromPlane(cameras[0], prior_planes[center], p);
    float beta = 0.18f;

    for (int i = 0; i < 8; i++) {
      if (positions[i] >= 0) {
        if (protect && !ImprovesDataCost(final_costs[i], cost_now)) continue;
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

    if (positions[max_cost_idx] >= 0) {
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
  } else if constexpr (UseExtPrior) {
    if (use_ext) {
      float restricted_final_costs[8] = {0.0f};
      const float beta = 0.18f;
#pragma unroll kReductionUnroll
      for (int i = 0; i < 8; ++i) {
        if (positions[i] >= 0) {
          if (protect && !ImprovesDataCost(final_costs[i], cost_now)) continue;
          const float cand_z = DepthFromPlane(cameras[0], plane_hypotheses[positions[i]], p);
          restricted_final_costs[i] = expf(-final_costs[i] * final_costs[i] / beta) *
                                      ExtPriorFactor(ext_alpha, ext_z, ext_plane, cand_z,
                                                     plane_hypotheses[positions[i]], params);
        }
      }
      const int max_cost_idx = FindMaxCostIndex(restricted_final_costs, 8);
      const float restricted_cost_now =
          expf(-cost_now * cost_now / beta) *
          ExtPriorFactor(ext_alpha, ext_z, ext_plane, depth_now, plane_hypotheses[center], params);
      restricted_cost = restricted_cost_now;
      if (positions[max_cost_idx] >= 0) {
        float depth_before =
            DepthFromPlane(cameras[0], plane_hypotheses[positions[max_cost_idx]], p);
        if (depth_before >= params.depth_min && depth_before <= params.depth_max &&
            restricted_final_costs[max_cost_idx] > restricted_cost_now) {
          depth_now = depth_before;
          plane_hypotheses_now = plane_hypotheses[positions[max_cost_idx]];
          cost_now = final_costs[max_cost_idx];
          restricted_cost = restricted_final_costs[max_cost_idx];
          accepted_neighbor = max_cost_idx;
        }
      }
    } else if (positions[min_cost_idx] >= 0) {
      float depth_before = DepthFromPlane(cameras[0], plane_hypotheses[positions[min_cost_idx]], p);
      if (depth_before >= params.depth_min && depth_before <= params.depth_max &&
          (protect ? ImprovesDataCost(final_costs[min_cost_idx], cost_now)
                   : final_costs[min_cost_idx] < cost_now)) {
        depth_now = depth_before;
        plane_hypotheses_now = plane_hypotheses[positions[min_cost_idx]];
        cost_now = final_costs[min_cost_idx];
        accepted_neighbor = min_cost_idx;
      }
    }
  } else if (positions[min_cost_idx] >= 0) {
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
    // Only the winning neighbor needs a second reduction. Its NCC values are
    // already in cost_array, so this requires no extra NCC evaluations or per-view storage.
    float photo = 0.f;
    for (int j = 0; j < params.num_images - 1; ++j) {
      if (view_weights[j] == 0.f) continue;
      const float ncc = cost_array[accepted_neighbor][j];
      if (ncc < 2.f) SetViewBit(support, j);
      if (protect && params.geom_consistency) photo += view_weights[j] * ncc;
    }
    if (protect) best.photo = params.geom_consistency ? photo / weight_norm : cost_now;
  }

  RefinePlane<CachedGray, UseExtPrior, ApdTaps, Extended, CompactProtected>(
      images, depths, cameras, &plane_hypotheses_now, &depth_now, &best, &state, view_weights,
      weight_norm, prior_planes, plane_masks, &restricted_cost, support, p, params, tile, protect,
      ext_alpha, ext_z, ext_plane);

  SaveUniformState(state, rand_states[center]);
  // Only legacy fine-scale photo/prior passes use the absolute 0.1 gate.
  // Their initial top-k cost is not comparable to this sampled view set. In
  // protected passes each replacement already beat the re-scored incumbent on
  // these exact views (ImprovesDataCost), including small 0.02--0.08 gains.
  if (protect) {
    if (!support) return;  // Preserve verified diffusion evidence on flat patches.
    pre_costs[center] = best.photo;
  }
  if (protect || !params.hierarchy || cost_now < pre_costs[center] - 0.1f ||
      (use_ext && ext_alpha > 0.25f && pre_costs[center] > params.ext_cost_thresh &&
       cost_now < pre_costs[center])) {
    // Commit the pixel as one unit, including after refinement. A rejected
    // hierarchical proposal must leave the previous support mask untouched.
    selected_views[center] = support;
    new_costs[center] = cost_now;
    updated[center] = plane_hypotheses_now;
  }
}

}  // namespace acmmp::detail
