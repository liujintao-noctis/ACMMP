#pragma once

#include "patchmatch/refinement.cuh"

namespace acmmp::detail {
constexpr float kDiffusionTargetCost = 0.35f;
constexpr float kDiffusionDonorCost = 0.20f;
constexpr float kDiffusionCos15 = 0.9659258263f;

__device__ bool ProjectInsideSource(float3 world, const Lens& source, float2& pixel, float& z) {
  ProjectWorldToCamera(world, source, pixel, z);
  return z > 0.f && pixel.x >= 0.f && pixel.x < source.width - .5f && pixel.y >= 0.f &&
         pixel.y < source.height - .5f;
}

__device__ unsigned DiffusedPlaneSupport(Inputs* src, int2 pt, float4 plane,
                                         const PatchMatchParams& p) {
  const Lens& c = src->cameras[0];
  const float z = DepthFromPlane(c, plane, pt);
  if (!(z >= p.depth_min && z <= p.depth_max)) return 0;
  const float3 world = BackprojectToWorld(pt.x, pt.y, z, c);
  unsigned support = 0;
  for (int j = 1; j < p.num_images; ++j) {
    float2 pixel;
    float projected;
    if (!ProjectInsideSource(world, src->cameras[j], pixel, projected)) continue;
    const float observed =
        tex2D<float>(src->depths[j], int(pixel.x + .5f) + .5f, int(pixel.y + .5f) + .5f);
    if (observed > 0.f && fabsf(observed - projected) <= p.apd_plane_rel * projected)
      SetViewBit(support, j - 1);
  }
  return __popc(support) >= 2 ? support : 0;
}

// The snapshot holds the original camera-frame (n, d) planes. Evaluate the donor
// on the target ray instead of copying a depth measured along another ray.
__device__ int NearestConvergedPlane(const Lens& c, const Buffers& b, const PatchMatchParams& p,
                                     int2 pt, float4 center_meta, float4 center_normal) {
  int nearest = -1;
  int limit = p.apd_max_radius;
  float best_cost = kDiffusionDonorCost;
  // Four connected rays cannot slip between diagonal edge pixels. Never stride over a pixel.
  for (int dir = 0; dir < 4; ++dir) {
    const int dx = (dir == 0) - (dir == 1), dy = (dir == 2) - (dir == 3);
    float previous_z = center_meta.z;
    float4 previous_normal = center_normal;
    for (int r = 1; r <= limit; ++r) {
      const int x = pt.x + dx * r, y = pt.y + dy * r;
      if (x < 0 || x >= c.width || y < 0 || y >= c.height) break;
      const int j = y * c.width + x;
      const float4 m = b.ext_meta[j];
      if (m.y >= 0.5f || !(m.z >= p.depth_min && m.z <= p.depth_max) ||
          fabsf(m.z - previous_z) > p.ext_depth_edge_rel * previous_z)
        break;
      const float4 normal = b.ext_prior[j];
      if (Vec3DotVec3(center_normal, normal) < kDiffusionCos15 ||
          Vec3DotVec3(previous_normal, normal) < kDiffusionCos15)
        break;
      previous_normal = normal;
      previous_z = m.z;
      const float cost = b.snapshot_cost[j];
      if (m.x < p.apd_min_conf || !(cost < kDiffusionDonorCost)) continue;
      const float z = DepthFromPlane(c, b.snapshot[j], pt);
      if (!(z >= p.depth_min && z <= p.depth_max)) continue;
      if (r < limit || cost < best_cost) {
        limit = r;
        best_cost = cost;
        nearest = j;
      }
      break;
    }
  }
  return nearest;
}

template <int ApdTaps, bool Extended>
__global__ void DiffuseWeakTexPlanes(Inputs* src, Buffers b, PatchMatchParams p) {
  const int2 pt =
      make_int2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  const Lens& c = src->cameras[0];
  if (pt.x >= c.width || pt.y >= c.height) return;
  const int i = pt.y * c.width + pt.x;
  const float variance = p.reference[i].w;
  if (!(variance < p.ext_low_tex_var && b.snapshot_cost[i] > kDiffusionTargetCost)) return;
  const float4 meta = b.ext_meta[i];
  if (!(meta.y < 0.5f && meta.z >= p.depth_min && meta.z <= p.depth_max)) return;
  const float4 prior = b.ext_prior[i];
  const int donor = NearestConvergedPlane(c, b, p, pt, meta, prior);
  if (donor < 0) return;
  const float4 candidate = b.snapshot[donor];
  float4 old_plane = b.snapshot[i];
  old_plane.w = PlaneOffsetAtDepth(c, pt, b.planes[i].w, old_plane);
  // Re-score both planes with the same views. Snapshot costs used different stochastic
  // weights and are only suitable for selecting targets and donors.
  float old_cost = 0.f, new_cost = 0.f;
  // An exactly flat patch has no local NCC. Only in that case borrow the converged
  // donor's patch and require two views in which the target itself is visible.
  const bool flat = variance < 1e-5f && !b.selected[i];
  const int2 photo_pixel = flat ? make_int2(donor % c.width, donor / c.width) : pt;
  const float z = DepthFromPlane(c, candidate, pt);
  if (flat && (meta.x < p.apd_min_conf || p.reference[donor].w < 1e-5f ||
               fabsf(z - meta.z) > p.apd_plane_rel * meta.z ||
               Vec3DotVec3(prior, candidate) < kDiffusionCos15))
    return;
  const float3 world = BackprojectToWorld(pt.x, pt.y, z, c);
  // A donor's frozen cost is below the target threshold, so no other thread
  // in this launch can change its support mask.
  const unsigned selected = b.selected[flat ? donor : i];
  unsigned support = 0;
  int count = 0;
  for (int j = 1; j < p.num_images; ++j) {
    if (selected && !IsViewSet(selected, j - 1)) continue;
    float2 pixel;
    float projected;
    if (flat && !ProjectInsideSource(world, src->cameras[j], pixel, projected)) continue;
    old_cost += BilateralNccCost<false, true, ApdTaps, Extended>(
        src->images[0], c, src->images[j], src->cameras[j], j, photo_pixel, old_plane, p);
    const float cost = BilateralNccCost<false, true, ApdTaps, Extended>(
        src->images[0], c, src->images[j], src->cameras[j], j, photo_pixel, candidate, p);
    if (cost < 2.f) SetViewBit(support, j - 1);
    new_cost += cost;
    ++count;
  }
  if (!support) return;
  new_cost /= count;
  old_cost /= count;
  if (flat && (__popc(support) < 2 || new_cost >= kDiffusionDonorCost)) return;
  const float alpha = p.ext_weight * meta.x * __saturatef(1.f - variance / p.ext_low_tex_var);
  auto score = [&](float cost, float4 plane) {
    return expf(-cost * cost / 0.18f) *
           ExtPriorFactor(alpha, meta.z, prior, DepthFromPlane(c, plane, pt), plane, p);
  };
  if (score(new_cost, candidate) > score(old_cost, old_plane)) {
    float4 packed = CameraNormalToWorld(c, candidate);
    packed.w = z;
    b.planes[i] = packed;
    b.cost[i] = new_cost;
    b.selected[i] = support;
  }
}
}  // namespace acmmp::detail
