#pragma once
#include <cfloat>

#include "patchmatch/apd.cuh"
#include "patchmatch/camera_pair.cuh"
#include "patchmatch/plane_hypothesis.cuh"
#include "patchmatch/shared_tile.cuh"
namespace acmmp::detail {
__device__ float4 CameraNormalToWorld(const Lens camera, float4 plane_hypothesis) {
  float4 transformed_normal;
  transformed_normal.x = camera.R[0] * plane_hypothesis.x + camera.R[3] * plane_hypothesis.y +
                         camera.R[6] * plane_hypothesis.z;
  transformed_normal.y = camera.R[1] * plane_hypothesis.x + camera.R[4] * plane_hypothesis.y +
                         camera.R[7] * plane_hypothesis.z;
  transformed_normal.z = camera.R[2] * plane_hypothesis.x + camera.R[5] * plane_hypothesis.y +
                         camera.R[8] * plane_hypothesis.z;
  transformed_normal.w = plane_hypothesis.w;
  return transformed_normal;
}

__device__ float4 WorldNormalToCamera(const Lens camera, float4 plane_hypothesis) {
  float4 transformed_normal;
  transformed_normal.x = camera.R[0] * plane_hypothesis.x + camera.R[1] * plane_hypothesis.y +
                         camera.R[2] * plane_hypothesis.z;
  transformed_normal.y = camera.R[3] * plane_hypothesis.x + camera.R[4] * plane_hypothesis.y +
                         camera.R[5] * plane_hypothesis.z;
  transformed_normal.z = camera.R[6] * plane_hypothesis.x + camera.R[7] * plane_hypothesis.y +
                         camera.R[8] * plane_hypothesis.z;
  transformed_normal.w = plane_hypothesis.w;
  return transformed_normal;
}

__device__ float ComputeBilateralWeight(const float x_dist, const float y_dist, const float pix,
                                        const float center_pix, const float sigma_spatial,
                                        const float sigma_color) {
  const float spatial_dist = sqrt(x_dist * x_dist + y_dist * y_dist);
  const float color_dist = fabs(pix - center_pix);
  return exp(-spatial_dist / (2.0f * sigma_spatial * sigma_spatial) -
             color_dist / (2.0f * sigma_color * sigma_color));
}

__device__ __forceinline__ float ExtTapWeight(const PatchMatchParams& p, int w, int h,
                                              float4 center_meta, int cx, int cy, int tx, int ty) {
  if (!p.use_ext_prior || !p.ext_edge_mask || !p.ext_meta) return 1.f;
  if (tx == cx && ty == cy) return 1.f;
  if (tx < 0 || tx >= w || ty < 0 || ty >= h) return 1.f;
  const float4 tap_meta = __ldg(&p.ext_meta[ty * w + tx]);
  if (center_meta.y < 0.5f && tap_meta.y >= 0.5f) return 0.f;
  if (center_meta.z > 0.f && tap_meta.z > 0.f &&
      fabsf(tap_meta.z - center_meta.z) > p.ext_depth_edge_rel * center_meta.z)
    return 0.f;
  return 1.f;
}

__device__ __forceinline__ float ExtTapWeightCached(const PatchMatchParams& p, float4 center_meta,
                                                    int cx, int cy, int2 tap_pt,
                                                    const ReferenceTile& tile) {
  if (!p.ext_edge_mask) return 1.f;
  if (tap_pt.x == cx && tap_pt.y == cy) return 1.f;
  float tap_z = 0.f;
  uint8_t tap_edge = 0;
  tile.SampleExt(tap_pt, tap_z, tap_edge);
  if (center_meta.y < 0.5f && tap_edge) return 0.f;
  if (center_meta.z > 0.f && tap_z > 0.f &&
      fabsf(tap_z - center_meta.z) > p.ext_depth_edge_rel * center_meta.z)
    return 0.f;
  return 1.f;
}

// Every hypothesis at a pixel reuses the same bilateral factors and prior mask.
// Keep each tap contiguous across the block. Each lane reads only its own writes.
template <bool Extended, bool FastStencil>
__device__ __forceinline__ void CacheCenterWeights(ReferenceTile& tile, float* storage,
                                                   const PatchMatchParams& params, const Lens& c,
                                                   int2 p) {
  if (p.x >= c.width || p.y >= c.height) return;
  const int index = p.y * c.width + p.x;
  if constexpr (FastStencil) tile.anchor_count = __ldg(params.apd_anchors + index).x;
  const float center = params.reference[index].x;
  const float4 meta = params.ext_meta[index];
  float* weights = storage + threadIdx.y * blockDim.x + threadIdx.x;
  tile.weights = weights;
  const int stride = FastStencil ? kFastStencilThreads : blockDim.x * blockDim.y;
#pragma unroll 1
  for (int i = -kGrayHalo; i <= kGrayHalo; i += kSharedPatchIncrement) {
#pragma unroll
    for (int j = -kGrayHalo; j <= kGrayHalo; j += kSharedPatchIncrement) {
      const int2 q = make_int2(p.x + i, p.y + j);
      const float mask = ExtTapWeightCached(params, meta, p.x, p.y, q, tile);
      const float ref = tile.Sample<true>(0, q);
      *weights =
          mask ? ComputeBilateralWeight(i, j, ref, center, params.sigma_spatial, params.sigma_color)
               : -1.f;
      weights += stride;
    }
  }
  if (Extended && params.center_cross) {
#pragma unroll
    for (int k = 0; k < kCrossTaps; ++k) {
      const int dx = CrossDx(k), dy = CrossDy(k);
      const int2 q = make_int2(p.x + dx, p.y + dy);
      const float mask = ExtTapWeightCached(params, meta, p.x, p.y, q, tile);
      *weights = mask ? ComputeBilateralWeight(dx, dy, tile.Sample<true>(0, q), center,
                                               params.sigma_spatial, params.sigma_color)
                      : -1.f;
      weights += stride;
    }
  }
}

// Reference statistics depend only on the pixel and the scale, not on the
// plane hypothesis or the source image. Keep the original row reduction order.
template <bool Extended>
__global__ void ComputeReferencePatchStats(Inputs* src, PatchMatchParams p) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  const Lens& c = src->cameras[0];
  if (x >= c.width || y >= c.height) return;
  auto tex = src->images[0];
  float center = tex2D<float>(tex, x + .5f, y + .5f);
  const float4 center_meta =
      (p.use_ext_prior && p.ext_meta) ? p.ext_meta[y * c.width + x] : make_float4(0, 0, 0, 0);
  float total = 0, sum = 0, square = 0, lo = FLT_MAX, hi = -FLT_MAX;
  int radius = p.patch_size / 2;
  for (int i = -radius; i <= radius; i += p.radius_increment) {
    float weight_row = 0, sum_row = 0, square_row = 0;
    for (int j = -radius; j <= radius; j += p.radius_increment) {
      const float mask = ExtTapWeight(p, c.width, c.height, center_meta, x, y, x + i, y + j);
      if (mask == 0.f) continue;
      float r = tex2D<float>(tex, x + i + .5f, y + j + .5f);
      float w = mask * ComputeBilateralWeight(i, j, r, center, p.sigma_spatial, p.sigma_color);
      sum_row += w * r;
      square_row += w * r * r;
      weight_row += w;
      lo = fminf(lo, r);
      hi = fmaxf(hi, r);
    }
    total += weight_row;
    sum += sum_row;
    square += square_row;
  }
  if (Extended && p.center_cross) {
    for (int k = 0; k < kCrossTaps; ++k) {
      const int i = CrossDx(k), j = CrossDy(k);
      if (!ExtTapWeight(p, c.width, c.height, center_meta, x, y, x + i, y + j)) continue;
      float r = tex2D<float>(tex, x + i + .5f, y + j + .5f);
      float w = ComputeBilateralWeight(i, j, r, center, p.sigma_spatial, p.sigma_color);
      sum += w * r;
      square += w * r * r;
      total += w;
      lo = fminf(lo, r);
      hi = fmaxf(hi, r);
    }
  }
  float inv = total > 0 ? 1.f / total : 0.f;
  sum *= inv;
  square *= inv;
  p.reference[y * c.width + x] = make_float4(center, inv, sum, hi > lo ? square - sum * sum : 0.f);
}

// In the original shared 6x6 stencil on SM61, the x product rounds before
// the y multiply-add. Unrolling the six taps can reverse this contraction.
// Keep it explicit so the compiler can reuse each x product down the column.
__device__ __forceinline__ float2 WarpStencilTap(const float* H, int2 p) {
  const float z = __fmaf_rn(H[7], p.y, __fmul_rn(H[6], p.x)) + H[8];
  const float u = __fmaf_rn(H[1], p.y, __fmul_rn(H[0], p.x)) + H[2];
  const float v = __fmaf_rn(H[4], p.y, __fmul_rn(H[3], p.x)) + H[5];
  return make_float2(u / z, v / z);
}

template <bool CachedGray = false, bool UseExtPrior = false, int ApdTaps = 0, bool Extended = false,
          bool FastStencil = false>
__device__ float BilateralNccCost(const cudaTextureObject_t ref_image, const Lens ref_camera,
                                  const cudaTextureObject_t src_image, const Lens src_camera,
                                  int source, const int2 p, const float4 plane_hypothesis,
                                  const PatchMatchParams params, const ReferenceTile& tile = {}) {
  const float cost_max = 2.0f;
  constexpr bool compact = ApdTaps == 9 || ApdTaps == 13;
  static_assert(!FastStencil || (CachedGray && UseExtPrior && ApdTaps == 9 && Extended));
  const int radius = CachedGray && compact ? kGrayHalo : params.patch_size / 2;
  const int increment = CachedGray && compact ? kSharedPatchIncrement : params.radius_increment;

  float H[9];
  ComputeHomography(ref_camera, src_camera, params.pairs[source - 1], plane_hypothesis, H);
  // Z_source/Z_reference is affine over this sampled rectangle. Its
  // minimum occurs at a corner. Check once, before any texture lookup.
  const int last = (2 * radius / increment) * increment - radius;
  const int xmin = p.x + (H[6] < 0 ? last : -radius);
  const int ymin = p.y + (H[7] < 0 ? last : -radius);
  const float z_min = H[6] * xmin + H[7] * ymin + H[8];
  if (!(z_min > 0) || !isfinite(z_min)) return cost_max;
  const float2 pt = WarpPixelToSource(H, p);
  if (!(pt.x >= 0 && pt.x < src_camera.width && pt.y >= 0 && pt.y < src_camera.height)) {
    return cost_max;
  }

  {
    const int index = p.y * ref_camera.width + p.x;
    const float4 r = params.reference[index];
    const float ref_center_pix = r.x, inv_bilateral_weight_sum = r.y, sum_ref = r.z, var_ref = r.w;
    int apd_valid = 0;
    float apd_cost = cost_max;
    if constexpr (ApdTaps == 25) {
      if (var_ref < params.ext_low_tex_var) {
        const int k = params.apd_num_anchors;
        apd_cost = ApdAnchorNccCost<25>(ref_image, src_image, src_camera, H, p,
                                        params.apd_anchors + size_t(index) * k, k, 1, apd_valid);
        if (var_ref < 1e-5f) return apd_valid > 0 ? apd_cost : cost_max;
      }
    }
    float center_cost = cost_max;
    if (var_ref >= 1e-5f) {
      const float4 center_meta = (UseExtPrior && !(CachedGray && compact) && params.ext_meta)
                                     ? __ldg(&params.ext_meta[index])
                                     : make_float4(0, 0, 0, 0);
      float sum_src = 0, sum_src_src = 0, sum_ref_src = 0;
      float src_lo = FLT_MAX, src_hi = -FLT_MAX;
      for (int i = -radius; i < radius + 1; i += increment) {
        float sum_src_row = 0.0f;
        float sum_src_src_row = 0.0f;
        float sum_ref_src_row = 0.0f;

        constexpr int kUnroll = FastStencil ? kSharedSide : (CachedGray && compact ? 2 : 1);
#pragma unroll kUnroll
        for (int j = -radius; j < radius + 1; j += increment) {
          const int2 ref_pt = make_int2(p.x + i, p.y + j);
          float weight;
          if constexpr (CachedGray && compact) {
            const int tap = (i + radius) / increment * kSharedSide + (j + radius) / increment;
            weight = FastStencil ? tile.weights[tap * kFastStencilThreads]
                                 : tile.weights[tap * blockDim.x * blockDim.y];
            if (!FastStencil && weight < 0.f) continue;
          } else if constexpr (UseExtPrior) {
            float mask;
            if constexpr (CachedGray) {
              mask = ExtTapWeightCached(params, center_meta, p.x, p.y, ref_pt, tile);
            } else {
              mask = ExtTapWeight(params, ref_camera.width, ref_camera.height, center_meta, p.x,
                                  p.y, ref_pt.x, ref_pt.y);
            }
            if (mask == 0.f) continue;
          }
          const float ref_pix = tile.Sample<CachedGray>(ref_image, ref_pt);
          const float2 src_pt =
              FastStencil ? WarpStencilTap(H, ref_pt) : WarpPixelToSource(H, ref_pt);
          const float src_pix = tex2D<float>(src_image, src_pt.x + 0.5f, src_pt.y + 0.5f);
          // Issue independent texture fetches before consuming the per-tap mask.
          // A rejected tap contributes to neither the moments nor the extrema.
          if constexpr (FastStencil)
            if (weight < 0.f) continue;
          src_lo = fminf(src_lo, src_pix);
          src_hi = fmaxf(src_hi, src_pix);

          if constexpr (!(CachedGray && compact))
            weight = ComputeBilateralWeight(i, j, ref_pix, ref_center_pix, params.sigma_spatial,
                                            params.sigma_color);
          sum_src_row += weight * src_pix;
          sum_src_src_row += weight * src_pix * src_pix;
          sum_ref_src_row += weight * ref_pix * src_pix;
        }

        sum_src += sum_src_row;
        sum_src_src += sum_src_src_row;
        sum_ref_src += sum_ref_src_row;
      }
      if (Extended && params.center_cross) {
#pragma unroll 1
        for (int k = 0; k < kCrossTaps; ++k) {
          const int i = CrossDx(k), j = CrossDy(k);
          const int2 q = make_int2(p.x + i, p.y + j);
          const float ref = tile.Sample<CachedGray>(ref_image, q);
          float weight;
          if constexpr (CachedGray && compact) {
            weight = FastStencil ? tile.weights[(kSharedTapCount + k) * kFastStencilThreads]
                                 : tile.weights[(kSharedTapCount + k) * blockDim.x * blockDim.y];
            if (weight < 0.f) continue;
          } else {
            if constexpr (UseExtPrior) {
              if (!ExtTapWeight(params, ref_camera.width, ref_camera.height, center_meta, p.x, p.y,
                                q.x, q.y))
                continue;
            }
            weight = ComputeBilateralWeight(i, j, ref, ref_center_pix, params.sigma_spatial,
                                            params.sigma_color);
          }
          const float2 sp = WarpPixelToSource(H, q);
          const float sv = tex2D<float>(src_image, sp.x + .5f, sp.y + .5f);
          src_lo = fminf(src_lo, sv);
          src_hi = fmaxf(src_hi, sv);
          sum_src += weight * sv;
          sum_src_src += weight * sv * sv;
          sum_ref_src += weight * ref * sv;
        }
      }
      if (src_hi > src_lo) {
        sum_src *= inv_bilateral_weight_sum;
        sum_src_src *= inv_bilateral_weight_sum;
        sum_ref_src *= inv_bilateral_weight_sum;
        const float var_src = sum_src_src - sum_src * sum_src;
        const float kMinVar = 1e-5f;
        if (var_ref >= kMinVar && var_src >= kMinVar) {
          const float covar_src_ref = sum_ref_src - sum_ref * sum_src;
          const float var_ref_src = sqrt(var_ref * var_src);
          center_cost = max(0.0f, min(cost_max, 1.0f - covar_src_ref / var_ref_src));
        }
      }
    }
    if constexpr (ApdTaps == 25) {
      if (apd_valid > 0) {
        return params.apd_center_weight * center_cost + (1.f - params.apd_center_weight) * apd_cost;
      }
    } else if constexpr (compact) {
      // Calls can be divergent (invalid warps, subset of selected views, border tiles).
      // Vote only among callers. Empty warps skip all per-anchor addressing and sampling.
      const int apd_cnt = FastStencil ? tile.anchor_count : __ldg(params.apd_anchors + index).x;
      const bool skip = apd_cnt == 0 || var_ref >= params.ext_low_tex_var ||
                        center_cost <= params.apd_trigger_cost;
      if (__all_sync(__activemask(), skip)) return center_cost;
      if (skip) return center_cost;
      const size_t stride = size_t(ref_camera.width) * ref_camera.height;
      apd_cost = ApdAnchorNccCost<ApdTaps>(ref_image, src_image, src_camera, H, p,
                                           params.apd_anchors + index + stride, apd_cnt, stride,
                                           apd_valid);
      if (!apd_valid) return center_cost;
      if (var_ref < 1e-5f) return apd_cost;
      const float texture = __saturatef(var_ref / params.ext_low_tex_var);
      // Scale only the excess over the trigger. For a fixed anchor cost this keeps
      // the blend monotone in the center cost and continuous at both thresholds.
      const float mismatch = (center_cost - params.apd_trigger_cost) / center_cost;
      const float weight = (1.f - params.apd_center_weight) *
                           (1.f - texture * texture * (3.f - 2.f * texture)) * mismatch;
      return center_cost + weight * (apd_cost - center_cost);
    }
    return center_cost;
  }
}

template <int Capacity, bool Masked = false, bool Extended = false>
__device__ float InitialCostAndSupport(const cudaTextureObject_t* images, const Lens* cameras,
                                       const int2 p, const float4 plane_hypothesis,
                                       unsigned int* selected_views,
                                       const PatchMatchParams params) {
  float cost_max = 2.0f;
  float cost_vector[Capacity] = {2.0f};
  float cost_vector_copy[Capacity] = {2.0f};
  int cost_count = 0;
  int num_valid_views = 0;

  for (int i = 1; i < params.num_images; ++i) {
    // Compact APD must compare the initial and updated planes on the same masked
    // reference taps. Otherwise the hierarchy can keep a spurious low initial cost.
    float c = BilateralNccCost<false, Masked, 0, Extended>(
        images[0], cameras[0], images[i], cameras[i], i, p, plane_hypothesis, params);
    cost_vector[i - 1] = c;
    cost_vector_copy[i - 1] = c;
    cost_count++;
    if (c < cost_max) {
      num_valid_views++;
    }
  }

  SortSmallArray(cost_vector, cost_count);
  *selected_views = 0;

  int top_k = min(num_valid_views, params.top_k);
  if (top_k > 0) {
    float cost = 0.0f;
    for (int i = 0; i < top_k; ++i) {
      cost += cost_vector[i];
    }
    float cost_threshold = cost_vector[top_k - 1];
    for (int i = 0; i < params.num_images - 1; ++i) {
      if (cost_vector_copy[i] <= cost_threshold) {
        SetViewBit(*selected_views, i);
      }
    }
    return cost / top_k;
  } else {
    return cost_max;
  }
}

template <bool CachedGray, bool UseExtPrior = false, int ApdTaps = 0, bool Extended = false,
          bool FastStencil = false>
__device__ void ComputeSourceCosts(const cudaTextureObject_t* images, const Lens* cameras,
                                   const int2 p, const float4 plane_hypothesis, float* cost_vector,
                                   const PatchMatchParams params, const ReferenceTile& tile) {
  for (int i = 1; i < params.num_images; ++i) {
    cost_vector[i - 1] = BilateralNccCost<CachedGray, UseExtPrior, ApdTaps, Extended, FastStencil>(
        images[0], cameras[0], images[i], cameras[i], i, p, plane_hypothesis, params, tile);
  }
}

__device__ float3 BackprojectToWorld(const float x, const float y, const float depth,
                                     const Lens camera) {
  float3 pointX;
  float3 tmpX;
  // Reprojection
  pointX.x = depth * (x - camera.K[2]) / camera.K[0];
  pointX.y = depth * (y - camera.K[5]) / camera.K[4];
  pointX.z = depth;

  // Rotation
  tmpX.x = camera.R[0] * pointX.x + camera.R[3] * pointX.y + camera.R[6] * pointX.z;
  tmpX.y = camera.R[1] * pointX.x + camera.R[4] * pointX.y + camera.R[7] * pointX.z;
  tmpX.z = camera.R[2] * pointX.x + camera.R[5] * pointX.y + camera.R[8] * pointX.z;

  // Transformation
  float3 C;
  C.x = -(camera.R[0] * camera.t[0] + camera.R[3] * camera.t[1] + camera.R[6] * camera.t[2]);
  C.y = -(camera.R[1] * camera.t[0] + camera.R[4] * camera.t[1] + camera.R[7] * camera.t[2]);
  C.z = -(camera.R[2] * camera.t[0] + camera.R[5] * camera.t[1] + camera.R[8] * camera.t[2]);
  pointX.x = tmpX.x + C.x;
  pointX.y = tmpX.y + C.y;
  pointX.z = tmpX.z + C.z;

  return pointX;
}

__device__ void ProjectWorldToCamera(const float3 PointX, const Lens camera, float2& point,
                                     float& depth) {
  float3 tmp;
  tmp.x = camera.R[0] * PointX.x + camera.R[1] * PointX.y + camera.R[2] * PointX.z + camera.t[0];
  tmp.y = camera.R[3] * PointX.x + camera.R[4] * PointX.y + camera.R[5] * PointX.z + camera.t[1];
  tmp.z = camera.R[6] * PointX.x + camera.R[7] * PointX.y + camera.R[8] * PointX.z + camera.t[2];

  depth = camera.K[6] * tmp.x + camera.K[7] * tmp.y + camera.K[8] * tmp.z;
  point.x = (camera.K[0] * tmp.x + camera.K[1] * tmp.y + camera.K[2] * tmp.z) / depth;
  point.y = (camera.K[3] * tmp.x + camera.K[4] * tmp.y + camera.K[5] * tmp.z) / depth;
}

template <bool Refinement = false>
__device__ float GeometricConsistencyCost(const cudaTextureObject_t depth_image,
                                          const Lens ref_camera, const Lens src_camera,
                                          const float4 plane_hypothesis, const int2 p,
                                          bool match_propagation = false) {
  const float max_cost = 3.0f;

  // Legacy refinement rounds Z separately. Protected candidates must use the
  // exact same ray arithmetic as the incumbent, including near pixel boundaries.
  float depth = Refinement && !match_propagation
                    ? DepthFromPlane<true>(ref_camera, plane_hypothesis, p)
                    : DepthFromPlane(ref_camera, plane_hypothesis, p);
  if (!(depth > 0.f) || !isfinite(depth)) return max_cost;
  float3 forward_point = BackprojectToWorld(p.x, p.y, depth, ref_camera);

  float2 src_pt;
  float src_d;
  ProjectWorldToCamera(forward_point, src_camera, src_pt, src_d);
  if (!(src_d > 0 && src_pt.x >= 0 && src_pt.y >= 0 && src_pt.x < src_camera.width - .5f &&
        src_pt.y < src_camera.height - .5f))
    return max_cost;
  // Backproject through the same pixel center whose depth was sampled.
  const int u = int(src_pt.x + .5f), v = int(src_pt.y + .5f);
  const float src_depth = tex2D<float>(depth_image, u + 0.5f, v + 0.5f);

  if (!(src_depth > 0.0f)) {
    return max_cost;
  }

  float3 src_3D_pt = BackprojectToWorld(u, v, src_depth, src_camera);

  float2 backward_point;
  float ref_d;
  ProjectWorldToCamera(src_3D_pt, ref_camera, backward_point, ref_d);

  if (!(ref_d > 0)) return max_cost;
  const float diff_col = p.x - backward_point.x;
  const float diff_row = p.y - backward_point.y;
  return min(max_cost, sqrt(diff_col * diff_col + diff_row * diff_row));
}

// One additional scalar, never a second per-view array. The combined score
// decides the winner and is reported to fusion. Keep its NCC component for
// photometric donor selection, independent of reprojection error in pixels.
struct MatchScore {
  float total = 0.f, photo = 0.f;

  template <bool Refinement>
  __device__ __forceinline__ void Add(float weight, float ncc, const cudaTextureObject_t* depths,
                                      const Lens* cameras, int source, float4 plane, int2 pixel,
                                      bool geometry, bool protect) {
    if (geometry) {
      if (protect) photo += weight * ncc;
      total += weight * (ncc + 0.2f * GeometricConsistencyCost<Refinement>(
                                          depths[source], cameras[0], cameras[source], plane, pixel,
                                          protect));
    } else {
      total += weight * ncc;
    }
  }

  __device__ __forceinline__ void Normalize(float weight, bool geometry, bool protect) {
    total /= weight;
    if (protect) photo = geometry ? photo / weight : total;
  }
};

}  // namespace acmmp::detail
