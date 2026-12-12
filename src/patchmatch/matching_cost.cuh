#pragma once
#include "patchmatch/plane_hypothesis.cuh"
namespace acmmp::detail {
__device__ void ComputeHomography(const Lens ref_camera, const Lens src_camera,
                                  const float4 plane_hypothesis, float* H) {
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

  float R_relative[9];
  float C_relative[3];
  float t_relative[3];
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

// Reference statistics depend only on the pixel and the scale, not on the
// plane hypothesis or the source image. Keep the original row reduction order.
__global__ void ComputeReferencePatchStats(Inputs* src, PatchMatchParams p) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  const Lens& c = src->cameras[0];
  if (x >= c.width || y >= c.height) return;
  auto tex = src->images[0];
  float center = tex2D<float>(tex, x + .5f, y + .5f);
  float total = 0, sum = 0, square = 0, lo = FLT_MAX, hi = -FLT_MAX;
  int radius = p.patch_size / 2;
  for (int i = -radius; i <= radius; i += p.radius_increment) {
    float weight_row = 0, sum_row = 0, square_row = 0;
    for (int j = -radius; j <= radius; j += p.radius_increment) {
      float r = tex2D<float>(tex, x + i + .5f, y + j + .5f);
      float w = ComputeBilateralWeight(i, j, r, center, p.sigma_spatial, p.sigma_color);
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
  float inv = total > 0 ? 1.f / total : 0.f;
  sum *= inv;
  square *= inv;
  p.reference[y * c.width + x] = make_float4(center, inv, sum, hi > lo ? square - sum * sum : 0.f);
}
__device__ float BilateralNccCost(const cudaTextureObject_t ref_image, const Lens ref_camera,
                                  const cudaTextureObject_t src_image, const Lens src_camera,
                                  const int2 p, const float4 plane_hypothesis,
                                  const PatchMatchParams params) {
  const float cost_max = 2.0f;
  int radius = params.patch_size / 2;

  float H[9];
  ComputeHomography(ref_camera, src_camera, plane_hypothesis, H);
  // Z_source/Z_reference is affine over this sampled rectangle. Its
  // minimum occurs at a corner. Check once, before any texture lookup.
  const int last = (2 * radius / params.radius_increment) * params.radius_increment - radius;
  const int xmin = p.x + (H[6] < 0 ? last : -radius);
  const int ymin = p.y + (H[7] < 0 ? last : -radius);
  const float z_min = H[6] * xmin + H[7] * ymin + H[8];
  if (!(z_min > 0) || !isfinite(z_min)) return cost_max;
  const float2 pt = WarpPixelToSource(H, p);
  if (!(pt.x >= 0 && pt.x < src_camera.width && pt.y >= 0 && pt.y < src_camera.height)) {
    return cost_max;
  }

  {
    const float4 r = params.reference[p.y * ref_camera.width + p.x];
    const float ref_center_pix = r.x, inv_bilateral_weight_sum = r.y, sum_ref = r.z, var_ref = r.w;
    if (var_ref < 1e-5f) return cost_max;
    float sum_src = 0, sum_src_src = 0, sum_ref_src = 0;
    float src_lo = FLT_MAX, src_hi = -FLT_MAX;
    for (int i = -radius; i < radius + 1; i += params.radius_increment) {
      float sum_src_row = 0.0f;
      float sum_src_src_row = 0.0f;
      float sum_ref_src_row = 0.0f;

      for (int j = -radius; j < radius + 1; j += params.radius_increment) {
        const int2 ref_pt = make_int2(p.x + i, p.y + j);
        const float ref_pix = tex2D<float>(ref_image, ref_pt.x + 0.5f, ref_pt.y + 0.5f);
        const float2 src_pt = WarpPixelToSource(H, ref_pt);
        const float src_pix = tex2D<float>(src_image, src_pt.x + 0.5f, src_pt.y + 0.5f);
        src_lo = fminf(src_lo, src_pix);
        src_hi = fmaxf(src_hi, src_pix);

        float weight = ComputeBilateralWeight(i, j, ref_pix, ref_center_pix, params.sigma_spatial,
                                              params.sigma_color);

        sum_src_row += weight * src_pix;
        sum_src_src_row += weight * src_pix * src_pix;
        sum_ref_src_row += weight * ref_pix * src_pix;
      }

      sum_src += sum_src_row;
      sum_src_src += sum_src_src_row;
      sum_ref_src += sum_ref_src_row;
    }
    if (src_hi <= src_lo) return cost_max;
    sum_src *= inv_bilateral_weight_sum;
    sum_src_src *= inv_bilateral_weight_sum;
    sum_ref_src *= inv_bilateral_weight_sum;

    const float var_src = sum_src_src - sum_src * sum_src;

    const float kMinVar = 1e-5f;
    if (var_ref < kMinVar || var_src < kMinVar) {
      return cost_max;
    } else {
      const float covar_src_ref = sum_ref_src - sum_ref * sum_src;
      const float var_ref_src = sqrt(var_ref * var_src);
      return max(0.0f, min(cost_max, 1.0f - covar_src_ref / var_ref_src));
    }
  }
}

__device__ float InitialCostAndSupport(const cudaTextureObject_t* images, const Lens* cameras,
                                       const int2 p, const float4 plane_hypothesis,
                                       unsigned int* selected_views,
                                       const PatchMatchParams params) {
  float cost_max = 2.0f;
  float cost_vector[32] = {2.0f};
  float cost_vector_copy[32] = {2.0f};
  int cost_count = 0;
  int num_valid_views = 0;

  for (int i = 1; i < params.num_images; ++i) {
    float c =
        BilateralNccCost(images[0], cameras[0], images[i], cameras[i], p, plane_hypothesis, params);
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

__device__ void ComputeSourceCosts(const cudaTextureObject_t* images, const Lens* cameras,
                                   const int2 p, const float4 plane_hypothesis, float* cost_vector,
                                   const PatchMatchParams params) {
  for (int i = 1; i < params.num_images; ++i) {
    cost_vector[i - 1] =
        BilateralNccCost(images[0], cameras[0], images[i], cameras[i], p, plane_hypothesis, params);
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

__device__ float GeometricConsistencyCost(const cudaTextureObject_t depth_image,
                                          const Lens ref_camera, const Lens src_camera,
                                          const float4 plane_hypothesis, const int2 p) {
  const float max_cost = 3.0f;

  float depth = DepthFromPlane(ref_camera, plane_hypothesis, p);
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

}  // namespace acmmp::detail
