#pragma once

#include "patchmatch/camera_pair.cuh"
#include "patchmatch/plane_hypothesis.cuh"

namespace acmmp::detail {
template <int Taps, class F>
__device__ __forceinline__ void ForEachApdTap(F sample) {
  static_assert(Taps == 9 || Taps == 13 || Taps == 25);
  if constexpr (Taps == 25) {
    for (int i = -2; i <= 2; ++i)
      for (int j = -2; j <= 2; ++j) sample(i, j);
  } else {
    // Nine points span the original 5x5 footprint. Thirteen add four inner diagonals.
#pragma unroll
    for (int i = -2; i <= 2; i += 2) {
#pragma unroll
      for (int j = -2; j <= 2; j += 2) sample(i, j);
    }
    if constexpr (Taps == 13) {
      sample(-1, -1);
      sample(-1, 1);
      sample(1, -1);
      sample(1, 1);
    }
  }
}

// Reuse the idle cost snapshot until the first checkerboard update. An anchor's full
// radius-two footprint must be inside the image and clear of prior discontinuities.
template <int Taps>
__global__ void MarkApdInteriors(Inputs* src, Buffers b, PatchMatchParams p) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const Lens& c = src->cameras[0];
  if (x >= c.width || y >= c.height) return;
  const int i = y * c.width + x;
  const float4 meta = b.ext_meta[i];
  float edge = 1.f;
  if (x >= 2 && y >= 2 && x < c.width - 2 && y < c.height - 2) {
    edge = 0.f;
#pragma unroll
    for (int dy = -2; dy <= 2; ++dy) {
#pragma unroll
      for (int dx = -2; dx <= 2; ++dx) edge = fmaxf(edge, b.ext_meta[i + dy * c.width + dx].y);
    }
  }
  // The count starts at zero. The second component records the center's edge margin.
  const bool interior = edge < 0.5f;
  b.apd_anchors[i] = make_short2(0, interior);
  if (meta.y >= 0.5f || !(meta.z >= p.depth_min && meta.z <= p.depth_max)) {
    b.snapshot_cost[i] = 0.f;
    return;
  }
  // A large bilateral patch can see texture while all compact taps are still flat.
  bool donor = false;
  if (interior && p.reference[i].w >= p.apd_strong_var && meta.x >= p.apd_min_conf) {
    const float center = p.reference[i].x;
    float sum = 0.f, square = 0.f;
    ForEachApdTap<Taps>([&](int dx, int dy) {
      const float r = tex2D<float>(src->images[0], x + dx + 0.5f, y + dy + 0.5f) - center;
      sum += r;
      square += r * r;
    });
    donor = square - sum * sum / Taps >= Taps * p.apd_strong_var;
  }
  // Valid Z is strictly positive, so a sign bit carries donor eligibility losslessly.
  // A ray reads one float per step. Zero stops it, including on one-pixel edges.
  b.snapshot_cost[i] = donor ? -meta.z : meta.z;
}

// V1 uses absolute coordinates and a sentinel per direction. Compact APD stores a count
// followed by dense, direction-major offsets, including for images wider than SHRT_MAX.
template <bool Compact>
__global__ void BuildApdAnchors(Inputs* src, Buffers b, PatchMatchParams p) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const Lens& c = src->cameras[0];
  if (x >= c.width || y >= c.height || !b.apd_anchors) return;
  const int idx = y * c.width + x;
  const int k_num = p.apd_num_anchors;
  short2* out = b.apd_anchors + (Compact ? size_t(idx) : size_t(idx) * k_num);
  int count = 0;
  if constexpr (Compact) {
    if (!out[0].y || p.apd_center_weight == 1.f || p.apd_trigger_cost == 2.f) return;
  } else {
    for (int k = 0; k < k_num; ++k) out[k] = make_short2(-1, -1);
  }
  if (!p.use_ext_prior || !b.ext_meta || !b.ext_prior) return;
  if (p.reference[idx].w >= p.ext_low_tex_var) return;
  const float4 cm = __ldg(&b.ext_meta[idx]);
  // A low-confidence center may borrow support, but cannot be a donor below the
  // configured confidence floor. Both tangent checks still require valid center Z.
  if (!(cm.z >= p.depth_min && cm.z <= p.depth_max)) return;
  if constexpr (!Compact) {
    if (!(cm.x > 0.05f)) return;
  }
  const float4 nc = __ldg(&b.ext_prior[idx]);
  const float rx0 = (x - c.K[2]) / c.K[0];
  const float ry0 = (y - c.K[5]) / c.K[4];
  const float xc = cm.z * rx0, yc = cm.z * ry0, zc = cm.z;
  const float dc = -(nc.x * xc + nc.y * yc + nc.z * zc);
  const float jitter = 0.13f * float((x * 7 + y * 13) & 7);
  const float inv_k = (2.f * 3.1415926535f) / float(k_num);
  const int margin = Compact ? 2 : 3;
  // If confidence or edge checks rejected a direction, probe the intervening angles.
  // The stored count and subsequent matching work remain bounded by k_num.
  const int probes = Compact ? 2 * k_num : k_num;
  for (int k = 0; k < probes && count < k_num; ++k) {
    const float sector = k < k_num ? float(k) : float(k - k_num) + 0.5f;
    const float ang = sector * inv_k + jitter;
    const float dx = cosf(ang), dy = sinf(ang);
    float prev_z = cm.z;
    for (int r = Compact ? 1 : 4; r <= p.apd_max_radius; r += Compact ? 1 : (r < 20 ? 2 : 3)) {
      const int qx = int(rintf(x + dx * r));
      const int qy = int(rintf(y + dy * r));
      if (qx < margin || qy < margin || qx >= c.width - margin || qy >= c.height - margin) break;
      const int qidx = qy * c.width + qx;
      float zq;
      if constexpr (Compact) {
        const float sample = __ldg(&b.snapshot_cost[qidx]);
        zq = fabsf(sample);
        if (sample == 0.f || fabsf(zq - prev_z) > p.ext_depth_edge_rel * prev_z) break;
        prev_z = zq;
        if (r < 4 || sample > 0.f) continue;
      } else {
        const float4 qm = __ldg(&b.ext_meta[qidx]);
        if (cm.y < 0.5f && qm.y >= 0.5f) break;
        zq = qm.z;
        if (zq > 0.f && fabsf(zq - prev_z) > p.ext_depth_edge_rel * prev_z) break;
        if (!(zq >= p.depth_min && zq <= p.depth_max)) continue;
        prev_z = zq;
        if (p.reference[qidx].w < p.apd_strong_var) continue;
      }
      const float xq = zq * (qx - c.K[2]) / c.K[0];
      const float yq = zq * (qy - c.K[5]) / c.K[4];
      const float4 nq = __ldg(&b.ext_prior[qidx]);
      if constexpr (Compact) {
        constexpr float kCos18 = 0.9510565163f;
        const float4 delta = make_float4(xq - xc, yq - yc, zq - zc, 0.f);
        if (!(Vec3DotVec3(nc, nq) > kCos18 &&
              fabsf(Vec3DotVec3(nc, delta)) <= p.apd_plane_rel * cm.z &&
              fabsf(Vec3DotVec3(nq, delta)) <= p.apd_plane_rel * zq))
          continue;
        out[size_t(++count) * c.width * c.height] = make_short2(qx - x, qy - y);
      } else {
        const float plane_err = fabsf(nc.x * xq + nc.y * yq + nc.z * zq + dc);
        if (plane_err > p.apd_plane_rel * cm.z) continue;
        if (Vec3DotVec3(nc, nq) < 0.9063f) continue;
        out[k] = make_short2(static_cast<short>(qx), static_cast<short>(qy));
      }
      break;
    }
  }
  if constexpr (Compact) out[0].x = count;
}

template <int Taps>
__device__ __forceinline__ float ApdAnchorNccCost(const cudaTextureObject_t ref_image,
                                                  const cudaTextureObject_t src_image,
                                                  const Lens src_camera, const float* H,
                                                  const int2 p, const short2* anchors, int k_num,
                                                  size_t stride, int& valid_anchors) {
  valid_anchors = 0;
  float strong_cost = 0.f;
  constexpr float inv = 1.f / Taps;
  for (int k = 0; k < k_num; ++k) {
    const short2 q = anchors[k * stride];
    if constexpr (Taps == 25) {
      if (q.x < 0) continue;
    }
    const int2 qi = Taps == 25 ? make_int2(q.x, q.y) : make_int2(p.x + q.x, p.y + q.y);
    const float zq = H[6] * qi.x + H[7] * qi.y + H[8];
    const float z_margin = Taps == 25 ? 0.f : 2.f * (fabsf(H[6]) + fabsf(H[7]));
    if (!(zq > z_margin) || !isfinite(zq)) continue;
    const float2 sq = WarpPixelToSource(H, qi);
    if (!(sq.x >= 2.f && sq.x < src_camera.width - 2.f && sq.y >= 2.f &&
          sq.y < src_camera.height - 2.f))
      continue;
    float sum_r = 0.f, sum_rr = 0.f, sum_s = 0.f, sum_ss = 0.f, sum_rs = 0.f;
    float source_origin = 0.f;
    auto sample = [&](int i, int j) {
      const int2 rp = make_int2(qi.x + i, qi.y + j);
      const float rv = tex2D<float>(ref_image, rp.x + 0.5f, rp.y + 0.5f);
      const float2 sp = WarpPixelToSource(H, rp);
      float sv = tex2D<float>(src_image, sp.x + 0.5f, sp.y + 0.5f);
      if constexpr (Taps != 25) {
        // NCC is invariant to a constant offset. Reuse the first tap so that a flat
        // source produces exactly zero variance even with a rounded reciprocal.
        if (i == -2 && j == -2) source_origin = sv;
        sv -= source_origin;
      }
      sum_r += rv;
      sum_rr += rv * rv;
      sum_s += sv;
      sum_ss += sv * sv;
      sum_rs += rv * sv;
    };
    ForEachApdTap<Taps>(sample);
    sum_r *= inv;
    sum_rr *= inv;
    sum_s *= inv;
    sum_ss *= inv;
    sum_rs *= inv;
    const float var_r = sum_rr - sum_r * sum_r;
    const float var_s = sum_ss - sum_s * sum_s;
    if (var_r < 1e-5f || var_s < 1e-5f) continue;
    const float cov = sum_rs - sum_r * sum_s;
    strong_cost += max(0.f, min(2.f, 1.f - cov / sqrtf(var_r * var_s)));
    ++valid_anchors;
  }
  return valid_anchors > 0 ? strong_cost / float(valid_anchors) : 2.f;
}
}  // namespace acmmp::detail
