#pragma once
#include "cuda/backend.h"

#ifdef __CUDACC__
#include "patchmatch/matching_cost.cuh"
#define ACMMP_FILTER_INLINE __device__ __forceinline__
#else
#define ACMMP_FILTER_INLINE inline
#endif

namespace acmmp::detail {
// Odd checkerboard offsets let each half-step read the other color's depth,
// plane, cost and support while writing its own center exclusively.
constexpr int kMedianTaps = 21;
ACMMP_FILTER_INLINE int MedianNeighbor(int tap, int x, int y, int width, int height) {
  int dx, dy;
  if (tap < 12) {
    const int step = 1 + 2 * (tap % 3);
    const int direction = tap / 3;
    dx = direction < 2 ? 0 : (direction == 2 ? -step : step);
    dy = direction >= 2 ? 0 : (direction == 0 ? -step : step);
  } else {
    dx = (tap & 2 ? -1 : 1) * (tap < 16 ? 2 : 1);
    dy = (tap & 1 ? 1 : -1) * (tap < 16 ? 1 : 2);
  }
  x += dx;
  y += dy;
  return x >= 0 && y >= 0 && x < width && y < height ? y * width + x : -1;
}

// Only immutable prior metadata may be sampled between taps. Intermediate
// depths can be undergoing a same-color update. Stop at a one-pixel barrier.
template <class Plane>
ACMMP_FILTER_INLINE bool MedianCrossesEdge(const Plane* meta, int center, int j, int width, int tap,
                                           float edge_rel) {
  if (meta[j].y > 0.f) return true;
  const float a = meta[center].z, b = meta[j].z;
  if (a > 0.f && b > 0.f && (b < a - edge_rel * a || b > a + edge_rel * a)) return true;
  if (tap < 12) {
    const int step = (j > center ? 1 : -1) * (tap < 6 ? width : 1);
    for (int k = center + step; k != j; k += step)
      if (meta[k].y > 0.f) return true;
    return false;
  }
  const int step = tap < 16 ? (tap & 2 ? -1 : 1) : (tap & 1 ? width : -width);
  return meta[center + step].y > 0.f || meta[j - step].y > 0.f;
}

// Keep the selection and commit logic usable in CPU tests. On CUDA, sorted is
// one lane of a tap-major shared array. No per-thread array of planes or indices.
template <int Stride, class Plane, class Project>
ACMMP_FILTER_INLINE void MedianFilterPlane(const Lens& c, int x, int y, Plane* planes,
                                           float* depths, float* costs, unsigned* support,
                                           const Plane* meta, float edge_rel, float* sorted,
                                           Project project) {
  const int center = y * c.width + x;
  const float z = depths[center];
  if (!support[center] || !(costs[center] >= .001f) || !(z >= c.depth_min && z <= c.depth_max) ||
      (meta && meta[center].y > 0.f))
    return;

  // Even with no prior mask, discard depth jumps greater than 2%. A tighter
  // configured edge threshold wins. Never manufacture support for a flat seed.
  const float limit = (edge_rel < .02f ? edge_rel : .02f) * z;
  sorted[0] = z;
  int count = 1;
  unsigned eligible = 0;
#ifdef __CUDACC__
#pragma unroll 1
#endif
  for (int tap = 0; tap < kMedianTaps - 1; ++tap) {
    const int j = MedianNeighbor(tap, x, y, c.width, c.height);
    if (j < 0) continue;
    const float d = depths[j];
    if (!(d >= c.depth_min && d <= c.depth_max && d >= z - limit && d <= z + limit) ||
        !(costs[j] < 2.f) || !(support[center] & support[j]) ||
        (meta && MedianCrossesEdge(meta, center, j, c.width, tap, edge_rel)))
      continue;
    eligible |= 1u << tap;
    int k = count++;
    while (k && d < sorted[(k - 1) * Stride]) {
      sorted[k * Stride] = sorted[(k - 1) * Stride];
      --k;
    }
    sorted[k * Stride] = d;
  }
  if (count < 3) return;
  // For even counts pick the actual middle sample nearest the center depth.
  const float lo = sorted[((count - 1) / 2) * Stride], hi = sorted[(count / 2) * Stride];
  const float median = z - lo < hi - z ? lo : hi;
  const float tolerance = .005f * z;
  if (median >= z - tolerance && median <= z + tolerance) return;
#ifdef __CUDACC__
#pragma unroll 1
#endif
  for (int tap = 0; tap < kMedianTaps - 1; ++tap) {
    if (!(eligible & (1u << tap))) continue;
    const int donor = MedianNeighbor(tap, x, y, c.width, c.height);
    if (depths[donor] != median) continue;
    const Plane plane = planes[donor];
    const float projected = project(plane);
    if (!(projected >= c.depth_min && projected <= c.depth_max && projected >= z - limit &&
          projected <= z + limit))
      continue;
    const float delta = projected > z ? projected - z : z - projected;
    if (delta <= tolerance) return;
    // Copy (n,d), not a neighbor's Z. The transferred plane was not scored at
    // this center, so intersect support and conservatively penalize the worse fit.
    planes[center] = plane;
    depths[center] = projected;
    support[center] &= support[donor];
    const float worse = costs[center] > costs[donor] ? costs[center] : costs[donor];
    costs[center] = worse + delta / z;
    return;
  }
}

#undef ACMMP_FILTER_INLINE

#ifdef __CUDACC__
__global__ void PrepareFilterDepth(const Inputs* src, Buffers b) {
  const int2 pt =
      make_int2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  const Lens& c = src->cameras[0];
  if (pt.x >= c.width || pt.y >= c.height) return;
  const int i = pt.y * c.width + pt.x;
  b.previous[i] = DepthFromPlane(c, b.planes[i], pt);
}

__global__ void ConvertPlanesToDepthAndWorldNormals(Lens* cameras, float4* plane_hypotheses,
                                                    const PatchMatchParams params) {
  const int2 p =
      make_int2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  const int width = cameras[0].width;
  const int height = cameras[0].height;

  if (p.x >= width || p.y >= height) {
    return;
  }

  const int center = p.y * width + p.x;
  plane_hypotheses[center].w = DepthFromPlane(cameras[0], plane_hypotheses[center], p);
  plane_hypotheses[center] = CameraNormalToWorld(cameras[0], plane_hypotheses[center]);
}

__device__ void MedianFilterDepth(const Lens* cameras, float4* plane_hypotheses, float* costs,
                                  const int2 p) {
  int width = cameras[0].width;
  int height = cameras[0].height;
  if (p.x >= width || p.y >= height) {
    return;
  }

  const int center = p.y * width + p.x;

  float filter[21];
  int index = 0;

  filter[index++] = plane_hypotheses[center].w;

  // Left
  const int left = center - 1;
  const int leftleft = center - 3;

  // Up
  const int up = center - width;
  const int upup = center - 3 * width;

  // Down
  const int down = center + width;
  const int downdown = center + 3 * width;

  // Right
  const int right = center + 1;
  const int rightright = center + 3;

  if (costs[center] < 0.001f) {
    return;
  }

  if (p.y > 0) {
    filter[index++] = plane_hypotheses[up].w;
  }
  if (p.y > 2) {
    filter[index++] = plane_hypotheses[upup].w;
  }
  if (p.y > 4) {
    filter[index++] = plane_hypotheses[upup - width * 2].w;
  }
  if (p.y < height - 1) {
    filter[index++] = plane_hypotheses[down].w;
  }
  if (p.y < height - 3) {
    filter[index++] = plane_hypotheses[downdown].w;
  }
  if (p.y < height - 5) {
    filter[index++] = plane_hypotheses[downdown + width * 2].w;
  }
  if (p.x > 0) {
    filter[index++] = plane_hypotheses[left].w;
  }
  if (p.x > 2) {
    filter[index++] = plane_hypotheses[leftleft].w;
  }
  if (p.x > 4) {
    filter[index++] = plane_hypotheses[leftleft - 2].w;
  }
  if (p.x < width - 1) {
    filter[index++] = plane_hypotheses[right].w;
  }
  if (p.x < width - 3) {
    filter[index++] = plane_hypotheses[rightright].w;
  }
  if (p.x < width - 5) {
    filter[index++] = plane_hypotheses[rightright + 2].w;
  }
  if (p.y > 0 && p.x < width - 2) {
    filter[index++] = plane_hypotheses[up + 2].w;
  }
  if (p.y < height - 1 && p.x < width - 2) {
    filter[index++] = plane_hypotheses[down + 2].w;
  }
  if (p.y > 0 && p.x > 1) {
    filter[index++] = plane_hypotheses[up - 2].w;
  }
  if (p.y < height - 1 && p.x > 1) {
    filter[index++] = plane_hypotheses[down - 2].w;
  }
  if (p.x > 0 && p.y > 2) {
    filter[index++] = plane_hypotheses[left - width * 2].w;
  }
  if (p.x < width - 1 && p.y > 2) {
    filter[index++] = plane_hypotheses[right - width * 2].w;
  }
  if (p.x > 0 && p.y < height - 2) {
    filter[index++] = plane_hypotheses[left + width * 2].w;
  }
  if (p.x < width - 1 && p.y < height - 2) {
    filter[index++] = plane_hypotheses[right + width * 2].w;
  }

  SortSmallArray(filter, index);
  int median_index = index / 2;
  if (index % 2 == 0) {
    plane_hypotheses[center].w = (filter[median_index - 1] + filter[median_index]) / 2;
  } else {
    plane_hypotheses[center].w = filter[median_index];
  }
}

#endif
}  // namespace acmmp::detail
