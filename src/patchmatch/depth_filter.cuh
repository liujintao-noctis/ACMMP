#pragma once
#include "patchmatch/matching_cost.cuh"
namespace acmmp::detail {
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

}  // namespace acmmp::detail
