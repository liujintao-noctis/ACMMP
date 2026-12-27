#pragma once
#include "patchmatch/patch_match_types.cuh"

namespace acmmp::detail {
constexpr int kGrayHalo = 5;
constexpr int kSharedPatchSize = 2 * kGrayHalo + 1;
constexpr int kSharedPatchIncrement = 2;
constexpr int kSharedSide = 2 * kGrayHalo / kSharedPatchIncrement + 1;
constexpr int kSharedTapCount = kSharedSide * kSharedSide;
// The extended specialization uses a constant stride between tap planes.
constexpr int kFastStencilThreads = 256;

constexpr size_t ReferenceWeightBytes(CudaTile block, bool cross) {
  return sizeof(float) * block.width * block.height * (kSharedTapCount + (cross ? kCrossTaps : 0));
}

constexpr size_t ReferenceTileBytes(CudaTile block) {
  return sizeof(float) * (block.width + 2 * kGrayHalo) * (block.height + kGrayHalo);
}

constexpr size_t ReferenceTileExtBytes(CudaTile block) {
  const size_t count = size_t(block.width + 2 * kGrayHalo) * (block.height + kGrayHalo);
  // gray (float) + ext_z (float) + ext_edge (uint8_t) aligned to 16B.
  return (sizeof(float) * count * 2 + count + 15) & ~size_t(15);
}

struct ReferenceTile {
  const float* samples = nullptr;
  const float* ext_z = nullptr;
  const uint8_t* ext_edge = nullptr;
  int2 origin{};
  int stride = 0;
  const float* weights = nullptr;
  int anchor_count = 0;

  template <bool Cached>
  __device__ __forceinline__ float Sample(cudaTextureObject_t ref, int2 pixel) const {
    if constexpr (Cached) {
      const int x = pixel.x - origin.x + kGrayHalo;
      const int y = pixel.y - origin.y + kGrayHalo;
      return samples[(y >> 1) * stride + x];
    } else {
      return tex2D<float>(ref, pixel.x + .5f, pixel.y + .5f);
    }
  }

  __device__ __forceinline__ void SampleExt(int2 pixel, float& z, uint8_t& edge) const {
    const int x = pixel.x - origin.x + kGrayHalo;
    const int y = pixel.y - origin.y + kGrayHalo;
    const int idx = (y >> 1) * stride + x;
    z = ext_z[idx];
    edge = ext_edge[idx];
  }
};

__device__ inline ReferenceTile LoadReferenceTile(cudaTextureObject_t ref, int color,
                                                  float* storage) {
  const int bx = blockDim.x, by = blockDim.y;
  const int2 origin = make_int2(bx * blockIdx.x, 2 * by * blockIdx.y);
  const int stride = bx + 2 * kGrayHalo;
  const int size = stride * (by + kGrayHalo);
  // The radius-five, increment-two taps use a single row parity per column.
  // Texture sampling also gives the same clamp behavior in the border halo.
  for (int i = threadIdx.y * bx + threadIdx.x; i < size; i += bx * by) {
    const int x = i % stride;
    const int y = 2 * (i / stride) + ((x + color) & 1);
    storage[i] = tex2D<float>(ref, origin.x + x - kGrayHalo + .5f, origin.y + y - kGrayHalo + .5f);
  }
  __syncthreads();
  return {storage, nullptr, nullptr, origin, stride};
}

__device__ inline ReferenceTile LoadReferenceTileExt(cudaTextureObject_t ref, const float4* ext_meta,
                                                     int width, int height, int color,
                                                     float* storage) {
  const int bx = blockDim.x, by = blockDim.y;
  const int2 origin = make_int2(bx * blockIdx.x, 2 * by * blockIdx.y);
  const int stride = bx + 2 * kGrayHalo;
  const int size = stride * (by + kGrayHalo);
  float* ext_z = storage + size;
  uint8_t* ext_edge = reinterpret_cast<uint8_t*>(ext_z + size);
  for (int i = threadIdx.y * bx + threadIdx.x; i < size; i += bx * by) {
    const int x = i % stride;
    const int y = 2 * (i / stride) + ((x + color) & 1);
    const int px = origin.x + x - kGrayHalo;
    const int py = origin.y + y - kGrayHalo;
    storage[i] = tex2D<float>(ref, px + .5f, py + .5f);
    if (ext_meta && px >= 0 && px < width && py >= 0 && py < height) {
      const float4 m = __ldg(&ext_meta[py * width + px]);
      ext_z[i] = m.z;
      ext_edge[i] = m.y >= 0.5f ? 1 : 0;
    } else {
      ext_z[i] = 0.f;
      ext_edge[i] = 0;
    }
  }
  __syncthreads();
  return {storage, ext_z, ext_edge, origin, stride};
}
}  // namespace acmmp::detail
