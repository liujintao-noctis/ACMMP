#pragma once
#include "patchmatch/patch_match_types.cuh"

namespace acmmp::detail {
constexpr int kGrayHalo = 5;
constexpr int kSharedPatchSize = 2 * kGrayHalo + 1;
constexpr int kSharedPatchIncrement = 2;

constexpr size_t ReferenceTileBytes(CudaTile block) {
  return sizeof(float) * (block.width + 2 * kGrayHalo) * (block.height + kGrayHalo);
}

struct ReferenceTile {
  const float* samples = nullptr;
  int2 origin{};
  int stride = 0;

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
};

__device__ ReferenceTile LoadReferenceTile(cudaTextureObject_t ref, int color, float* storage) {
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
  return {storage, origin, stride};
}
}  // namespace acmmp::detail
