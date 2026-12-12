#pragma once
#include <cuda_runtime.h>

#include "cuda/backend.h"

namespace acmmp::detail {
inline void Require(cudaError_t error, const char* call) {
  if (error != cudaSuccess)
    throw Status{error == cudaErrorMemoryAllocation ? Error::kResource : Error::kCuda,
                 std::string(call) + ": " + cudaGetErrorString(error), "cuda"};
}
#define CUDA_TRY(expr) ::acmmp::detail::Require((expr), #expr)

struct Stream {
  cudaStream_t id{};
  Stream() { CUDA_TRY(cudaStreamCreateWithFlags(&id, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(id); }
  Stream(const Stream&) = delete;
};
struct Event {
  cudaEvent_t id{};
  Event() { CUDA_TRY(cudaEventCreate(&id)); }
  ~Event() { cudaEventDestroy(id); }
  Event(const Event&) = delete;
  void Record(cudaStream_t s) { CUDA_TRY(cudaEventRecord(id, s)); }
  float Since(const Event& from) const {
    float ms = 0;
    CUDA_TRY(cudaEventElapsedTime(&ms, from.id, id));
    return ms;
  }
};

template <typename T, bool Pinned = false>
struct Allocation {
  T* ptr = nullptr;
  explicit Allocation(size_t n) {
    if constexpr (Pinned) {
      CUDA_TRY(cudaMallocHost(&ptr, n * sizeof(T)));
    } else {
      CUDA_TRY(cudaMalloc(&ptr, n * sizeof(T)));
    }
  }
  Allocation(const Allocation&) = delete;
  ~Allocation() {
    if constexpr (Pinned)
      cudaFreeHost(ptr);
    else
      cudaFree(ptr);
  }
};

struct Texture {
  cudaArray_t array{};
  cudaTextureObject_t id{};
  Event uploaded;
  const float* key = nullptr;
  int refs = 0;
  bool image = false;
  size_t used = 0;
  Texture(int width, int height) {
    auto desc = cudaCreateChannelDesc<float>();
    CUDA_TRY(cudaMallocArray(&array, &desc, width, height));
    cudaResourceDesc r{};
    r.resType = cudaResourceTypeArray;
    r.res.array.array = array;
    cudaTextureDesc t{};
    t.filterMode = cudaFilterModeLinear;
    t.readMode = cudaReadModeElementType;
    t.addressMode[0] = t.addressMode[1] = cudaAddressModeClamp;
    auto err = cudaCreateTextureObject(&id, &r, &t, nullptr);
    if (err != cudaSuccess) {
      cudaFreeArray(array);
      Require(err, "create texture");
    }
  }
  Texture(const Texture&) = delete;
  ~Texture() {
    cudaDestroyTextureObject(id);
    cudaFreeArray(array);
  }
};
}  // namespace acmmp::detail
