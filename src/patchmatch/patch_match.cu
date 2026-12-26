#include "cuda/resources.cuh"
#include "patchmatch/patch_match_kernels.cuh"
#include "patchmatch/patch_match_launch.cuh"

namespace acmmp::detail {
namespace {
constexpr CudaTile kFullTile{16, 16};

template <int Capacity, bool CachedGray = false, bool UseExtPrior = false, bool UseApd = false>
bool CanLaunchUpdate(const Device& device, int width, int height, CudaTile tile,
                     size_t shared_bytes = 0) {
  const auto kernel = UpdatePlanes<Capacity, CachedGray, UseExtPrior, UseApd>;
  cudaFuncAttributes attributes{};
  CUDA_TRY(cudaFuncGetAttributes(&attributes, kernel));
  if (tile.Threads() > attributes.maxThreadsPerBlock ||
      !FitsCudaLaunch(device.launch, tile, width, height, 2,
                      attributes.sharedSizeBytes + shared_bytes))
    return false;
  int blocks = 0;
  CUDA_TRY(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, tile.Threads(), shared_bytes));
  return blocks > 0;
}
}  // namespace

UpdateLaunch PlanPatchMatchLaunch(const Device& device, const Options& options, int width,
                                  int height, int min_sources, int max_sources,
                                  CudaUpdateConfig preferred) {
  if (!FitsCudaLaunch(device.launch, kFullTile, width, height, 1, 0))
    throw Status{Error::kResource, "PatchMatch grid exceeds the limits of " + device.name,
                 "allocate"};
  auto fits = [&](CudaTile tile) {
    return (min_sources > 8 || CanLaunchUpdate<8>(device, width, height, tile)) &&
           (max_sources <= 8 || CanLaunchUpdate<32>(device, width, height, tile));
  };
  CudaTile tile = preferred.tile;
  if (!fits(tile)) {
    if (tile == kDefaultUpdateTile || !fits(kDefaultUpdateTile))
      throw Status{Error::kResource, "PatchMatch update cannot be launched on " + device.name,
                   "allocate"};
    tile = kDefaultUpdateTile;
  }

  UpdateLaunch result{tile};
  // Use the validated layout on SM61 unless a matching profile chooses a path.
  // Also cache gray + ext_z + ext_edge in shared memory when external priors are enabled.
  const bool use_shared_gray =
      preferred.shared_gray.value_or(device.major == 6 && device.minor == 1);
  if (use_shared_gray && tile.width % 2 == 0 && min_sources <= 8 &&
      options.patch_size == kSharedPatchSize && options.radius_increment == kSharedPatchIncrement) {
    const size_t bytes =
        options.use_external_prior ? ReferenceTileExtBytes(tile) : ReferenceTileBytes(tile);
    const bool ok = options.use_external_prior
                        ? (options.external_prior_apd
                               ? CanLaunchUpdate<8, true, true, true>(device, width, height, tile, bytes)
                               : CanLaunchUpdate<8, true, true, false>(device, width, height, tile, bytes))
                        : CanLaunchUpdate<8, true, false, false>(device, width, height, tile, bytes);
    if (ok) result.reference_shared_bytes = bytes;
  }
  return result;
}

void LaunchPatchMatch(Inputs* d, Buffers b, PatchMatchParams params, const Job& job, int iterations,
                      bool upsample, bool reject_unsupported, UpdateLaunch update, cudaStream_t s,
                      cudaEvent_t upsampled) {
  const auto& ref = job.lenses[0];
  const size_t n = size_t(ref.width) * ref.height;
  dim3 block(kFullTile.width, kFullTile.height);
  dim3 grid(kFullTile.GridWidth(ref.width), kFullTile.GridHeight(ref.height));
  dim3 filter_grid(grid.x, kFullTile.GridHeight(ref.height, 2));
  dim3 update_block(update.block.width, update.block.height);
  dim3 update_grid(update.block.GridWidth(ref.width), update.block.GridHeight(ref.height, 2));
  if (upsample) {
    UpsampleDepthAndNormals<<<grid, block, 0, s>>>(d, b, job.prev_w, job.prev_h);
    CUDA_TRY(cudaGetLastError());
  }
  CUDA_TRY(cudaEventRecord(upsampled, s));
  PrepareCameraPairs<<<1, 32, 0, s>>>(d, params.num_images - 1);
  CUDA_TRY(cudaGetLastError());
  ComputeReferencePatchStats<<<grid, block, 0, s>>>(d, params);
  CUDA_TRY(cudaGetLastError());
  if (params.use_ext_prior && params.ext_apd && b.apd_anchors) {
    BuildApdAnchors<<<grid, block, 0, s>>>(d, b, params);
    CUDA_TRY(cudaGetLastError());
  }
  if (params.num_images <= 9)
    InitializePlanes<8><<<grid, block, 0, s>>>(d, b, params, job.initial != nullptr);
  else
    InitializePlanes<32><<<grid, block, 0, s>>>(d, b, params, job.initial != nullptr);
  CUDA_TRY(cudaGetLastError());
  for (int it = 0; it < iterations; ++it) {
    for (int color = 0; color < 2; ++color) {
      // Near hypotheses can read same-color offsets. Freeze both fields for this half-step.
      CUDA_TRY(
          cudaMemcpyAsync(b.snapshot, b.planes, n * sizeof(float4), cudaMemcpyDeviceToDevice, s));
      CUDA_TRY(
          cudaMemcpyAsync(b.snapshot_cost, b.cost, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
      if (params.use_ext_prior) {
        if (params.ext_apd) {
          if (params.num_images <= 9 && update.reference_shared_bytes)
            UpdatePlanes<8, true, true, true>
                <<<update_grid, update_block, update.reference_shared_bytes, s>>>(d, b, params, it,
                                                                                   color);
          else if (params.num_images <= 9)
            UpdatePlanes<8, false, true, true><<<update_grid, update_block, 0, s>>>(d, b, params, it,
                                                                                    color);
          else
            UpdatePlanes<32, false, true, true><<<update_grid, update_block, 0, s>>>(d, b, params,
                                                                                     it, color);
        } else if (params.num_images <= 9 && update.reference_shared_bytes) {
          UpdatePlanes<8, true, true, false>
              <<<update_grid, update_block, update.reference_shared_bytes, s>>>(d, b, params, it,
                                                                                 color);
        } else if (params.num_images <= 9) {
          UpdatePlanes<8, false, true, false><<<update_grid, update_block, 0, s>>>(d, b, params, it,
                                                                                   color);
        } else {
          UpdatePlanes<32, false, true, false><<<update_grid, update_block, 0, s>>>(d, b, params,
                                                                                    it, color);
        }
      } else if (params.num_images <= 9 && update.reference_shared_bytes)
        UpdatePlanes<8, true, false, false>
            <<<update_grid, update_block, update.reference_shared_bytes, s>>>(d, b, params, it,
                                                                               color);
      else if (params.num_images <= 9)
        UpdatePlanes<8, false, false, false><<<update_grid, update_block, 0, s>>>(d, b, params, it,
                                                                                  color);
      else
        UpdatePlanes<32, false, false, false><<<update_grid, update_block, 0, s>>>(d, b, params, it,
                                                                                   color);
      CUDA_TRY(cudaGetLastError());
    }
  }
  ConvertPlanesToDepthAndWorldNormals<<<grid, block, 0, s>>>(d->cameras, b.planes, params);
  CUDA_TRY(cudaGetLastError());
  for (int color = 0; color < 2; ++color) {
    FilterDepth<<<filter_grid, block, 0, s>>>(d, b, color);
    CUDA_TRY(cudaGetLastError());
  }
  if (reject_unsupported) {
    RejectUnsupported<<<(n + 255) / 256, 256, 0, s>>>(d, b, params, n);
    CUDA_TRY(cudaGetLastError());
  }
}
}  // namespace acmmp::detail
