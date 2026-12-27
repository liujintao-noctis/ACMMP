#include <type_traits>

#include "cuda/resources.cuh"
#include "patchmatch/patch_match_kernels.cuh"
#include "patchmatch/patch_match_launch.cuh"

namespace acmmp::detail {
namespace {
constexpr CudaTile kFullTile{16, 16};
constexpr int kFilterThreads = kFullTile.width * kFullTile.height;

// Specialize the inner loops once per launch, including the legacy and no-APD paths.
template <class F>
decltype(auto) DispatchApd(int taps, F launch) {
  switch (taps) {
    case 9:
      return launch(std::integral_constant<int, 9>{});
    case 13:
      return launch(std::integral_constant<int, 13>{});
    case 25:
      return launch(std::integral_constant<int, 25>{});
    default:
      return launch(std::integral_constant<int, 0>{});
  }
}

template <int Capacity, bool CachedGray = false, bool UseExtPrior = false, int ApdTaps = 0>
bool CanLaunchUpdate(const Device& device, int width, int height, CudaTile tile, bool extended,
                     size_t shared_bytes = 0, bool compact_protected = false) {
  auto kernel = extended ? UpdatePlanes<Capacity, CachedGray, UseExtPrior, ApdTaps, true>
                         : UpdatePlanes<Capacity, CachedGray, UseExtPrior, ApdTaps, false>;
  if (compact_protected)
    kernel = extended ? UpdatePlanes<8, true, true, 9, true, true>
                      : UpdatePlanes<8, true, true, 9, false, true>;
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
  if (options.use_external_prior && ProtectConverged(options) &&
      !FitsCudaLaunch(device.launch, kFullTile, width, height, 2,
                      kMedianTaps * kFilterThreads * sizeof(float)))
    throw Status{Error::kResource, "plane filter exceeds the limits of " + device.name, "allocate"};
  const bool extended =
      options.center_cross || options.adaptive_propagation || options.spherical_refinement;
  auto fits = [&](CudaTile tile) {
    return (min_sources > 8 || CanLaunchUpdate<8>(device, width, height, tile, extended)) &&
           (max_sources <= 8 || CanLaunchUpdate<32>(device, width, height, tile, extended));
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
    const int taps = options.external_prior_apd ? options.apd_taps : 0;
    const size_t weight_bytes =
        taps == 9 || taps == 13 ? ReferenceWeightBytes(tile, options.center_cross) : 0;
    const size_t bytes = options.use_external_prior ? ReferenceTileExtBytes(tile) + weight_bytes
                                                    : ReferenceTileBytes(tile);
    const bool ok = options.use_external_prior
                        ? DispatchApd(taps,
                                      [&](auto t) {
                                        return CanLaunchUpdate<8, true, true, decltype(t)::value>(
                                            device, width, height, tile, extended, bytes);
                                      })
                        : CanLaunchUpdate<8, true>(device, width, height, tile, extended, bytes);
    if (ok) {
      result.reference_shared_bytes = bytes;
      result.compact_protected_apd_update =
          preferred.compact_protected_apd_update &&
          (!extended || tile.Threads() == kFastStencilThreads) &&
          SupportsCompactUpdate(options, device.major, device.minor) &&
          CanLaunchUpdate<8>(device, width, height, tile, extended, bytes, true);
    }
  }
  return result;
}

template <bool Extended>
static void LaunchPass(Inputs* d, Buffers b, PatchMatchParams params, const Job& job,
                       int iterations, bool upsample, bool reject_unsupported, UpdateLaunch update,
                       cudaStream_t s, cudaEvent_t upsampled) {
  const auto& ref = job.lenses[0];
  const size_t n = size_t(ref.width) * ref.height;
  dim3 block(kFullTile.width, kFullTile.height);
  dim3 grid(kFullTile.GridWidth(ref.width), kFullTile.GridHeight(ref.height));
  dim3 filter_grid(grid.x, kFullTile.GridHeight(ref.height, 2));
  dim3 update_block(update.block.width, update.block.height);
  dim3 update_grid(update.block.GridWidth(ref.width), update.block.GridHeight(ref.height, 2));
  const bool protect = job.protect_converged;
  const bool guided =
      params.apd_taps == 9 || params.apd_taps == 13 || params.ext_diffuse || protect;
  if (upsample) {
    if (params.has_initial_cost)
      UpsampleDepthAndNormals<true><<<grid, block, 0, s>>>(d, b, job.prev_w, job.prev_h);
    else
      UpsampleDepthAndNormals<false><<<grid, block, 0, s>>>(d, b, job.prev_w, job.prev_h);
    CUDA_TRY(cudaGetLastError());
  }
  CUDA_TRY(cudaEventRecord(upsampled, s));
  PrepareCameraPairs<<<1, 32, 0, s>>>(d, params.num_images - 1);
  CUDA_TRY(cudaGetLastError());
  // These immutable buffers belong to this stream slot and survive depth-cache
  // invalidation. The temporary APD interior map is only used while building anchors.
  if (!job.reuse_reference) {
    ComputeReferencePatchStats<Extended><<<grid, block, 0, s>>>(d, params);
    CUDA_TRY(cudaGetLastError());
  }
  if (!job.reuse_reference && params.apd_taps && b.apd_anchors) {
    if (params.apd_taps == 25) {
      BuildApdAnchors<false><<<grid, block, 0, s>>>(d, b, params);
    } else {
      if (params.apd_taps == 9)
        MarkApdInteriors<9><<<grid, block, 0, s>>>(d, b, params);
      else
        MarkApdInteriors<13><<<grid, block, 0, s>>>(d, b, params);
      CUDA_TRY(cudaGetLastError());
      BuildApdAnchors<true><<<grid, block, 0, s>>>(d, b, params);
    }
    CUDA_TRY(cudaGetLastError());
  }
  auto initialize = [&](auto mask) {
    constexpr bool masked = decltype(mask)::value;
    if (params.num_images <= 9)
      InitializePlanes<8, masked, Extended>
          <<<grid, block, 0, s>>>(d, b, params, job.initial != nullptr, protect);
    else
      InitializePlanes<32, masked, Extended>
          <<<grid, block, 0, s>>>(d, b, params, job.initial != nullptr, protect);
  };
  if (guided)
    initialize(std::true_type{});
  else
    initialize(std::false_type{});
  CUDA_TRY(cudaGetLastError());
  auto snapshot = [&](const float* costs) {
    CUDA_TRY(
        cudaMemcpyAsync(b.snapshot, b.planes, n * sizeof(float4), cudaMemcpyDeviceToDevice, s));
    CUDA_TRY(
        cudaMemcpyAsync(b.snapshot_cost, costs, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
  };
  for (int it = 0; it < iterations; ++it) {
    for (int color = 0; color < 2; ++color) {
      // Near hypotheses can read same-color offsets. Freeze both fields for this half-step.
      // In protected mode b.previous holds the winning photometric score.
      // FindNear/FarCandidate ranks by NCC, then all planes compete on total cost.
      snapshot(protect ? b.previous : b.cost);
      auto launch = [&](auto ext, auto taps) {
        constexpr bool prior = decltype(ext)::value;
        constexpr int pattern = decltype(taps)::value;
        if (params.num_images <= 9 && update.reference_shared_bytes)
          UpdatePlanes<8, true, prior, pattern, Extended>
              <<<update_grid, update_block, update.reference_shared_bytes, s>>>(d, b, params, it,
                                                                                color, protect);
        else if (params.num_images <= 9)
          UpdatePlanes<8, false, prior, pattern, Extended>
              <<<update_grid, update_block, 0, s>>>(d, b, params, it, color, protect);
        else
          UpdatePlanes<32, false, prior, pattern, Extended>
              <<<update_grid, update_block, 0, s>>>(d, b, params, it, color, protect);
      };
      // Recheck the per-view state: a level may include unprioritized views,
      // Delaunay passes and references with more than eight sources.
      if (update.compact_protected_apd_update && protect && !params.planar_prior &&
          params.apd_taps == 9 && params.num_images <= 9) {
        UpdatePlanes<8, true, true, 9, Extended, true>
            <<<update_grid, update_block, update.reference_shared_bytes, s>>>(d, b, params, it,
                                                                              color, true);
      } else if (params.use_ext_prior)
        DispatchApd(params.apd_taps, [&](auto taps) { launch(std::true_type{}, taps); });
      else
        launch(std::false_type{}, std::integral_constant<int, 0>{});
      CUDA_TRY(cudaGetLastError());
    }
  }
  // Retain the converged camera-frame planes. Commit diffusion after the median
  // filter so it cannot overwrite an accepted extrapolation or spread it across an edge.
  const bool diffuse = job.pass == Pass::Photo && params.ext_diffuse;
  if (protect) {
    // NCC is dead after the last update. Reuse it for depths while b.planes
    // still holds camera-frame (n,d), including for the diffusion snapshot.
    PrepareFilterDepth<<<grid, block, 0, s>>>(d, b);
    CUDA_TRY(cudaGetLastError());
    for (int color = 0; color < 2; ++color) {
      FilterConvergedPlanes<kFilterThreads><<<filter_grid, block, 0, s>>>(d, b, params, color);
      CUDA_TRY(cudaGetLastError());
    }
  }
  if (diffuse) snapshot(b.cost);
  ConvertPlanesToDepthAndWorldNormals<<<grid, block, 0, s>>>(d->cameras, b.planes, params);
  CUDA_TRY(cudaGetLastError());
  if (!protect) {
    for (int color = 0; color < 2; ++color) {
      FilterDepth<<<filter_grid, block, 0, s>>>(d, b, color);
      CUDA_TRY(cudaGetLastError());
    }
  }
  if (diffuse) {
    DispatchApd(params.apd_taps, [&](auto taps) {
      DiffuseWeakTexPlanes<decltype(taps)::value, Extended><<<grid, block, 0, s>>>(d, b, params);
    });
    CUDA_TRY(cudaGetLastError());
  }
  if (reject_unsupported || params.ext_diffuse) {
    RejectUnsupported<<<(n + 255) / 256, 256, 0, s>>>(d, b, params, n, reject_unsupported);
    CUDA_TRY(cudaGetLastError());
  }
}

// Keep the old specialization free of optional matching branches. Even a dead
// runtime path can change fast-math contraction and alter a later random walk.
void LaunchPatchMatch(Inputs* d, Buffers b, PatchMatchParams params, const Job& job, int iterations,
                      bool upsample, bool reject_unsupported, UpdateLaunch update, cudaStream_t s,
                      cudaEvent_t upsampled) {
  auto launch = params.center_cross || params.adaptive_propagation || params.spherical_refinement
                    ? LaunchPass<true>
                    : LaunchPass<false>;
  launch(d, b, params, job, iterations, upsample, reject_unsupported, update, s, upsampled);
}
}  // namespace acmmp::detail
