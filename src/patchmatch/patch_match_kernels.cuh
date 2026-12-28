#pragma once
#include "patchmatch/depth_filter.cuh"
#include "patchmatch/patch_match_types.cuh"
#include "patchmatch/plane_diffusion.cuh"
#include "patchmatch/propagation.cuh"

namespace acmmp::detail {
// Upsample depth and normal together, with the same range and spatial weights.
template <bool WithCost>
__global__ void UpsampleDepthAndNormals(Inputs* src, Buffers b, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  const auto& c = src->cameras[0];
  if (x >= c.width || y >= c.height) return;
  // Follow the same pixel-center convention as ScaleCamera and cv::resize.
  float u = (x + .5f) * w / c.width - .5f, v = (y + .5f) * h / c.height - .5f;
  auto tex = src->images[0];
  float center = tex2D<float>(tex, x + .5f, y + .5f);
  float4 total = {};
  float weight = 0, total_cost = 0;
  for (int j = -2; j <= 2; ++j)
    for (int i = -2; i <= 2; ++i) {
      const int r = int(v + .5f) + j, s = int(u + .5f) + i;
      if (r < 0 || r >= h || s < 0 || s >= w) continue;
      float4 q = b.snapshot[r * w + s];
      if (!(q.w > 0)) continue;
      float d = tex2D<float>(tex, (s + .5f) * c.width / w, (r + .5f) * c.height / h);
      float a = SpatialGauss(u, v, s, r, .5f) * RangeGauss(fabsf(d - center), 25.5f);
      total.x += a * q.x;
      total.y += a * q.y;
      total.z += a * q.z;
      total.w += a * q.w;
      if constexpr (WithCost) total_cost += a * b.snapshot_cost[r * w + s];
      weight += a;
    }
  if (weight > 0 && Vec3DotVec3(total, total) > 0) {
    total.w /= weight;
    NormalizeVec3(&total);
  } else {
    total = {};
  }
  b.planes[y * c.width + x] = total;
  if constexpr (WithCost) b.cost[y * c.width + x] = weight > 0.f ? total_cost / weight : 2.f;
}

template <int Capacity, bool Masked, bool Extended>
__global__ void InitializePlanes(Inputs* src, Buffers b, PatchMatchParams p, bool initial,
                                 bool protect) {
  int2 pt = make_int2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  Lens c = src->cameras[0];
  if (pt.x >= c.width || pt.y >= c.height) return;
  int i = pt.y * c.width + pt.x;
  curandState rng;
  auto* state = &rng;
  curand_init(p.seed + 0x9e3779b97f4a7c15ULL * static_cast<unsigned>(i), 0, 0, state);
  float4 f;
  const bool have_ext = p.use_ext_prior && b.ext_meta != nullptr && b.ext_meta[i].x > 0.05f &&
                        b.ext_meta[i].z >= p.depth_min && b.ext_meta[i].z <= p.depth_max;
  const bool weak_prev =
      !initial || !(b.planes[i].w > 0) ||
      !isfinite(b.planes[i].x + b.planes[i].y + b.planes[i].z) ||
      (protect && (!(b.planes[i].w >= p.depth_min && b.planes[i].w <= p.depth_max) ||
                   !(Vec3DotVec3(b.planes[i], b.planes[i]) > 0.f)));
  // Never read a different view's stale slot, even on the unmasked 25-tap path.
  const float previous = p.has_initial_cost ? b.cost[i] : 2.f;
  const bool prefer_ext = have_ext && PreferExternalSeed(weak_prev, protect, p.has_initial_cost,
                                                         previous, p.ext_cost_thresh);
  if (prefer_ext) {
    // Seed coherently from the aligned foundation-model plane with mild jitter.
    const float4 ep = b.ext_prior[i];
    const float z = fminf(
        p.depth_max, fmaxf(p.depth_min, b.ext_meta[i].z * (0.97f + 0.06f * curand_uniform(state))));
    f = GeneratePerturbedNormal(c, pt, ep, state, 0.025f * M_PI);
    f.w = PlaneOffsetAtDepth(c, pt, z, f);
  } else if (weak_prev) {
    f = GenerateRandomPlaneHypothesis(c, pt, state, p.depth_min, p.depth_max);
  } else if (!protect && p.planar_prior && p.has_initial_cost && b.mask[i] && previous >= .1f) {
    f = b.prior[i];
    float distance = f.w * (.94f + .12f * curand_uniform(state));
    f = GeneratePerturbedNormal(c, pt, f, state, .06f * M_PI);
    f.w = distance;
  } else {
    f = WorldNormalToCamera(c, b.planes[i]);
    f.w = PlaneOffsetAtDepth(c, pt, f.w, f);
  }
  b.planes[i] = f;
  const float photo = InitialCostAndSupport<Capacity, Masked, Extended>(src->images, src->cameras,
                                                                        pt, f, b.selected + i, p);
  float cost = photo;
  if constexpr (Masked) {
    // A textureless pixel with a photometrically verified plane can only keep its
    // previous evidence if other depth maps agree with the extrapolation here.
    if (p.ext_diffuse && p.geom_consistency && p.has_initial_cost && !weak_prev && !prefer_ext &&
        !b.selected[i] && p.reference[i].w < 1e-5f && previous < kDiffusionDonorCost) {
      b.selected[i] = DiffusedPlaneSupport(src, pt, f, p);
      if (b.selected[i]) cost = previous;
    }
  }
  b.cost[i] = cost;
  // An inherited flat-patch score may already contain geometry. It can retain
  // verified support, but must not masquerade as a new local NCC measurement.
  b.previous[i] = protect ? photo : cost;
  SaveUniformState(rng, b.random[i]);
}

__device__ int2 CheckerboardPixel(int color) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  return make_int2(x, 2 * (blockIdx.y * blockDim.y + threadIdx.y) + ((x + color) & 1));
}

template <int Capacity, bool CachedGray, bool UseExtPrior, int ApdTaps, bool Extended,
          bool CompactProtected = false>
__global__ __launch_bounds__(256, 2) void UpdatePlanes(Inputs* src, Buffers b, PatchMatchParams p,
                                                       int iter, int color, bool protect) {
  const Lens* cameras = src->cameras;
  const cudaTextureObject_t* images = src->images;
  const cudaTextureObject_t* depths = src->depths;
  static_assert(!CompactProtected || (CachedGray && UseExtPrior && ApdTaps == 9 && Capacity == 8));
  if constexpr (Extended && CompactProtected) {
    // Every lane scores the same camera slots many times. Stage just this
    // view's inputs, using the tile load's barrier before their first read.
    __shared__ Lens local_cameras[Capacity + 1];
    __shared__ CameraPair local_pairs[Capacity];
    __shared__ cudaTextureObject_t local_images[Capacity + 1], local_depths[Capacity + 1];
    const int i = threadIdx.y * blockDim.x + threadIdx.x;
    if (i < p.num_images) {
      local_cameras[i] = cameras[i];
      local_images[i] = images[i];
      local_depths[i] = depths[i];
      if (i > 0) local_pairs[i - 1] = p.pairs[i - 1];
    }
    cameras = local_cameras;
    images = local_images;
    depths = local_depths;
    p.pairs = local_pairs;
  }
  ReferenceTile tile;
  if constexpr (CachedGray) {
    extern __shared__ float reference_gray[];
    if constexpr (UseExtPrior) {
      constexpr bool compact = ApdTaps == 9 || ApdTaps == 13;
      const int weights = compact
                              ? (kSharedTapCount + (Extended && p.center_cross ? kCrossTaps : 0)) *
                                    blockDim.x * blockDim.y
                              : 0;
      tile = LoadReferenceTileExt(src->images[0], b.ext_meta, src->cameras[0].width,
                                  src->cameras[0].height, color, reference_gray + weights);
      if constexpr (compact)
        CacheCenterWeights<Extended, Extended && CompactProtected>(
            tile, reference_gray, p, src->cameras[0], CheckerboardPixel(color));
    } else {
      tile = LoadReferenceTile(src->images[0], color, reference_gray);
    }
  }
  PropagateAndRefine<Capacity, CachedGray, UseExtPrior, ApdTaps, Extended, CompactProtected>(
      images, depths, cameras, b.snapshot, b.snapshot_cost, b.planes, b.cost, b.previous, b.random,
      b.selected, b.prior, b.mask, CheckerboardPixel(color), p, iter, tile, protect);
}
__global__ void FilterDepth(Inputs* src, Buffers b, int color) {
  MedianFilterDepth(src->cameras, b.planes, b.cost, CheckerboardPixel(color));
}
template <int Threads>
__global__ void FilterConvergedPlanes(const Inputs* src, Buffers b, PatchMatchParams p, int color) {
  const int2 pt = CheckerboardPixel(color);
  const Lens& c = src->cameras[0];
  if (pt.x >= c.width || pt.y >= c.height) return;
  __shared__ float sorted[kMedianTaps * Threads];
  const int lane = threadIdx.y * blockDim.x + threadIdx.x;
  MedianFilterPlane<Threads>(c, pt.x, pt.y, b.planes, b.previous, b.cost, b.selected,
                             p.ext_edge_mask ? b.ext_meta : nullptr, p.ext_depth_edge_rel,
                             sorted + lane,
                             [&](float4 plane) { return DepthFromPlane(c, plane, pt); });
}
// A zero mask and no photometric support must not become a depth measurement.
// Optionally fill high-confidence weak-texture pixels from the aligned external prior
// using a sentinel cost (1.95) so geometry-verified and completed pixels remain distinguishable.
__global__ void RejectUnsupported(Inputs* src, Buffers b, PatchMatchParams p, int n,
                                  bool final_output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  // A positive seed in an unsupported flat patch must not validate another view.
  // Leave the rest of the intermediate depth maps and final-only completion unchanged.
  if (!final_output && p.reference[i].w >= 1e-5f) return;
  const bool unsupported = (b.selected[i] == 0 && b.cost[i] >= 2.f) || !(b.planes[i].w > 0.f);
  if (!unsupported) return;
  if (final_output && p.use_ext_prior && p.ext_completion && b.ext_meta != nullptr) {
    const float4 em = b.ext_meta[i];
    const float var_ref = p.reference[i].w;
    if (var_ref < p.ext_low_tex_var && em.x >= p.ext_completion_conf && em.y < 0.5f &&
        em.z >= p.depth_min && em.z <= p.depth_max) {
      float4 wn = CameraNormalToWorld(src->cameras[0], b.ext_prior[i]);
      wn.w = em.z;
      b.planes[i] = wn;
      b.cost[i] = 1.95f;
      return;
    }
  }
  if (b.selected[i] == 0 && b.cost[i] >= 2.f) b.planes[i] = make_float4(0, 0, 0, 0);
}
}  // namespace acmmp::detail
