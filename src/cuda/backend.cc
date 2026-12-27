#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>

#include "cuda/resources.cuh"
#include "patchmatch/patch_match_launch.cuh"

namespace acmmp::detail {
Device Probe(int id) {
  int count = 0;
  CUDA_TRY(cudaGetDeviceCount(&count));
  if (id < 0 || id >= count) throw Status{Error::kNoDevice, "invalid device ID", "initialize"};
  CUDA_TRY(cudaSetDevice(id));
  cudaDeviceProp props{};
  CUDA_TRY(cudaGetDeviceProperties(&props, id));
  Device device{};
  device.name = props.name;
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char byte : props.uuid.bytes) {
    device.uuid += hex[byte >> 4];
    device.uuid += hex[byte & 15];
  }
  device.major = props.major;
  device.minor = props.minor;
  device.multiprocessors = props.multiProcessorCount;
  device.warp_size = props.warpSize;
  CUDA_TRY(cudaDriverGetVersion(&device.driver_version));
  CUDA_TRY(cudaRuntimeGetVersion(&device.runtime_version));
  device.threads_per_sm = props.maxThreadsPerMultiProcessor;
  device.registers_per_block = props.regsPerBlock;
  device.registers_per_sm = props.regsPerMultiprocessor;
  device.max_texture_width = props.maxTexture2D[0];
  device.max_texture_height = props.maxTexture2D[1];
  device.async_engines = props.asyncEngineCount;
  device.concurrent_kernels = props.concurrentKernels != 0;
  device.total_bytes = props.totalGlobalMem;
  device.bytes_per_pixel = 4 * sizeof(float4) + 5 * sizeof(unsigned) + sizeof(UniformState);
  device.shared_bytes_per_sm = props.sharedMemPerMultiprocessor;
  device.launch = {props.maxThreadsPerBlock, props.maxThreadsDim[0], props.maxThreadsDim[1],
                   props.maxGridSize[0],     props.maxGridSize[1],   props.sharedMemPerBlock};
  return device;
}

size_t FreeDeviceMemory() {
  size_t free, total;
  CUDA_TRY(cudaMemGetInfo(&free, &total));
  return free;
}
namespace {
constexpr size_t MiB = 1024 * 1024;
struct Workspace {
  Stream stream;
  Event begin, inputs, upsampled, kernels, done;
  Allocation<Inputs> device;
  Allocation<Inputs, true> host;
  Allocation<float4> plane, snapshot, prior, reference, ext_prior, ext_meta;
  Allocation<float> cost, previous, snapshot_cost;
  Allocation<UniformState> rng;
  Allocation<unsigned> mask, selected;
  Allocation<short2> apd_anchors;
  Allocation<float, true> transfers;
  std::vector<Texture*> leases;
  size_t pixels = 0, view_index = 0;
  bool has_ext = false, has_apd = false;
  int reference_level = -1;
  uint32_t reference_id = 0;
  Pass pass{};
  explicit Workspace(size_t n, int views, bool use_ext, bool use_apd, int apd_k)
      : device(1),
        host(1),
        plane(n),
        snapshot(n),
        prior(n),
        reference(n),
        ext_prior(use_ext ? n : 1),
        ext_meta(use_ext ? n : 1),
        cost(n),
        previous(n),
        snapshot_cost(n),
        rng(n),
        mask(n),
        selected(n),
        apd_anchors(use_ext && use_apd ? n * size_t(apd_k) : 1),
        transfers(n * ((use_ext ? 18 : 10) + 2 * views)),
        has_ext(use_ext),
        has_apd(use_ext && use_apd) {}
  ~Workspace() { cudaStreamSynchronize(stream.id); }
  Buffers buffers() {
    return {plane.ptr,
            snapshot.ptr,
            prior.ptr,
            has_ext ? ext_prior.ptr : nullptr,
            has_ext ? ext_meta.ptr : nullptr,
            cost.ptr,
            previous.ptr,
            snapshot_cost.ptr,
            rng.ptr,
            selected.ptr,
            mask.ptr,
            has_apd ? apd_anchors.ptr : nullptr};
  }
};

class Engine final : public Backend {
  Options options_;
  Statistics& stats_;
  const UpdateLaunch launch_;
  size_t time_ = 0, capacity_, tex_limit_, texture_bytes_, workspace_bytes_;
  // The engine owns one pyramid level. Slots must finish before releasing
  // these immutable device allocations, even when a pass is cancelled.
  size_t cached_views_ = 0, anchor_stride_ = 0;
  std::unique_ptr<Allocation<float4>> references_;
  std::unique_ptr<Allocation<short2>> anchors_;
  std::vector<std::unique_ptr<Texture>> textures_;
  std::vector<std::unique_ptr<Workspace>> slots_;

  cudaTextureObject_t Acquire(TextureInput m, Workspace& w, float*& staging, bool image) {
    auto s = w.stream.id;
    Texture* t = nullptr;
    for (auto& item : textures_) {
      if (item->key == m.pixels) {
        t = item.get();
        break;
      }
      if (!item->refs && (!t || item->used < t->used)) t = item.get();
    }
    if ((!t || (t->key && t->key != m.pixels)) && textures_.size() < tex_limit_) {
      size_t free = 0, total = 0;
      CUDA_TRY(cudaMemGetInfo(&free, &total));
      if (free < texture_bytes_ + size_t(options_.gpu_memory_reserve_mb) * MiB) {
        if (!t) throw Status{Error::kResource, "GPU reserve reached", "upload"};
      } else {
        textures_.emplace_back(std::make_unique<Texture>(m.w, m.h));
        t = textures_.back().get();
        stats_.gpu_bytes = std::max<uint64_t>(stats_.gpu_bytes,
                                              workspace_bytes_ + texture_bytes_ * textures_.size());
      }
    }
    if (!t) throw Status{Error::kResource, "texture pool exhausted", "upload"};
    if (t->key == m.pixels) {
      CUDA_TRY(cudaStreamWaitEvent(s, t->uploaded.id, 0));
    } else {
      // Dimensions may change for mixed-resolution scenes.
      cudaChannelFormatDesc d{};
      cudaExtent e{};
      unsigned flags;
      CUDA_TRY(cudaArrayGetInfo(&d, &e, &flags, t->array));
      if (e.width != size_t(m.w) || e.height != size_t(m.h)) {
        for (auto& item : textures_)
          if (item.get() == t) {
            item.reset();  // No users remain. Avoid a transient extra allocation.
            item = std::make_unique<Texture>(m.w, m.h);
            t = item.get();
            break;
          }
      }
      memcpy(staging, m.pixels, size_t(m.w) * m.h * sizeof(float));
      CUDA_TRY(cudaMemcpy2DToArrayAsync(t->array, 0, 0, staging, m.w * 4, m.w * 4, m.h,
                                        cudaMemcpyHostToDevice, s));
      t->uploaded.Record(s);
      staging += size_t(m.w) * m.h;
      t->key = m.pixels;
      t->image = image;
      ++stats_.texture_uploads;
    }
    ++t->refs;
    t->used = ++time_;
    w.leases.push_back(t);
    return t->id;
  }

 public:
  Engine(const Options& o, Statistics& stats, int width, int height, int views,
         const LevelPlan& plan, UpdateLaunch launch)
      : options_(o), stats_(stats), launch_(launch), capacity_(size_t(width) * height) {
    tex_limit_ = plan.texture_limit;
    workspace_bytes_ = plan.streams * plan.workspace;
    // Compact APD stores a coalesced count plane followed by k planes of short offsets.
    const int anchor_slots = o.apd_num_anchors + (o.apd_taps != 25);
    if (o.use_external_prior && o.external_prior_apd && o.apd_taps != 25) {
      const size_t extra = capacity_ * anchor_slots * sizeof(short2);
      workspace_bytes_ += plan.streams * extra;
      const size_t reserved = workspace_bytes_ + 32 * MiB;
      if (reserved + 2 * views * plan.streams * plan.texture > plan.available)
        throw Status{Error::kResource, "GPU budget insufficient for compact APD", "allocate"};
      tex_limit_ = std::min(tex_limit_, (plan.available - reserved) / plan.texture);
      stats.levels.back().workspace_bytes += extra;
      stats.levels.back().texture_limit = tex_limit_;
      if (plan.cache_apd_references && o.geometric_iterations > 0) {
        const size_t entry = 3 * capacity_ * sizeof(float4) + extra;
        cached_views_ = ReferenceCacheCount(plan.available, reserved, tex_limit_ * plan.texture,
                                            entry, stats.views.size());
        if (cached_views_) {
          anchor_stride_ = capacity_ * anchor_slots;
          references_ = std::make_unique<Allocation<float4>>(3 * cached_views_ * capacity_);
          anchors_ = std::make_unique<Allocation<short2>>(cached_views_ * anchor_stride_);
          workspace_bytes_ += cached_views_ * entry;
        }
      }
    }
    for (int i = 0; i < plan.streams; i++)
      slots_.push_back(std::make_unique<Workspace>(capacity_, views, o.use_external_prior,
                                                   o.external_prior_apd, anchor_slots));
    texture_bytes_ = plan.texture;
  }
  void ResetCache() override {
    // Image addresses stay immutable within a scale. Invalidate depth versions
    // before the next pass can reuse any addresses from the retired store.
    for (auto& t : textures_)
      if (!t->image) t->key = nullptr;
  }
  void Submit(int slot, Job job) override {
    auto& w = *slots_[slot];
    auto s = w.stream.id;
    auto& o = options_;
    auto b = w.buffers();
    w.pass = job.pass;
    w.view_index = job.view_index;
    auto& view = stats_.views[w.view_index];
    view.view_id = job.id;
    view.source_count = int(job.images.size()) - 1;
    view.initial_top_k = InitialTopK(o.top_k, view.source_count);
    const auto& ref = job.lenses[0];
    size_t n = w.pixels = size_t(ref.width) * ref.height;
    const bool use_ext = o.use_external_prior && w.has_ext && job.external;
    const bool use_apd = use_ext && o.external_prior_apd && w.has_apd;
    const bool has_cost = job.HasInitialCost(use_ext);
    job.protect_converged = use_ext && ProtectConverged(o);
    // Every photo job initializes its own dense view index. Prior jobs wait
    // for that view's Complete, and geometry waits for the entire photo pass.
    // Neither current hypotheses nor RNG state are shared across streams.
    auto* reference = w.reference.ptr;
    job.reuse_reference = w.reference_level == job.level && w.reference_id == job.id;
    const bool using_cached_ref = use_apd && job.view_index < cached_views_;
    if (using_cached_ref) {
      reference = references_->ptr + 3 * job.view_index * capacity_;
      b.ext_prior = reference + capacity_;
      b.ext_meta = reference + 2 * capacity_;
      b.apd_anchors = anchors_->ptr + job.view_index * anchor_stride_;
      job.reuse_reference = job.pass != Pass::Photo;
    }
    const auto* packed = use_ext && !job.reuse_reference
                             ? &job.prior_cache->Get(job.view_index, *job.external, ref, o)
                             : nullptr;
    float* transfer = w.transfers.ptr;
    float* staged = transfer + (w.has_ext ? 18 : 10) * capacity_;
    w.begin.Record(s);
    auto* inputs = w.host.ptr;
    *inputs = {};
    try {
      for (size_t i = 0; i < job.lenses.size(); ++i) {
        inputs->cameras[i] = job.lenses[i];
        inputs->images[i] = Acquire(job.images[i], w, staged, true);
        if (i && job.pass == Pass::Geometry)
          inputs->depths[i] = Acquire(job.depths[i - 1], w, staged, false);
      }
      auto* d = w.device.ptr;
      CUDA_TRY(cudaMemcpyAsync(d, inputs, offsetof(Inputs, pairs), cudaMemcpyHostToDevice, s));
      auto upload = [&](void* dst, const void* src, size_t floats) {
        memcpy(transfer, src, floats * 4);
        CUDA_TRY(cudaMemcpyAsync(dst, transfer, floats * 4, cudaMemcpyHostToDevice, s));
        transfer += floats;
      };
      bool upsample = job.initial && (job.prev_w != ref.width || job.prev_h != ref.height);
      if (job.initial)
        upload(upsample ? b.snapshot : b.planes, job.initial, size_t(job.prev_w) * job.prev_h * 4);
      // History belongs to this view and generation, even for non-APD and legacy APD.
      // The same-size Delaunay input also goes through this single upload.
      if (has_cost)
        upload(upsample ? b.snapshot_cost : b.cost, job.cost, size_t(job.prev_w) * job.prev_h);
      if (job.prior) {
        upload(b.prior, job.prior->planes.data(), 4 * n);
        upload(b.mask, job.prior->mask.data(), n);
      }
      if (packed) {
        upload(b.ext_prior, packed->planes.data(), 4 * n);
        upload(b.ext_meta, packed->meta.data(), 4 * n);
      }
      unsigned long long seed = o.random_seed;
      for (unsigned x : {job.id, unsigned(job.level), unsigned(job.round), unsigned(job.pass)})
        seed = (seed ^ x) * 0x9e3779b97f4a7c15ULL;
      PatchMatchParams params{o.patch_size,
                              int(job.images.size()),
                              o.radius_increment,
                              view.initial_top_k,
                              o.sigma_spatial,
                              o.sigma_color,
                              ref.depth_min,
                              ref.depth_max,
                              job.pass == Pass::Geometry,
                              job.pass == Pass::Prior,
                              job.level > 0 && job.pass != Pass::Geometry,
                              seed,
                              reference,
                              d->pairs,
                              use_ext,
                              o.external_prior_edge_mask,
                              o.external_prior_completion,
                              o.external_prior_weight,
                              o.external_prior_low_tex_var,
                              o.external_prior_cost_thresh,
                              o.external_prior_depth_sigma_rel,
                              o.external_prior_angle_sigma_deg * 0.017453292519943295f,
                              o.external_prior_depth_edge_rel,
                              o.external_prior_completion_conf,
                              use_ext ? b.ext_prior : nullptr,
                              use_ext ? b.ext_meta : nullptr,
                              has_cost,
                              o.apd_max_radius,
                              ApdAnchorLimit(o, job.final_level),
                              o.apd_strong_var,
                              o.apd_center_weight,
                              o.apd_plane_rel,
                              use_apd ? b.apd_anchors : nullptr,
                              use_apd ? o.apd_taps : 0,
                              o.apd_trigger_cost,
                              o.apd_min_conf,
                              use_ext && o.external_prior_diffuse,
                              o.center_cross,
                              o.adaptive_propagation,
                              o.spherical_refinement};
      w.inputs.Record(s);
      const bool reject_unsupported = job.final_level && job.round == o.geometric_iterations &&
                                      (job.pass != Pass::Photo || !job.run_delaunay);
      LaunchPatchMatch(d, b, params, job, o.patchmatch_iterations, upsample, reject_unsupported,
                       launch_, s, w.upsampled.id);
      w.kernels.Record(s);
      CUDA_TRY(cudaMemcpyAsync(w.transfers.ptr, b.planes, n * sizeof(float4),
                               cudaMemcpyDeviceToHost, s));
      CUDA_TRY(cudaMemcpyAsync(w.transfers.ptr + 4 * n, b.cost, n * sizeof(float),
                               cudaMemcpyDeviceToHost, s));
      w.done.Record(s);
      if (using_cached_ref) {
        // The slot's private reference buffer was bypassed and left stale.
        w.reference_level = -1;
        w.reference_id = 0;
      } else {
        w.reference_level = job.level;
        w.reference_id = job.id;
      }
    } catch (...) {
      w.reference_level = -1;
      cudaStreamSynchronize(s);
      for (auto* t : w.leases) --t->refs;
      w.leases.clear();
      throw;
    }
  }
  bool Complete(int slot, float* packed, float* cost) override {
    auto& w = *slots_[slot];
    auto status = cudaEventQuery(w.done.id);
    if (status == cudaErrorNotReady) return false;
    CUDA_TRY(status);
    for (auto* t : w.leases) --t->refs;
    w.leases.clear();
    stats_.upload_ms += w.inputs.Since(w.begin);
    stats_.jbu_ms += w.upsampled.Since(w.inputs);
    auto& stage = w.pass == Pass::Photo
                      ? stats_.photo_ms
                      : (w.pass == Pass::Prior ? stats_.prior_ms : stats_.geom_ms);
    const float elapsed = w.kernels.Since(w.upsampled);
    stage += elapsed;
    stats_.views[w.view_index].kernel_ms += elapsed;
    stats_.download_ms += w.done.Since(w.kernels);
    memcpy(packed, w.transfers.ptr, w.pixels * 16);
    memcpy(cost, w.transfers.ptr + 4 * w.pixels, w.pixels * 4);
    ++stats_.problems;
    return true;
  }
};
}  // namespace
std::unique_ptr<Backend> CreateBackend(const Options& o, Statistics& stats, int w, int h,
                                       int min_sources, int views, const Device& device,
                                       const LevelPlan& plan) {
  if (w > device.max_texture_width || h > device.max_texture_height)
    throw Status{Error::kResource,
                 "texture dimensions " + std::to_string(w) + "x" + std::to_string(h) +
                     " exceed the limits of " + device.name,
                 "allocate"};
  const auto launch = PlanPatchMatchLaunch(device, o, w, h, min_sources, views - 1, plan.update);
  const bool uses_shared_gray = launch.reference_shared_bytes != 0;
  if (!(launch.block == plan.update.tile) ||
      (plan.update.shared_gray.has_value() && *plan.update.shared_gray != uses_shared_gray))
    stats.tuned = false;
  return std::make_unique<Engine>(o, stats, w, h, views, plan, launch);
}
}  // namespace acmmp::detail
