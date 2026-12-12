#include <algorithm>
#include <cstring>
#include <memory>

#include "cuda/resources.cuh"
#include "patchmatch/patch_match_kernels.cuh"

namespace acmmp::detail {
Device Probe(int id) {
  int count = 0;
  CUDA_TRY(cudaGetDeviceCount(&count));
  if (id < 0 || id >= count) throw Status{Error::kNoDevice, "invalid device ID", "initialize"};
  CUDA_TRY(cudaSetDevice(id));
  cudaDeviceProp props{};
  CUDA_TRY(cudaGetDeviceProperties(&props, id));
  size_t free, total;
  CUDA_TRY(cudaMemGetInfo(&free, &total));
  return {props.name, free, 4 * sizeof(float4) + 5 * sizeof(unsigned) + sizeof(curandState)};
}
namespace {
constexpr size_t MiB = 1024 * 1024;
struct Workspace {
  Stream stream;
  Event begin, inputs, upsampled, kernels, done;
  Allocation<Inputs> device;
  Allocation<Inputs, true> host;
  Allocation<float4> plane, snapshot, prior, reference;
  Allocation<float> cost, previous, snapshot_cost;
  Allocation<curandState> rng;
  Allocation<unsigned> mask, selected;
  Allocation<float, true> transfers;
  std::vector<Texture*> leases;
  size_t pixels = 0, view_index = 0;
  Pass pass{};
  explicit Workspace(size_t n, int views)
      : device(1),
        host(1),
        plane(n),
        snapshot(n),
        prior(n),
        reference(n),
        cost(n),
        previous(n),
        snapshot_cost(n),
        rng(n),
        mask(n),
        selected(n),
        transfers(n * (10 + 2 * views)) {}
  ~Workspace() { cudaStreamSynchronize(stream.id); }
  Buffers buffers() {
    return {plane.ptr,         snapshot.ptr, prior.ptr,    cost.ptr, previous.ptr,
            snapshot_cost.ptr, rng.ptr,      selected.ptr, mask.ptr};
  }
};

class Engine final : public Backend {
  Options options_;
  Statistics& stats_;
  size_t time_ = 0, capacity_, tex_limit_, texture_bytes_, workspace_bytes_;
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
         const LevelPlan& plan)
      : options_(o), stats_(stats), capacity_(size_t(width) * height) {
    tex_limit_ = plan.texture_limit;
    for (int i = 0; i < plan.streams; i++)
      slots_.push_back(std::make_unique<Workspace>(capacity_, views));
    texture_bytes_ = plan.texture;
    workspace_bytes_ = plan.streams * plan.workspace;
  }
  void ResetCache() override {
    // Image addresses stay immutable within a scale. Invalidate depth versions
    // before the next pass can reuse any addresses from the retired store.
    for (auto& t : textures_)
      if (!t->image) t->key = nullptr;
  }
  void Submit(int slot, const Job& job) override {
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
    float* transfer = w.transfers.ptr;
    float* staged = transfer + 10 * capacity_;
    w.begin.Record(s);
    auto* inputs = w.host.ptr;
    *inputs = {};
    for (size_t i = 0; i < job.lenses.size(); ++i) {
      inputs->cameras[i] = job.lenses[i];
      inputs->images[i] = Acquire(job.images[i], w, staged, true);
      if (i && job.pass == Pass::Geometry)
        inputs->depths[i] = Acquire(job.depths[i - 1], w, staged, false);
    }
    auto* d = w.device.ptr;
    CUDA_TRY(cudaMemcpyAsync(d, inputs, sizeof(Inputs), cudaMemcpyHostToDevice, s));
    auto upload = [&](void* dst, const void* src, size_t floats) {
      memcpy(transfer, src, floats * 4);
      CUDA_TRY(cudaMemcpyAsync(dst, transfer, floats * 4, cudaMemcpyHostToDevice, s));
      transfer += floats;
    };
    bool upsample = job.initial && (job.prev_w != ref.width || job.prev_h != ref.height);
    if (job.initial)
      upload(upsample ? b.snapshot : b.planes, job.initial, size_t(job.prev_w) * job.prev_h * 4);
    if (job.prior) {
      upload(b.cost, job.cost, n);
      upload(b.prior, job.prior->planes.data(), 4 * n);
      upload(b.mask, job.prior->mask.data(), n);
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
                            w.reference.ptr};
    dim3 block(16, 16), grid((ref.width + 15) / 16, (ref.height + 15) / 16);
    dim3 halfGrid(grid.x, (ref.height + 31) / 32);
    w.inputs.Record(s);
    if (upsample) {
      UpsampleDepthAndNormals<<<grid, block, 0, s>>>(d, b, job.prev_w, job.prev_h);
      CUDA_TRY(cudaGetLastError());
    }
    w.upsampled.Record(s);
    ComputeReferencePatchStats<<<grid, block, 0, s>>>(d, params);
    CUDA_TRY(cudaGetLastError());
    InitializePlanes<<<grid, block, 0, s>>>(d, b, params, job.initial != nullptr);
    CUDA_TRY(cudaGetLastError());
    for (int it = 0; it < o.patchmatch_iterations; ++it) {
      for (int color = 0; color < 2; ++color) {
        // Near hypotheses can read same-color offsets. Freeze both fields for this half-step.
        CUDA_TRY(
            cudaMemcpyAsync(b.snapshot, b.planes, n * sizeof(float4), cudaMemcpyDeviceToDevice, s));
        CUDA_TRY(cudaMemcpyAsync(b.snapshot_cost, b.cost, n * sizeof(float),
                                 cudaMemcpyDeviceToDevice, s));
        if (params.num_images <= 9)
          UpdatePlanes<8><<<halfGrid, block, 0, s>>>(d, b, params, it, color);
        else
          UpdatePlanes<32><<<halfGrid, block, 0, s>>>(d, b, params, it, color);
        CUDA_TRY(cudaGetLastError());
      }
    }
    ConvertPlanesToDepthAndWorldNormals<<<grid, block, 0, s>>>(d->cameras, b.planes, params);
    CUDA_TRY(cudaGetLastError());
    for (int color = 0; color < 2; ++color) {
      FilterDepth<<<halfGrid, block, 0, s>>>(d, b, color);
      CUDA_TRY(cudaGetLastError());
    }
    if (job.final_level && job.round == o.geometric_iterations &&
        (job.pass != Pass::Photo || !o.planar_prior)) {
      RejectUnsupported<<<(n + 255) / 256, 256, 0, s>>>(b, n);
      CUDA_TRY(cudaGetLastError());
    }
    w.kernels.Record(s);
    CUDA_TRY(
        cudaMemcpyAsync(w.transfers.ptr, b.planes, n * sizeof(float4), cudaMemcpyDeviceToHost, s));
    CUDA_TRY(cudaMemcpyAsync(w.transfers.ptr + 4 * n, b.cost, n * sizeof(float),
                             cudaMemcpyDeviceToHost, s));
    w.done.Record(s);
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
std::unique_ptr<Backend> CreateBackend(const Options& o, Statistics& stats, int w, int h, int views,
                                       const LevelPlan& plan) {
  return std::make_unique<Engine>(o, stats, w, h, views, plan);
}
}  // namespace acmmp::detail
