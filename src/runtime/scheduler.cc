#include <sched.h>

#include <algorithm>
#include <fstream>
#include <opencv2/imgproc.hpp>

#include "core/reconstruction_internal.h"
#include "io/diagnostics.h"

namespace acmmp::detail {
namespace {
int AvailableThreads() {
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof(set), &set) == 0) return std::max(1, CPU_COUNT(&set));
  return std::max(1u, std::thread::hardware_concurrency());
}
void ApplyRuntimeProfile(Options& o, int sources, Statistics& stats) {
  auto gpu = Probe(o.device_id);
  std::ifstream cpu("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpu, line))
    if (line.find("model name") == 0) break;
  stats.hardware = gpu.name + " | " + line.substr(line.find(':') + 1) + " | layout-1";
  if (!o.profile_path.empty()) {
    cv::FileStorage file(o.profile_path, cv::FileStorage::READ);
    if (!file.isOpened()) throw Status{Error::kIo, "cannot read tuning profile", "initialize"};
    for (auto row : file["profiles"]) {
      if (std::string(row["hardware"]) != stats.hardware || int(row["edge"]) != o.max_image_size ||
          int(row["sources"]) != sources)
        continue;
      if (!o.cpu_threads) o.cpu_threads = int(row["threads"]);
      if (!o.gpu_streams) o.gpu_streams = int(row["streams"]);
      stats.tuned = true;
      break;
    }
  }
  ValidateOptions(o);
}

int PyramidDownsamplingSteps(const Camera& c, const Options& o) {
  int levels = 0;
  int size = std::min(o.max_image_size, int(std::max(c.width, c.height)));
  while (size > o.min_scale_size) {
    size /= 2;
    ++levels;
  }
  return levels;
}
Frame BuildFrame(const View& v, const Options& o, int level, bool final) {
  auto& im = v.image;
  int edge = std::min(o.max_image_size, int(std::max(im.width, im.height)));
  Frame f;
  f.camera =
      ScaleCamera(v.camera, edge >> std::max(0, PyramidDownsamplingSteps(v.camera, o) - level));
  f.lens = ToLens(f.camera);
  cv::Mat input(im.height, im.width, im.format == PixelFormat::kGray8 ? CV_8UC1 : CV_8UC3,
                const_cast<uint8_t*>(im.data), im.stride);
  cv::Mat mono;
  if (im.format == PixelFormat::kGray8)
    mono = input;
  else
    cv::cvtColor(input, mono,
                 im.format == PixelFormat::kRgb8 ? cv::COLOR_RGB2GRAY : cv::COLOR_BGR2GRAY);
  cv::Size target(f.camera.width, f.camera.height);
  cv::Mat fp;
  mono.convertTo(fp, CV_32F);
  if (fp.size() == target)
    f.gray = fp;
  else
    cv::resize(fp, f.gray, target);
  if (final) {
    cv::Mat color;
    if (im.format == PixelFormat::kBgr8)
      color = input;
    else
      cv::cvtColor(input, color,
                   im.format == PixelFormat::kRgb8 ? cv::COLOR_RGB2BGR : cv::COLOR_GRAY2BGR);
    cv::resize(color, f.color, target);
  }
  return f;
}
void ExtractValidDepths(Maps& map, const Lens& lens) {
  for (size_t i = 0; i < map.packed.total(); ++i) {
    auto& p = map.packed.ptr<cv::Vec4f>()[i];
    float& cost = map.cost.ptr<float>()[i];
    if (!(p[3] >= lens.depth_min && p[3] <= lens.depth_max && std::isfinite(cost) &&
          std::isfinite(p.dot(p)))) {
      p = {};
      cost = 2.f;
    }
    map.depth.ptr<float>()[i] = p[3];
  }
}

struct Pending {
  int index;
  std::future<std::pair<Prior, double>> task;
};
struct PendingTasks : std::vector<Pending> {
  ~PendingTasks() {
    for (auto& x : *this)
      if (x.task.valid()) x.task.wait();
  }
};
struct Active {
  int index = -1;
  Pass pass = Pass::Photo;
};

void RunPyramidPass(const Scene& scene, const Options& o, Statistics& stats, ThreadPool& pool,
                    Backend& gpu, const std::vector<Frame>& frames, const Neighbors& refs,
                    int level, int round, bool final_level, const DepthMapStore* input,
                    DepthMapStore& output, const std::atomic<bool>& cancel) {
  // For every neighbor with an earlier input position, consume the new generation.
  // The other edges keep reading the immutable previous generation, even on late dispatch.
  PassDependencies graph(refs, round > 1);
  std::deque<int> ready;
  for (int i = 0; i < int(refs.size()); ++i)
    if (!graph.pending[i]) ready.push_back(i);
  std::vector<Active> active(stats.streams);
  PendingTasks pending;
  pending.reserve(stats.streams + stats.threads);
  int remaining = refs.size();
  int current = -1;
  try {
    while (remaining) {
      Cancelled(cancel);
      bool progress = false, working = false;
      for (int slot = 0; slot < stats.streams; slot++) {
        auto& a = active[slot];
        if (a.index >= 0) {
          current = a.index;
          auto& result = output.data[current];
          if (!gpu.Complete(slot, result.packed.ptr<float>(), result.cost.ptr<float>())) {
            working = true;
            continue;
          }
          progress = true;
          if (a.pass == Pass::Photo && o.planar_prior) {
            pending.push_back(
                {current, pool.Submit([&, i = current] {
                   auto start = Clock::now();
                   cv::Mat mesh;
                   if (o.save_triangulation) {
                     cv::Mat bytes;
                     frames[i].gray.convertTo(bytes, CV_8U);
                     cv::cvtColor(bytes, mesh, cv::COLOR_GRAY2BGR);
                   }
                   auto prior = BuildPlanarPrior(output.data[i], frames[i].lens,
                                                 o.save_triangulation ? &mesh : nullptr);
                   if (o.save_triangulation)
                     DumpMesh(o.diagnostics_directory, level, scene.views[i].view_id, mesh);
                   return std::make_pair(std::move(prior), Ms(start));
                 })});
          } else {
            ExtractValidDepths(result, frames[current].lens);
            --remaining;
            for (int next : graph.next[current])
              if (--graph.pending[next] == 0) ready.push_back(next);
          }
          a.index = -1;
        }
        Prior prior;
        auto it = std::find_if(pending.begin(), pending.end(), [](auto& t) {
          return t.task.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        });
        if (it != pending.end()) {
          current = it->index;
          auto pair = it->task.get();
          prior = std::move(pair.first);
          stats.planar_ms += pair.second;
          pending.erase(it);
          a.pass = Pass::Prior;
        } else {
          if (ready.empty() || int(pending.size()) >= stats.threads) continue;
          current = ready.front();
          ready.pop_front();
          a.pass = round ? Pass::Geometry : Pass::Photo;
        }
        a.index = current;
        Job job{};
        job.view_index = current;
        job.pass = a.pass;
        job.id = scene.views[current].view_id;
        job.final_level = final_level;
        job.level = level;
        job.round = round;
        auto add = [&](int j) {
          auto& v = frames[j];
          job.lenses.push_back(v.lens);
          job.images.push_back({v.gray.ptr<float>(), v.gray.cols, v.gray.rows});
        };
        add(current);
        for (auto j : refs[current]) {
          add(j);
          if (round) {
            auto& z = (round > 1 && j < current ? output : *input).data[j].depth;
            job.depths.push_back({z.ptr<float>(), z.cols, z.rows});
          }
        }
        auto* previous = a.pass == Pass::Prior ? &output : input;
        if (previous) {
          auto& m = previous->data[current];
          job.initial = m.packed.ptr<float>();
          job.cost = m.cost.ptr<float>();
          job.prev_w = m.packed.cols;
          job.prev_h = m.packed.rows;
        }
        if (a.pass == Pass::Prior) job.prior = &prior;
        gpu.Submit(slot, job);
        progress = true;
      }
      if (!progress && remaining) {
        if (!working && pending.empty())
          throw Status{Error::kInternal, "scheduler stalled", "dispatch"};
        auto start = Clock::now();
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        (working ? stats.gpu_wait_ms : stats.cpu_wait_ms) += Ms(start);
      }
    }
  } catch (Status& error) {
    if (current >= 0 && error.view_id < 0) error.view_id = scene.views[current].view_id;
    throw;
  }
}

void DeliverDepthMaps(const Scene& scene, const std::vector<Frame>& frames,
                      const DepthMapStore& store, Statistics& stats, ResultSink& sink,
                      const std::atomic<bool>& cancel) {
  for (size_t i = 0; i < frames.size(); ++i) {
    Cancelled(cancel);
    auto& m = store.data[i];
    size_t n = m.depth.total();
    DepthMap out;
    out.view_id = scene.views[i].view_id;
    out.camera = frames[i].camera;
    out.depth.assign(m.depth.ptr<float>(), m.depth.ptr<float>() + n);
    out.cost.assign(m.cost.ptr<float>(), m.cost.ptr<float>() + n);
    out.normal.resize(3 * n);
    for (size_t j = 0; j < n; ++j)
      std::copy_n(m.packed.ptr<float>() + 4 * j, 3, out.normal.data() + 3 * j);
    stats.pixels += n;
    stats.views[i].valid_pixels = cv::countNonZero(m.depth);
    stats.valid_pixels += stats.views[i].valid_pixels;
    Check(sink.OnDepth(out));
  }
}
}  // namespace
void RunReconstruction(const Scene& scene, Options o, ResultSink& sink, Statistics& stats,
                       const std::atomic<bool>& cancel) {
  auto start = Clock::now();
  auto refs = ValidateScene(scene, o);
  stats.views.resize(scene.views.size());
  int count = refs.size(), levels = 0, sources = 0;
  for (int i = 0; i < count; ++i) {
    levels = std::max(levels, PyramidDownsamplingSteps(scene.views[i].camera, o));
    sources = std::max(sources, int(refs[i].size()));
  }
  if ((o.save_intermediate || o.save_triangulation) &&
      (o.diagnostics_directory.empty() ||
       !std::filesystem::create_directories(o.diagnostics_directory)))
    throw Status{Error::kIo, "diagnostics need a new directory", "initialize"};
  ApplyRuntimeProfile(o, sources, stats);
  std::unique_ptr<ThreadPool> pool;
  const int cores = AvailableThreads();
  size_t max_input_pixels = 0;
  for (const auto& v : scene.views)
    max_input_pixels = std::max(max_input_pixels, size_t(v.image.width) * v.image.height);
  stats.prepare_ms = Ms(start);
  std::unique_ptr<DepthMapStore> previous;
  std::vector<Frame> frames(count);
  for (int level = 0; level <= levels; ++level) {
    Cancelled(cancel);
    auto scale_start = Clock::now();
    int width = 0, height = 0;
    size_t total = 0;
    for (auto& v : scene.views) {
      int edge = std::min(o.max_image_size, int(std::max(v.camera.width, v.camera.height)));
      auto c =
          ScaleCamera(v.camera, edge >> std::max(0, PyramidDownsamplingSteps(v.camera, o) - level));
      width = std::max(width, int(c.width));
      height = std::max(height, int(c.height));
      total += size_t(c.width) * c.height;
    }
    const auto device = Probe(o.device_id);
    const auto plan =
        PlanLevel(o, device.free_bytes, device.bytes_per_pixel, width, height, sources, count,
                  total, max_input_pixels, cores, previous ? previous->resident_bytes : 0);
    if (!pool || stats.threads != plan.threads) {
      pool.reset();
      pool = std::make_unique<ThreadPool>(plan.threads);
    }
    stats.threads = plan.threads;
    stats.streams = plan.streams;
    stats.levels.push_back({level, width, height, plan.threads, plan.streams, device.free_bytes,
                            plan.available, plan.workspace, plan.texture_limit, plan.host_bytes,
                            plan.spill, 0});
    const std::string scratch = plan.spill ? o.scratch_directory : std::string();
    pool->For(count, [&](int i) {
      Cancelled(cancel);
      frames[i] = BuildFrame(scene.views[i], o, level, level == levels);
    });
    auto gpu = CreateBackend(o, stats, width, height, sources + 1, plan);
    stats.pyramid_ms += Ms(scale_start);
    for (int round = 0; round <= o.geometric_iterations; ++round) {
      auto out = std::make_unique<DepthMapStore>(frames, scratch, stats);
      gpu->ResetCache();
      RunPyramidPass(scene, o, stats, *pool, *gpu, frames, refs, level, round, level == levels,
                     previous.get(), *out, cancel);
      if (o.save_intermediate)
        for (int i = 0; i < count; ++i)
          DumpStage(o.diagnostics_directory, level, round, scene.views[i].view_id, frames[i].camera,
                    out->data[i].packed, out->data[i].cost);
      previous = std::move(out);
    }
    stats.levels.back().wall_ms = Ms(scale_start);
  }
  start = Clock::now();
  DeliverDepthMaps(scene, frames, *previous, stats, sink, cancel);
  stats.output_ms = Ms(start);
  auto before = stats.output_ms;
  start = Clock::now();
  FuseDepthMaps(frames, previous->data, refs, o, *pool, sink, stats, cancel);
  stats.fusion_ms = Ms(start) - (stats.output_ms - before);
  Cancelled(cancel);
}
}  // namespace acmmp::detail
