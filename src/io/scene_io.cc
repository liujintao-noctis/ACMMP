#include "io/scene_io.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>

#include "indoor_config.h"
#include "io/diagnostics.h"
#include "patchmatch/apd_config.h"
#include "runtime/thread_pool.h"

namespace acmmp::io {
namespace {
std::string Id(uint32_t id) {
  std::ostringstream s;
  s << std::setw(8) << std::setfill('0') << id;
  return s.str();
}
cv::Mat ReadPriorDmb(const fs::path& path, uint32_t orig_w, uint32_t orig_h, uint32_t dst_w,
                     uint32_t dst_h, uint32_t channels) {
  std::ifstream file(path, std::ios::binary);
  uint32_t header[4];
  if (!file.read(reinterpret_cast<char*>(header), sizeof header) || header[0] != 1 ||
      header[3] != channels)
    throw std::runtime_error("invalid prior map header or length: " + path.string());
  const bool match_orig = (header[2] == orig_w && header[1] == orig_h);
  const bool match_dst = (header[2] == dst_w && header[1] == dst_h);
  if (!match_orig && !match_dst)
    throw std::runtime_error("invalid prior map header or length: " + path.string());
  const uint32_t w = header[2], h = header[1];
  const size_t bytes = size_t(w) * h * sizeof(float) * channels;
  if (fs::file_size(path) != sizeof header + bytes)
    throw std::runtime_error("invalid prior map header or length: " + path.string());
  cv::Mat m(h, w, CV_MAKETYPE(CV_32F, channels));
  if (!file.read(reinterpret_cast<char*>(m.data), std::streamsize(bytes)))
    throw std::runtime_error("unreadable prior map: " + path.string());
  return m;
}
cv::Mat DownsamplePriorFloat(const cv::Mat& src, uint32_t tw, uint32_t th) {
  const int sw = src.cols, sh = src.rows, ch = src.channels();
  cv::Mat dst(int(th), int(tw), src.type());
  const float sx = float(sw) / tw, sy = float(sh) / th;
  for (uint32_t y = 0; y < th; ++y) {
    const int src_y = std::clamp(int((y + 0.5f) * sy), 0, sh - 1);
    const float* srow = src.ptr<float>(src_y);
    float* drow = dst.ptr<float>(int(y));
    for (uint32_t x = 0; x < tw; ++x) {
      const int src_x = std::clamp(int((x + 0.5f) * sx), 0, sw - 1);
      std::memcpy(drow + size_t(x) * ch, srow + size_t(src_x) * ch, sizeof(float) * ch);
    }
  }
  return dst;
}
cv::Mat DownsamplePriorEdge(const cv::Mat& src, uint32_t tw, uint32_t th) {
  const int sw = src.cols, sh = src.rows;
  cv::Mat dst(int(th), int(tw), CV_8UC1, cv::Scalar(0));
  const float sx = float(sw) / tw, sy = float(sh) / th;
  for (uint32_t y = 0; y < th; ++y) {
    const int y0 = std::clamp(int(std::floor(y * sy)), 0, sh - 1);
    const int y1 = std::clamp(int(std::ceil((y + 1) * sy)) - 1, y0, sh - 1);
    uint8_t* drow = dst.ptr<uint8_t>(int(y));
    for (uint32_t x = 0; x < tw; ++x) {
      const int x0 = std::clamp(int(std::floor(x * sx)), 0, sw - 1);
      const int x1 = std::clamp(int(std::ceil((x + 1) * sx)) - 1, x0, sw - 1);
      uint8_t e = 0;
      for (int ey = y0; ey <= y1 && !e; ++ey) {
        const uint8_t* srow = src.ptr<uint8_t>(ey);
        for (int ex = x0; ex <= x1; ++ex) {
          if (srow[ex]) {
            e = 255;
            break;
          }
        }
      }
      drow[x] = e;
    }
  }
  return dst;
}
}  // namespace
cv::Mat ReadPriorEdge(const fs::path& path, cv::Size native, cv::Size target) {
  auto edge = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
  if (edge.empty() || (edge.size() != native && edge.size() != target))
    throw std::runtime_error("invalid prior edge map: " + path.string());
  return edge.size() == target ? edge : DownsamplePriorEdge(edge, target.width, target.height);
}

Scene ReadViewPairs(const fs::path& path) {
  Scene result;
  std::ifstream pairs(path);
  int n;
  if (!(pairs >> n) || n < 1) throw std::runtime_error("invalid pair.txt");
  for (int i = 0; i < n; ++i) {
    View& v = result.views.emplace_back();
    int num;
    if (!(pairs >> v.view_id >> num) || num < 0) throw std::runtime_error("truncated pair.txt");
    for (int k = 0; k < num; k++) {
      uint32_t id;
      float score;
      if (!(pairs >> id >> score)) throw std::runtime_error("invalid neighbor");
      if (score > 0) v.source_view_ids.push_back(id);
    }
  }
  return result;
}
Camera ReadCameraFile(const fs::path& path, uint32_t id) {
  auto name = Id(id);
  Camera c;
  std::ifstream in(path / "cams" / (name + "_cam.txt"));
  std::string token;
  if (!(in >> token) || token != "extrinsic") throw std::runtime_error("missing extrinsic " + name);
  for (auto& e : c.T_cw) in >> e;
  if (!(in >> token) || token != "intrinsic") throw std::runtime_error("missing intrinsic " + name);
  for (auto& e : c.intrinsic) in >> e;
  double step, count;
  if (!(in >> c.depth_min >> step >> count >> c.depth_max))
    throw std::runtime_error("invalid depths " + name);
  c.depth_min *= .6;
  c.depth_max *= 1.2;
  return c;
}
fs::path ImagePath(const fs::path& path, uint32_t id) {
  auto name = Id(id);
  auto file = path / "images" / (name + ".jpg");
  if (!fs::exists(file)) file.replace_extension(".png");
  return file;
}
SceneInput LoadScene(const fs::path& path, int threads, const fs::path& priors_dir, int max_edge,
                     bool load_prior_normals) {
  return LoadSelectedScene(path, ReadViewPairs(path / "pair.txt"), threads, priors_dir, max_edge,
                           load_prior_normals);
}
SceneInput LoadSelectedScene(const fs::path& path, Scene views, int threads,
                             const fs::path& priors_dir, int max_edge, bool load_prior_normals) {
  SceneInput result;
  result.scene = std::move(views);
  int n = int(result.scene.views.size());
  result.pixels.resize(n);
  const bool load_priors = !priors_dir.empty();
  if (load_priors) {
    if (!fs::is_directory(priors_dir))
      throw std::runtime_error("invalid prior directory: " + priors_dir.string());
    result.prior_depths.resize(n);
    if (load_prior_normals) result.prior_normals.resize(n);
    result.prior_confs.resize(n);
    result.prior_edges.resize(n);
  }
  detail::ThreadPool pool(std::min(n, threads));
  pool.For(n, [&](int i) {
    auto& v = result.scene.views[i];
    auto name = Id(v.view_id);
    auto& c = v.camera;
    c = ReadCameraFile(path, v.view_id);
    auto file = ImagePath(path, v.view_id);
    auto& m = result.pixels[i];
    m = cv::imread(file.string(), cv::IMREAD_COLOR);
    if (m.empty()) throw std::runtime_error("failed to decode " + file.string());
    const uint32_t orig_w = uint32_t(m.cols), orig_h = uint32_t(m.rows);
    c.width = orig_w;
    c.height = orig_h;
    const uint32_t native_edge = std::max(orig_w, orig_h);
    // Only align the input to target-sized priors. The legacy pyramid converts
    // native BGR to float grayscale before resizing each level independently.
    if (load_priors && max_edge > 0 && uint32_t(max_edge) < native_edge) {
      c = detail::ScaleCamera(c, max_edge);
      cv::Mat resized;
      cv::resize(m, resized, cv::Size(int(c.width), int(c.height)));
      m = std::move(resized);
    }
    v.image = {m.data, c.width, c.height, uint32_t(m.step), PixelFormat::kBgr8};
    if (load_priors) {
      auto depth_path = priors_dir / (name + "_depth.dmb");
      if (fs::is_regular_file(depth_path)) {
        cv::Mat depth = ReadPriorDmb(depth_path, orig_w, orig_h, c.width, c.height, 1);
        result.prior_depths[i] =
            (uint32_t(depth.cols) != c.width || uint32_t(depth.rows) != c.height)
                ? DownsamplePriorFloat(depth, c.width, c.height)
                : depth;
        v.prior.depth = result.prior_depths[i].ptr<float>();
        v.prior.width = c.width;
        v.prior.height = c.height;
        auto normal_path = priors_dir / (name + "_normal.dmb");
        if (load_prior_normals && fs::is_regular_file(normal_path)) {
          cv::Mat normal = ReadPriorDmb(normal_path, orig_w, orig_h, c.width, c.height, 3);
          result.prior_normals[i] =
              (uint32_t(normal.cols) != c.width || uint32_t(normal.rows) != c.height)
                  ? DownsamplePriorFloat(normal, c.width, c.height)
                  : normal;
          v.prior.normal = result.prior_normals[i].ptr<float>();
        }
        auto conf_path = priors_dir / (name + "_conf.dmb");
        if (fs::is_regular_file(conf_path)) {
          cv::Mat conf = ReadPriorDmb(conf_path, orig_w, orig_h, c.width, c.height, 1);
          result.prior_confs[i] =
              (uint32_t(conf.cols) != c.width || uint32_t(conf.rows) != c.height)
                  ? DownsamplePriorFloat(conf, c.width, c.height)
                  : conf;
          v.prior.confidence = result.prior_confs[i].ptr<float>();
        }
        auto edge_path = priors_dir / (name + "_edge.png");
        if (fs::is_regular_file(edge_path)) {
          result.prior_edges[i] = ReadPriorEdge(edge_path, {int(orig_w), int(orig_h)}, m.size());
          v.prior.edge = result.prior_edges[i].ptr<uint8_t>();
        }
      }
    }
  });
  if (load_priors && std::none_of(result.scene.views.begin(), result.scene.views.end(),
                                  [](const View& view) { return view.prior.depth; }))
    throw std::runtime_error("no matching depth priors in " + priors_dir.string());
  return result;
}
bool UseFusionPriors(const Options& o, const AccuracyOptions& accuracy, const fs::path& dir) {
  if (o.fusion_mode != 1) return false;
  if (o.fusion.prior_completion && dir.empty())
    throw std::invalid_argument("verified prior completion requires --priors DIR");
  return !dir.empty() && (o.fusion.prior_completion ||
                          (o.fusion.joint_consistency && accuracy.joint_prior_penalty > 0.f));
}

void AttachFusionPriors(const Scene& scene, Options& o) {
  o.fusion.priors.clear();
  o.fusion.priors.reserve(scene.views.size());
  for (const auto& v : scene.views) {
    const auto& p = v.prior;
    if (p.width != v.camera.width || p.height != v.camera.height || !p.depth || !p.confidence ||
        (o.fusion.prior_completion && (!p.edge || !p.normal)))
      throw std::invalid_argument("missing or misaligned priors for view " +
                                  std::to_string(v.view_id));
    o.fusion.priors.push_back(p);
  }
}

void LoadPatchMatchConfig(const fs::path& path, Options& o, OutputOptions& flags,
                          PerformanceOptions& performance, AccuracyOptions& accuracy) {
  cv::FileStorage file;
  if (path.empty())
    file.open(kIndoorConfig, cv::FileStorage::READ | cv::FileStorage::MEMORY);
  else
    file.open(path.string(), cv::FileStorage::READ);
  if (!file.isOpened()) throw std::runtime_error("cannot open config " + path.string());
  auto runtime = file["runtime"], mvs = file["reconstruction"], fusion = file["fusion"];
#define FIELD(section, field) ReadConfigValue(section, #field, o.field)
  FIELD(runtime, device_id);
  FIELD(runtime, cpu_threads);
  FIELD(runtime, gpu_streams);
  FIELD(runtime, gpu_memory_budget_mb);
  FIELD(runtime, gpu_memory_reserve_mb);
  FIELD(runtime, host_memory_budget_mb);
  FIELD(runtime, profile_path);
  FIELD(mvs, max_image_size);
  FIELD(mvs, min_scale_size);
  FIELD(mvs, patch_size);
  FIELD(mvs, radius_increment);
  FIELD(mvs, sigma_spatial);
  FIELD(mvs, sigma_color);
  FIELD(mvs, top_k);
  FIELD(mvs, patchmatch_iterations);
  FIELD(mvs, geometric_iterations);
  FIELD(mvs, planar_prior);
  FIELD(mvs, random_seed);
  FIELD(mvs, edge_aware_planar_prior);
  FIELD(mvs, planar_max_normal_angle_deg);
  FIELD(mvs, planar_max_plane_residual_rel);
  FIELD(mvs, planar_max_edge_grad);
  FIELD(mvs, low_light_clahe);
  FIELD(mvs, low_light_clahe_clip);
  FIELD(mvs, use_external_prior);
  FIELD(mvs, external_prior_edge_mask);
  FIELD(mvs, external_prior_completion);
  FIELD(mvs, external_prior_skip_delaunay);
  FIELD(mvs, external_prior_weight);
  FIELD(mvs, external_prior_low_tex_var);
  FIELD(mvs, external_prior_cost_thresh);
  FIELD(mvs, center_cross);
  FIELD(mvs, adaptive_propagation);
  FIELD(mvs, spherical_refinement);
  FIELD(mvs, external_prior_depth_sigma_rel);
  FIELD(mvs, external_prior_angle_sigma_deg);
  FIELD(mvs, external_prior_depth_edge_rel);
  FIELD(mvs, external_prior_completion_conf);
  FIELD(mvs, external_prior_apd);
  FIELD(mvs, apd_max_radius);
  FIELD(mvs, apd_num_anchors);
  FIELD(mvs, apd_strong_var);
  FIELD(mvs, apd_center_weight);
  FIELD(mvs, apd_plane_rel);
  FIELD(mvs, apd_taps);
  FIELD(mvs, apd_trigger_cost);
  FIELD(mvs, apd_min_conf);
  FIELD(mvs, external_prior_diffuse);
  if (!mvs["external_prior_protect_converged"].empty()) {
    bool enabled = false;
    ReadConfigValue(mvs, "external_prior_protect_converged", enabled);
    SetPriorProtection(o, enabled);
  }
  ReadConfigValue(mvs, "final_patchmatch_iterations", performance.final_patchmatch_iterations);
  ReadConfigValue(mvs, "final_geometric_iterations", performance.final_geometric_iterations);
  // Do not silently interpret a retired experimental configuration as plain fusion.
  int legacy_stage = 0;
  ReadConfigValue(fusion, "fusion_stage", legacy_stage);
  if (legacy_stage != 0)
    throw std::invalid_argument("unsupported fusion_stage: only 0 is available");
  FIELD(fusion, min_consistent_views);
  FIELD(fusion, max_reprojection_error_px);
  FIELD(fusion, max_relative_depth_error);
  FIELD(fusion, fusion_mode);
  FIELD(fusion, max_normal_angle_deg);
  FIELD(fusion, min_free_space_violations);
  FIELD(fusion, free_space_ratio);
#undef FIELD
  ReadFusionConfig(fusion, o.fusion, accuracy);
  auto output = file["output"];
  ReadConfigValue(output, "save_depth", flags.save_depth);
  ReadConfigValue(output, "save_normal", flags.save_normal);
  ReadConfigValue(output, "save_cost", flags.save_cost);
  ReadConfigValue(output, "save_intermediate", o.save_intermediate);
  ReadConfigValue(output, "save_triangulation", o.save_triangulation);
  ReadConfigValue(output, "save_point_cloud", flags.save_point_cloud);
}
ReconstructionWriter::ReconstructionWriter(fs::path dir, OutputOptions flags)
    : dir_(dir), flags_(flags) {
  if (!fs::create_directories(dir_))
    throw std::runtime_error("output already exists: " + dir_.string());
  index_.exceptions(std::ios::badbit | std::ios::failbit);
  index_.open(dir_ / "views.csv");
  index_ << "view_id,width,height,fx,fy,cx,cy";
  for (int i = 0; i < 16; ++i) index_ << ",T_cw_" << i;
  index_ << "\n" << std::setprecision(17);
  if (flags_.save_point_cloud) {
    ply_.exceptions(std::ios::badbit | std::ios::failbit);
    ply_.open(dir_ / "ACMMP_model.ply", std::ios::binary);
    ply_ << "ply\nformat binary_little_endian 1.0\nelement vertex ";
    count_pos_ = ply_.tellp();
    ply_ << std::setw(20) << 0
         << "\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty "
            "float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar "
            "blue\nend_header\n";
  }
}
Status ReconstructionWriter::OnDepth(const DepthMap& m) {
  const auto& c = m.camera;
  const auto& k = c.intrinsic;
  index_ << m.view_id << ',' << c.width << ',' << c.height << ',' << k[0] << ',' << k[4] << ','
         << k[2] << ',' << k[5];
  for (double x : c.T_cw) index_ << ',' << x;
  index_ << '\n';
  auto dir = dir_ / ("2333_" + Id(m.view_id));
  if (flags_.save_depth || flags_.save_normal || flags_.save_cost) fs::create_directory(dir);
  if (flags_.save_depth) detail::WriteMap(dir / "depths_geom.dmb", c, 1, m.depth.data());
  if (flags_.save_normal) detail::WriteMap(dir / "normals.dmb", c, 3, m.normal.data());
  if (flags_.save_cost) detail::WriteMap(dir / "costs.dmb", c, 1, m.cost.data());
  return {};
}
Status ReconstructionWriter::OnPoints(const Point* p, size_t n) {
  if (flags_.save_point_cloud) {
    std::vector<char> bytes(27 * n);
    for (size_t i = 0; i < n; ++i) {
      auto* b = bytes.data() + i * 27;
      memcpy(b, p[i].xyz.data(), 12);
      memcpy(b + 12, p[i].normal.data(), 12);
      memcpy(b + 24, p[i].rgb.data(), 3);
    }
    ply_.write(bytes.data(), bytes.size());
  }
  count_ += n;
  return {};
}
void ReconstructionWriter::Finish(const Statistics& s) {
  if (flags_.save_point_cloud) {
    ply_.seekp(count_pos_);
    ply_ << std::setw(20) << count_;
    ply_.close();
  }
  index_.close();
  if (!s.levels.empty()) {
    std::ofstream levels;
    levels.exceptions(std::ios::badbit | std::ios::failbit);
    levels.open(dir_ / "levels.csv");
    levels << "level,width,height,cpu_threads,gpu_streams,free_bytes,budget_bytes,workspace_bytes,"
              "texture_limit,host_bytes,spill,wall_ms\n";
    for (const auto& v : s.levels)
      levels << v.level << ',' << v.width << ',' << v.height << ',' << v.threads << ',' << v.streams
             << ',' << v.free_bytes << ',' << v.budget_bytes << ',' << v.workspace_bytes << ','
             << v.texture_limit << ',' << v.host_bytes << ',' << v.spill << ',' << v.wall_ms
             << '\n';
    levels.close();
  }
  if (!s.views.empty()) {
    std::ofstream views;
    views.exceptions(std::ios::badbit | std::ios::failbit);
    views.open(dir_ / "matching.csv");
    views << "view_id,source_count,initial_top_k,valid_depth_pixels,kernel_ms\n";
    for (const auto& v : s.views)
      views << v.view_id << ',' << v.source_count << ',' << v.initial_top_k << ',' << v.valid_pixels
            << ',' << v.kernel_ms << '\n';
    views.close();
  }
  cv::FileStorage out((dir_ / "stats.json").string(), cv::FileStorage::WRITE);
  if (!out.isOpened()) throw std::runtime_error("cannot write stats");
  out << "hardware" << s.hardware;
#define STAT(x) out << #x << double(s.x)
  STAT(total_ms);
  STAT(prepare_ms);
  STAT(pyramid_ms);
  STAT(planar_ms);
  STAT(upload_ms);
  STAT(download_ms);
  STAT(photo_ms);
  STAT(prior_ms);
  STAT(geom_ms);
  STAT(jbu_ms);
  STAT(fusion_ms);
  STAT(output_ms);
  STAT(gpu_wait_ms);
  STAT(cpu_wait_ms);
  STAT(problems);
  STAT(pixels);
  STAT(valid_pixels);
  STAT(points);
  STAT(gpu_bytes);
  STAT(texture_uploads);
  STAT(scratch_bytes);
  STAT(threads);
  STAT(streams);
  STAT(tuned);
  if (!s.levels.empty()) {
    out << "compact_apd_update_launches" << double(apd.compact_update_launches)
        << "apd_reference_cache_hits" << double(apd.reference_cache_hits);
  }
#undef STAT
}

void ReconstructionWriter::WriteFusionSummary(const Options& o, const AccuracyOptions& requested,
                                              const Statistics& stats, size_t cost_views) const {
  const auto accuracy = detail::EffectiveAccuracy(o, requested);
  cv::FileStorage file((dir_ / "fusion.json").string(), cv::FileStorage::WRITE);
  if (!file.isOpened()) throw std::runtime_error("cannot write fusion report");
  file << "fusion_mode" << o.fusion_mode << "max_normal_angle_deg" << o.max_normal_angle_deg
       << "min_free_space_violations" << o.min_free_space_violations << "free_space_ratio"
       << o.free_space_ratio << "min_consistent_views" << o.min_consistent_views
       << "max_reprojection_error_px" << o.max_reprojection_error_px << "max_relative_depth_error"
       << o.max_relative_depth_error << "input_valid" << double(stats.valid_pixels) << "emitted"
       << double(stats.points);
  if (o.fusion_mode != 1) return;
  file << "cost_views" << int(cost_views) << "prior_views" << int(o.fusion.priors.size());
  auto write = [&](const char* key, auto value) { file << key << value; };
  FusionFields(o.fusion, write);
  FusionAccuracyFields(accuracy, write);
  if (accuracy.NeedsJointSample())
    file << "joint_sample_positions" << double(sample.positions) << "joint_sample_eligible"
         << double(sample.eligible) << "joint_sample_passed" << double(sample.passed)
         << "joint_support_cap" << sample.support_cap << "high_coverage_views"
         << int(std::count(sample.high_coverage.begin(), sample.high_coverage.end(), 1));
}
}  // namespace acmmp::io
