#include "io/scene_io.h"

#include <cstring>
#include <iomanip>
#include <opencv2/imgcodecs.hpp>
#include <sstream>

#include "io/config_reader.h"
#include "io/diagnostics.h"
#include "runtime/thread_pool.h"

namespace acmmp::io {
namespace {
std::string Id(uint32_t id) {
  std::ostringstream s;
  s << std::setw(8) << std::setfill('0') << id;
  return s.str();
}
}  // namespace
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
SceneInput LoadScene(const fs::path& path, int threads) {
  SceneInput result;
  result.scene = ReadViewPairs(path / "pair.txt");
  int n = int(result.scene.views.size());
  result.pixels.resize(n);
  detail::ThreadPool pool(std::min(n, threads));
  pool.For(n, [&](int i) {
    auto& v = result.scene.views[i];
    auto name = Id(v.view_id);
    auto& c = v.camera;
    std::ifstream in(path / "cams" / (name + "_cam.txt"));
    std::string token;
    if (!(in >> token) || token != "extrinsic")
      throw std::runtime_error("missing extrinsic " + name);
    for (auto& e : c.T_cw) in >> e;
    if (!(in >> token) || token != "intrinsic")
      throw std::runtime_error("missing intrinsic " + name);
    for (auto& e : c.intrinsic) in >> e;
    double step, count;
    if (!(in >> c.depth_min >> step >> count >> c.depth_max))
      throw std::runtime_error("invalid depths " + name);
    c.depth_min *= .6;
    c.depth_max *= 1.2;
    auto file = path / "images" / (name + ".jpg");
    if (!fs::exists(file)) file.replace_extension(".png");
    auto& m = result.pixels[i];
    m = cv::imread(file.string(), cv::IMREAD_COLOR);
    if (m.empty()) throw std::runtime_error("failed to decode " + file.string());
    c.width = m.cols;
    c.height = m.rows;
    v.image = {m.data, c.width, c.height, uint32_t(m.step), PixelFormat::kBgr8};
  });
  return result;
}
void LoadReconstructionConfig(const fs::path& path, Options& o, OutputOptions& flags) {
  cv::FileStorage file(path.string(), cv::FileStorage::READ);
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
  // Do not silently interpret a retired experimental configuration as plain fusion.
  int legacy_stage = 0;
  ReadConfigValue(fusion, "fusion_stage", legacy_stage);
  if (legacy_stage != 0)
    throw std::invalid_argument("unsupported fusion_stage: only 0 is available");
  FIELD(fusion, min_consistent_views);
  FIELD(fusion, max_reprojection_error_px);
  FIELD(fusion, max_relative_depth_error);
#undef FIELD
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
#undef STAT
}
}  // namespace acmmp::io
