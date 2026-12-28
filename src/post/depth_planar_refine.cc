#include "post/depth_planar_refine.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "core/reconstruction_internal.h"
#include "io/diagnostics.h"
#include "io/scene_io.h"
#include "runtime/thread_pool.h"

namespace acmmp::post {
namespace {
namespace fs = std::filesystem;
using Vec = cv::Vec3f;

struct Pixel {
  Vec n;
  float z = 0;
};

struct Rays {
  float fx_inv, fy_inv, cx, cy;
  Vec operator()(int x, int y) const { return {(x - cx) * fx_inv, (y - cy) * fy_inv, 1.f}; }
};

Vec Unit(Vec v) {
  const float len2 = v.dot(v);
  return len2 > 1.e-12f ? v * (1.f / std::sqrt(len2)) : Vec{};
}

void CheckCamera(const Camera& c) {
  const auto& k = c.intrinsic;
  const auto& t = c.T_cw;
  auto finite = [](double x) { return std::isfinite(float(x)); };
  cv::Matx33d r(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]);
  if (!c.width || !c.height || c.width > INT32_MAX || c.height > INT32_MAX ||
      (uint64_t(c.width) + 2) * (uint64_t(c.height) + 2) > INT32_MAX ||
      !std::all_of(k.begin(), k.end(), finite) || !std::all_of(t.begin(), t.end(), finite) ||
      !(k[0] > 0 && k[4] > 0 && finite(1 / k[0]) && finite(1 / k[4])) || k[1] != 0 || k[3] != 0 ||
      k[6] != 0 || k[7] != 0 || k[8] != 1 || cv::norm(r * r.t() - cv::Matx33d::eye()) > 1.e-4 ||
      cv::determinant(r) < 0 || t[12] || t[13] || t[14] || t[15] != 1)
    throw std::invalid_argument("invalid pinhole camera or T_cw");
}

void CheckOptions(const DepthRefineOptions& o) {
  if (o.bilateral_iters < 0 || o.bilateral_iters > 3 || !(o.sigma_normal > 0) ||
      !(o.sigma_cost > 0) || !std::isfinite(o.sigma_cost + o.sigma_normal) ||
      !(o.plane_alpha >= 0 && o.plane_alpha <= 1))
    throw std::invalid_argument("invalid depth refinement options");
}

// A one-pixel halo of zeros and a disk of radius one prevent jumping over a thin
// edge. Each iteration reads only the previous depth/normal field.
void Smooth(std::vector<Pixel>& pixels, const std::vector<float>& confidence, const Rays& rays,
            int w, int h, const DepthRefineOptions& o) {
  const int stride = w + 2;
  const int offsets[] = {-1, 1, -stride, stride};
  const float spatial = std::exp(-.5f);
  std::vector<Pixel> next(pixels.size());
  for (int pass = 0; pass < o.bilateral_iters; ++pass) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        int i = (y + 1) * stride + x + 1;
        const Pixel& p = pixels[i];
        if (!p.z) continue;
        Vec ray = rays(x, y);
        float total = confidence[i], dz = 0.f;
        Vec n = p.n * total;
        for (int off : offsets) {
          const Pixel& q = pixels[i + off];
          if (std::abs(q.z - p.z) >= .03f * p.z) continue;
          const float denom = q.n.dot(ray);
          if (std::abs(denom) < .05f) continue;
          // n_j . ray_j = n_j . ray_i + n_j . (ray_j - ray_i).
          const float delta = std::abs(off) == 1 ? q.n[0] * rays.fx_inv : q.n[1] * rays.fy_inv;
          const float projected = q.z * (1.f + (off < 0 ? -delta : delta) / denom);
          if (!std::isfinite(projected) || std::abs(projected - p.z) >= .03f * p.z) continue;
          float weight = spatial * confidence[i + off] *
                         std::exp((std::min(1.f, p.n.dot(q.n)) - 1.f) / o.sigma_normal);
          total += weight;
          dz += weight * (projected - p.z);
          n += q.n * weight;
        }
        next[i] = {Unit(n * (1.f / total)), p.z + dz / total};
      }
    }
    pixels.swap(next);
  }
}

float Median(std::vector<float>& v) {
  auto middle = v.begin() + v.size() / 2;
  std::nth_element(v.begin(), middle, v.end());
  if (v.size() % 2) return *middle;
  return .5f * (*middle + *std::max_element(v.begin(), middle));
}

struct Observation {
  Vec xyz;
  float weight;
  float pull;
};

struct Plane {
  Vec n;
  float d = 0;
  float Residual(Vec p) const { return n.dot(p) + d; }
};

bool FitPlane(const std::vector<Observation>& points, float median_z, Plane& plane) {
  // Double precision keeps the second-moment subtraction stable for small distant patches.
  const float huber = .003f * median_z;
  for (int iter = 0; iter < 4; ++iter) {
    double sum = 0;
    cv::Vec3d mean{};
    cv::Matx33d cov = cv::Matx33d::zeros();
    for (const auto& p : points) {
      double weight = p.weight;
      if (iter) weight *= huber / std::max(huber, std::abs(plane.Residual(p.xyz)));
      sum += weight;
      for (int i = 0; i < 3; ++i) {
        const double a = weight * p.xyz[i];
        mean[i] += a;
        for (int j = i; j < 3; ++j) cov(i, j) += a * p.xyz[j];
      }
    }
    if (!(sum > 0)) return false;
    mean *= 1. / sum;
    for (int i = 0; i < 3; ++i)
      for (int j = i; j < 3; ++j) cov(j, i) = cov(i, j) = cov(i, j) / sum - mean[i] * mean[j];
    cv::Vec3d values;
    cv::Matx33d axes;
    if (!cv::eigen(cov, values, axes) || values[1] <= 1.e-8 * values[0] || values[1] <= 0)
      return false;
    plane.n = Vec(float(axes(2, 0)), float(axes(2, 1)), float(axes(2, 2)));
    plane.d = -plane.n.dot(Vec(mean));
  }

  std::vector<float> residuals;
  residuals.reserve(points.size());
  size_t inliers = 0;
  for (const auto& p : points) {
    float r = std::abs(plane.Residual(p.xyz));
    residuals.push_back(r);
    inliers += r < .015f * median_z;
  }
  return 10 * inliers >= 7 * points.size() && Median(residuals) < .015f * median_z;
}

// 5x5 intensity variance identifies textured anchors even on runs that did not save costs.
cv::Mat Texture(const cv::Mat& gray) {
  if (gray.empty()) return {};
  cv::Mat mean, mean2;
  cv::boxFilter(gray, mean, CV_32F, {5, 5});
  cv::sqrBoxFilter(gray, mean2, CV_32F, {5, 5});
  return (mean2 - mean.mul(mean)) * (1.f / 64.f);
}

void PullPlanes(std::vector<Pixel>& pixels, const Rays& rays, const DepthMap& map,
                const cv::Mat& gray, float alpha, DepthRefineStats& stats) {
  int w = int(map.camera.width), h = int(map.camera.height), stride = w + 2;
  const int offsets[] = {-1, 1, -stride, stride};
  const size_t min_size = std::max<size_t>(3, (size_t(w) * h + 199) / 200);
  const float min_cos = std::cos(float(8 * CV_PI / 180));
  cv::Mat texture = Texture(gray);
  std::vector<uint8_t> seen(pixels.size()), border(pixels.size());
  std::vector<int> region;
  std::vector<Observation> obs;
  std::vector<float> depths;
  for (int seed = stride + 1; seed <= h * stride + w; ++seed) {
    if (seen[seed] || !pixels[seed].z) continue;
    region.clear();
    region.push_back(seed);
    seen[seed] = 1;
    for (size_t k = 0; k < region.size(); ++k) {
      int i = region[k];
      const Pixel& p = pixels[i];
      for (int off : offsets) {
        int j = i + off;
        const Pixel& q = pixels[j];
        if (std::abs(p.z - q.z) >= .02f * std::min(p.z, q.z) || p.n.dot(q.n) <= min_cos) {
          border[i] = 1;
        } else if (!seen[j]) {
          seen[j] = 1;
          region.push_back(j);
        }
      }
    }
    if (region.size() < min_size) continue;
    ++stats.regions;
    obs.clear();
    depths.clear();
    for (int i : region) {
      const int y = i / stride - 1, x = i % stride - 1, k = y * w + x;
      float tex = texture.empty() ? 0.f : std::clamp(texture.at<float>(y, x), 0.f, 1.f);
      float conf = map.cost.empty() ? 1.f : std::exp(-std::max(0.f, map.cost[k]) / .12f);
      float weight = conf * (1.f + 6.f * border[i]) * (1.f + 5.f * tex);
      float weak = map.cost.empty() ? 1.f - tex : 1.f - conf;
      float pull = border[i] ? 0.f : alpha * weak * (1.f - .8f * tex);
      depths.push_back(pixels[i].z);
      obs.push_back({rays(x, y) * pixels[i].z, weight, pull});
    }
    Plane plane;
    if (!FitPlane(obs, Median(depths), plane)) continue;
    ++stats.accepted;
    for (size_t k = 0; k < region.size(); ++k) {
      const auto& a = obs[k];
      if (!a.pull) continue;
      Pixel& p = pixels[region[k]];
      const float denom = plane.n.dot(a.xyz);
      if (std::abs(denom) < .1f * p.z || std::abs(plane.n.dot(p.n)) < .85f) continue;
      const float relative_step = -plane.Residual(a.xyz) / denom;
      if (std::abs(relative_step) >= .05f) continue;
      const Vec target = plane.n.dot(p.n) < 0 ? -plane.n : plane.n;
      p.z *= 1.f + a.pull * relative_step;
      p.n = Unit(p.n + (target - p.n) * a.pull);
      ++stats.pulled;
    }
  }
}

std::string ViewName(uint32_t id) {
  std::ostringstream s;
  s << std::setw(8) << std::setfill('0') << id;
  return s.str();
}

Scene ReadCameras(const fs::path& input, const fs::path& scene) {
  if (!fs::exists(input / "views.csv") && !scene.empty())
    return io::ReadViewPairs(scene / "pair.txt");

  std::ifstream in(input / "views.csv");
  std::string line;
  if (!std::getline(in, line) || line.find("view_id,width,height,fx,fy,cx,cy,") != 0)
    throw std::runtime_error("missing or invalid views.csv");
  Scene result;
  std::set<uint32_t> ids;
  while (std::getline(in, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream r(line);
    View& v = result.views.emplace_back();
    Camera& c = v.camera;
    auto& k = c.intrinsic;
    k[8] = 1;
    r >> v.view_id >> c.width >> c.height >> k[0] >> k[4] >> k[2] >> k[5];
    for (auto& x : c.T_cw) r >> x;
    std::string extra;
    if (!r || (r >> extra) || !ids.insert(v.view_id).second)
      throw std::runtime_error("invalid or duplicate views.csv row");
    CheckCamera(c);
  }
  if (!in.eof() || result.views.empty()) throw std::runtime_error("empty or unreadable views.csv");
  return result;
}

void ReadMap(const fs::path& path, Camera& camera, uint32_t channels, std::vector<float>& out) {
  std::ifstream file(path, std::ios::binary);
  uint32_t header[4];
  if (!file.read(reinterpret_cast<char*>(header), sizeof header) || header[0] != 1 ||
      header[3] != channels || !header[1] || !header[2] ||
      uint64_t(header[1]) * header[2] > INT32_MAX ||
      (camera.width && (camera.width != header[2] || camera.height != header[1])))
    throw std::runtime_error("invalid map header: " + path.string());
  camera.height = header[1];
  camera.width = header[2];
  size_t n = size_t(header[1]) * header[2] * channels;
  if (fs::file_size(path) != sizeof header + n * sizeof(float))
    throw std::runtime_error("invalid map length: " + path.string());
  out.resize(n);
  if (!file.read(reinterpret_cast<char*>(out.data()), std::streamsize(n * sizeof(float))))
    throw std::runtime_error("unreadable map: " + path.string());
}

cv::Mat ReadTexture(const fs::path& scene, const std::string& name, Camera& c) {
  if (scene.empty()) return {};
  auto path = scene / "images" / (name + ".jpg");
  if (!fs::exists(path)) path.replace_extension(".png");
  auto gray = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
  if (gray.empty()) throw std::runtime_error("invalid scene image: " + path.string());
  Camera native;
  native.width = gray.cols;
  native.height = gray.rows;
  std::ifstream in(scene / "cams" / (name + "_cam.txt"));
  std::string token;
  if (!(in >> token) || token != "extrinsic") throw std::runtime_error("missing extrinsic " + name);
  for (auto& x : native.T_cw) in >> x;
  if (!(in >> token) || token != "intrinsic") throw std::runtime_error("missing intrinsic " + name);
  for (auto& x : native.intrinsic) in >> x;
  if (!in) throw std::runtime_error("truncated camera " + name);
  CheckCamera(native);
  auto scaled = detail::ScaleCamera(native, int(std::max(c.width, c.height)));
  auto same = [](double a, double b) {
    return std::abs(a - b) <= 1.e-8 * std::max(1., std::abs(a));
  };
  if (c.width != scaled.width || c.height != scaled.height ||
      (c.intrinsic[0] &&
       (!std::equal(c.T_cw.begin(), c.T_cw.end(), scaled.T_cw.begin(), same) ||
        !std::equal(c.intrinsic.begin(), c.intrinsic.end(), scaled.intrinsic.begin(), same))))
    throw std::runtime_error("mismatched scene camera " + name);
  c = scaled;
  cv::resize(gray, gray, {int(c.width), int(c.height)}, 0, 0, cv::INTER_AREA);
  return gray;
}

cv::Mat ReadEdge(const fs::path& path, const Camera& c) {
  cv::Mat edge = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
  if (edge.empty()) throw std::runtime_error("invalid prior edge: " + path.string());
  if (edge.cols != int(c.width) || edge.rows != int(c.height)) {
    // Preserve even one-pixel barriers when reducing a native-resolution prior.
    Camera native;
    native.width = edge.cols;
    native.height = edge.rows;
    auto scaled = detail::ScaleCamera(native, int(std::max(c.width, c.height)));
    if (scaled.width != c.width || scaled.height != c.height)
      throw std::runtime_error("incompatible edge dimensions: " + path.string());
    edge.convertTo(edge, CV_32F);
    cv::resize(edge, edge, {int(c.width), int(c.height)}, 0, 0, cv::INTER_AREA);
    edge = edge > 0;
  }
  return edge;
}
}  // namespace

DepthRefineStats RefineDepth(DepthMap& map, const cv::Mat& edge, const cv::Mat& gray,
                             const DepthRefineOptions& o) {
  CheckOptions(o);
  CheckCamera(map.camera);
  const int w = int(map.camera.width), h = int(map.camera.height), stride = w + 2;
  const size_t count = size_t(w) * h;
  auto invalid = [&](const cv::Mat& im) {
    return !im.empty() && (im.type() != CV_8U || im.size() != cv::Size(w, h));
  };
  if (map.depth.size() != count || map.normal.size() != 3 * count ||
      (!map.cost.empty() && map.cost.size() != count) || invalid(edge) || invalid(gray))
    throw std::invalid_argument("inconsistent map sizes or types");
  DepthRefineStats stats;
  stats.views = 1;
  stats.with_cost = !map.cost.empty();
  stats.with_edge = !edge.empty();
  const auto& k = map.camera.intrinsic;
  Rays rays{float(1 / k[0]), float(1 / k[4]), float(k[2]), float(k[5])};
  // Work relative to the camera center. Translation cancels, and world normals
  // rotate by R_cw on input and by its transpose on output.
  const auto& t = map.camera.T_cw;
  cv::Matx33f r(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]);
  std::vector<Pixel> pixels(size_t(stride) * (h + 2));
  std::vector<float> confidence(pixels.size(), 1.f);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t j = y * w + x, i = (y + 1) * stride + x + 1;
      float z = map.depth[j], cost = map.cost.empty() ? 0.f : map.cost[j];
      Vec n(map.normal.data() + 3 * j);
      float norm2 = n.dot(n);
      if (!std::isfinite(z) || z < 0 || !std::isfinite(cost) || !std::isfinite(norm2))
        throw std::runtime_error("non-finite map or negative depth, view " + ViewName(map.view_id));
      if (!z) continue;
      ++stats.valid;
      if ((!edge.empty() && edge.at<uint8_t>(y, x)) || norm2 < 1.e-12f) continue;
      pixels[i] = {Unit(r * n), z};
      if (!map.cost.empty()) confidence[i] = std::exp(-std::clamp(cost / o.sigma_cost, 0.f, 40.f));
    }
  }
  if (o.bilateral_iters) Smooth(pixels, confidence, rays, w, h, o);
  if (o.plane_alpha) PullPlanes(pixels, rays, map, gray, o.plane_alpha, stats);
  const auto rt = r.t();
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const auto& p = pixels[(y + 1) * stride + x + 1];
      if (!p.z) continue;
      const size_t j = y * w + x;
      map.depth[j] = p.z;
      const Vec n = Unit(rt * p.n);
      std::copy_n(n.val, 3, map.normal.data() + 3 * j);
    }
  }
  return stats;
}

std::vector<DepthMap> ReadDenseMaps(const fs::path& input) {
  std::vector<DepthMap> maps;
  for (const auto& view : ReadCameras(input, {}).views) {
    auto& map = maps.emplace_back();
    map.view_id = view.view_id;
    map.camera = view.camera;
    const auto dir = input / ("2333_" + ViewName(view.view_id));
    ReadMap(dir / "depths_geom.dmb", map.camera, 1, map.depth);
    ReadMap(dir / "normals.dmb", map.camera, 3, map.normal);
  }
  return maps;
}

DepthRefineStats RefineDepthDirectory(const fs::path& input, const fs::path& output,
                                      const fs::path& scene, const fs::path& priors, int threads,
                                      const DepthRefineOptions& options) {
  CheckOptions(options);
  if (threads < 1) throw std::invalid_argument("threads must be positive");
  auto views = ReadCameras(input, scene).views;
  if (views.empty()) throw std::runtime_error("no views");
  std::vector<DepthRefineStats> results(views.size());
  io::ReconstructionWriter index(output, {false, false, false, false});
  detail::ThreadPool pool(std::min(threads, int(views.size())));
  pool.For(int(views.size()), [&](int i) {
    DepthMap map;
    map.view_id = views[i].view_id;
    map.camera = views[i].camera;
    const std::string name = ViewName(map.view_id);
    const auto dir = input / ("2333_" + name);
    ReadMap(dir / "depths_geom.dmb", map.camera, 1, map.depth);
    ReadMap(dir / "normals.dmb", map.camera, 3, map.normal);
    if (fs::exists(dir / "costs.dmb")) ReadMap(dir / "costs.dmb", map.camera, 1, map.cost);
    const auto gray = ReadTexture(scene, name, map.camera);
    cv::Mat edge;
    if (!priors.empty()) edge = ReadEdge(priors / (name + "_edge.png"), map.camera);
    results[i] = RefineDepth(map, edge, gray, options);
    views[i].camera = map.camera;
    const auto dst = output / dir.filename();
    if (!fs::create_directory(dst)) throw std::runtime_error("duplicate view " + name);
    detail::WriteMap(dst / "depths_geom.dmb", map.camera, 1, map.depth.data());
    detail::WriteMap(dst / "normals.dmb", map.camera, 3, map.normal.data());
    if (!map.cost.empty()) detail::WriteMap(dst / "costs.dmb", map.camera, 1, map.cost.data());
  });

  DepthRefineStats total;
  for (size_t i = 0; i < views.size(); ++i) {
    DepthMap row;
    row.view_id = views[i].view_id;
    row.camera = views[i].camera;
    detail::Check(index.OnDepth(row));
    total.views += results[i].views;
    total.with_cost += results[i].with_cost;
    total.with_edge += results[i].with_edge;
    total.valid += results[i].valid;
    total.regions += results[i].regions;
    total.accepted += results[i].accepted;
    total.pulled += results[i].pulled;
  }
  if (fs::exists(input / "input_pairs.txt"))
    fs::copy_file(input / "input_pairs.txt", output / "input_pairs.txt");
  else if (!scene.empty())
    fs::copy_file(scene / "pair.txt", output / "input_pairs.txt");
  return total;
}
}  // namespace acmmp::post
