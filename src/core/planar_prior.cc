#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include "core/reconstruction_internal.h"
namespace acmmp::detail {
namespace {
float EdgeCross(cv::Point a, cv::Point b, float px, float py) {
  return (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
}
bool TriangleHasStrongEdge(const cv::Mat& gray, cv::Point a, cv::Point b, cv::Point d,
                           float max_grad) {
  auto edge_jump = [&](cv::Point p0, cv::Point p1) {
    float len = float(cv::norm(p1 - p0));
    int steps = std::max(2, std::min(16, int(len / 4.f)));
    float prev = gray.at<float>(p0.y, p0.x);
    for (int s = 1; s <= steps; ++s) {
      float t = float(s) / steps;
      int x = std::clamp(int(std::lround(p0.x + t * (p1.x - p0.x))), 0, gray.cols - 1);
      int y = std::clamp(int(std::lround(p0.y + t * (p1.y - p0.y))), 0, gray.rows - 1);
      float cur = gray.at<float>(y, x);
      if (std::abs(cur - prev) > max_grad) return true;
      prev = cur;
    }
    return false;
  };
  return edge_jump(a, b) || edge_jump(b, d) || edge_jump(d, a);
}
bool ValidUnitNormal(const cv::Vec3f& n) {
  float norm2 = n.dot(n);
  return std::isfinite(norm2) && norm2 > 0.25f && norm2 < 2.25f;
}
}  // namespace

Prior BuildPlanarPrior(const Maps& maps, const Lens& c, cv::Mat* mesh, const cv::Mat* gray,
                       const Options* options) {
  const bool edge_aware = options && options->edge_aware_planar_prior;
  const float cos_thresh =
      edge_aware ? std::cos(options->planar_max_normal_angle_deg * float(CV_PI / 180.0)) : -1.f;
  const float plane_res_rel = edge_aware ? options->planar_max_plane_residual_rel : 1e9f;
  const float max_edge_grad = edge_aware ? options->planar_max_edge_grad : 1e9f;
  const auto& cost = maps.cost;
  cv::Rect bounds(0, 0, c.width, c.height);
  cv::Subdiv2D subdiv(bounds);
  int count = 0;
  // Preserve insertion order: ties in a Delaunay triangulation are order dependent.
  for (int x = 0; x < c.width; x += kPriorSupportCell)
    for (int y = 0; y < c.height; y += kPriorSupportCell) {
      float best = .1f;
      cv::Point q(-1, -1);
      for (int i = x; i < std::min(x + kPriorSupportCell, c.width); ++i)
        for (int j = y; j < std::min(y + kPriorSupportCell, c.height); ++j) {
          const float v = cost.at<float>(j, i);
          if (v < best) {
            if (edge_aware) {
              const auto nd = maps.packed.at<cv::Vec4f>(j, i);
              if (!(nd[3] >= c.depth_min && nd[3] <= c.depth_max) ||
                  !ValidUnitNormal({nd[0], nd[1], nd[2]}))
                continue;
            }
            best = v;
            q = {i, j};
          }
        }
      if (q.x >= 0) {
        subdiv.insert(q);
        ++count;
      }
    }
  Prior out;
  out.planes.resize(cost.total() * 4);
  out.mask.resize(cost.total());
  if (count < 3) return out;
  std::vector<cv::Vec6f> triangles;
  subdiv.getTriangleList(triangles);
  std::vector<float> ray_x(c.width), ray_y(c.height);
  for (int x = 0; x < c.width; ++x) ray_x[x] = (x - c.K[2]) / c.K[0];
  for (int y = 0; y < c.height; ++y) ray_y[y] = (y - c.K[5]) / c.K[4];
  auto ray = [&](cv::Point p) { return cv::Vec3f(ray_x[p.x], ray_y[p.y], 1.f); };
  auto xyz = [&](cv::Point p) { return ray(p) * maps.packed.at<cv::Vec4f>(p)[3]; };
  auto cam_normal = [&](cv::Point p) {
    auto nd = maps.packed.at<cv::Vec4f>(p);
    return cv::Matx33f(c.R) * cv::Vec3f(nd[0], nd[1], nd[2]);
  };
  struct Plane {
    cv::Vec3f normal;
    float distance;
  };
  std::vector<Plane> planes;
  planes.reserve(triangles.size());
  std::vector<int> owner(cost.total(), -1);
  for (const auto& t : triangles) {
    cv::Point a(t[0], t[1]), b(t[2], t[3]), d(t[4], t[5]);
    if (!bounds.contains(a) || !bounds.contains(b) || !bounds.contains(d)) continue;
    // Plane through three support points, oriented toward the camera.
    auto p = xyz(a);
    auto pb = xyz(b);
    auto pd = xyz(d);
    cv::Vec3f n = (pb - p).cross(pd - p);
    double length = cv::norm(n);
    if (!(length > 0)) continue;
    n *= float((n.dot(p) > 0 ? -1. : 1.) / length);
    if (edge_aware) {
      // Reject degenerate slivers and cross-boundary / cross-surface triangles.
      const float area = std::abs(EdgeCross(a, b, float(d.x), float(d.y)));
      const float perim =
          float(cv::norm(a - b) + cv::norm(b - d) + cv::norm(d - a));
      if (area < 4.f || area < 0.01f * perim * perim * 0.1f) continue;
      cv::Vec3f na = cam_normal(a), nb = cam_normal(b), nd_n = cam_normal(d);
      const float len_a = float(cv::norm(na)), len_b = float(cv::norm(nb)),
                  len_d = float(cv::norm(nd_n));
      if (!(len_a > 0 && len_b > 0 && len_d > 0)) continue;
      na /= len_a;
      nb /= len_b;
      nd_n /= len_d;
      if (na.dot(nb) < cos_thresh || nb.dot(nd_n) < cos_thresh || na.dot(nd_n) < cos_thresh)
        continue;
      if (std::abs(n.dot(na)) < cos_thresh || std::abs(n.dot(nb)) < cos_thresh ||
          std::abs(n.dot(nd_n)) < cos_thresh)
        continue;
      cv::Vec3f n_avg = na + nb + nd_n;
      const float navg_len = float(cv::norm(n_avg));
      if (!(navg_len > 1e-4f)) continue;
      n_avg /= navg_len;
      const float zmax = std::max({p[2], pb[2], pd[2]});
      if (std::abs(n_avg.dot(pb - p)) > plane_res_rel * zmax ||
          std::abs(n_avg.dot(pd - p)) > plane_res_rel * zmax)
        continue;
      if (gray && !gray->empty() && TriangleHasStrongEdge(*gray, a, b, d, max_edge_grad)) continue;
    }
    if (mesh) {
      for (auto line : {std::pair{a, b}, std::pair{b, d}, std::pair{d, a}})
        cv::line(*mesh, line.first, line.second, cv::Scalar(0, 0, 255));
    }
    const int index = int(planes.size());
    planes.push_back({n, -n.dot(p)});
    if (edge_aware) {
      // Fast exact integer bounding-box barycentric scanline rasterization.
      const int min_x = std::max(0, std::min({a.x, b.x, d.x}));
      const int max_x = std::min(c.width - 1, std::max({a.x, b.x, d.x}));
      const int min_y = std::max(0, std::min({a.y, b.y, d.y}));
      const int max_y = std::min(c.height - 1, std::max({a.y, b.y, d.y}));
      const float signed_area = EdgeCross(a, b, float(d.x), float(d.y));
      if (std::abs(signed_area) < 1e-5f) continue;
      const float sign = signed_area > 0 ? 1.f : -1.f;
      for (int y = min_y; y <= max_y; ++y) {
        int row = y * c.width;
        for (int x = min_x; x <= max_x; ++x) {
          float w0 = EdgeCross(b, d, float(x), float(y)) * sign;
          float w1 = EdgeCross(d, a, float(x), float(y)) * sign;
          float w2 = EdgeCross(a, b, float(x), float(y)) * sign;
          if (w0 >= 0 && w1 >= 0 && w2 >= 0) owner[size_t(row) + x] = index;
        }
      }
    } else {
      float step = 1.f / std::max({cv::norm(a - b), cv::norm(a - d), cv::norm(b - d)});
      // Preserve the raster sample order and give each pixel to its last
      // covering triangle, even when that plane is outside the depth range.
      for (float u = 0; u < 1; u += step)
        for (float v = 0; v < 1 - u; v += step) {
          int x = int(u * a.x + v * b.x + (1. - u - v) * d.x);
          int y = int(u * a.y + v * b.y + (1. - u - v) * d.y);
          owner[size_t(y) * c.width + x] = index;
        }
    }
  }
  for (int y = 0; y < c.height; ++y)
    for (int x = 0; x < c.width; ++x) {
      const size_t pixel = size_t(y) * c.width + x;
      const int index = owner[pixel];
      if (index < 0) continue;
      const auto& p = planes[index];
      const float z = -p.distance / p.normal.dot(ray({x, y}));
      if (z >= c.depth_min && z <= c.depth_max) {
        out.mask[pixel] = 1;
        const float plane[] = {p.normal[0], p.normal[1], p.normal[2], p.distance};
        std::copy_n(plane, 4, out.planes.data() + 4 * pixel);
      }
    }
  return out;
}

void PackExternalPrior(const PriorView& prior, const Lens& c, const Options& options,
                       std::vector<float>& planes, std::vector<float>& meta) {
  const size_t n = size_t(c.width) * c.height;
  planes.assign(4 * n, 0.f);
  meta.assign(4 * n, 0.f);
  if (!prior.depth || !prior.width || !prior.height) return;
  const int sw = int(prior.width), sh = int(prior.height);
  const float sx = float(sw) / c.width;
  const float sy = float(sh) / c.height;
  const float edge_rel = options.external_prior_depth_edge_rel;
  // Pass 1: sample nearest-aligned depth, normal, conf, and explicit edge at target level.
  for (int y = 0; y < c.height; ++y) {
    const int src_y = std::clamp(int((y + 0.5f) * sy), 0, sh - 1);
    const int y0 = std::clamp(int(std::floor(y * sy)), 0, sh - 1);
    const int y1 = std::clamp(int(std::ceil((y + 1) * sy)) - 1, y0, sh - 1);
    const float ry = (y - c.K[5]) / c.K[4];
    for (int x = 0; x < c.width; ++x) {
      const int src_x = std::clamp(int((x + 0.5f) * sx), 0, sw - 1);
      const size_t si = size_t(src_y) * sw + src_x;
      const float z = prior.depth[si];
      if (!(z >= c.depth_min && z <= c.depth_max && std::isfinite(z))) continue;
      const float rx = (x - c.K[2]) / c.K[0];
      cv::Vec3f pt{z * rx, z * ry, z};
      cv::Vec3f n{0.f, 0.f, -1.f};
      if (prior.normal) {
        n = {prior.normal[3 * si], prior.normal[3 * si + 1], prior.normal[3 * si + 2]};
        const float nlen = float(cv::norm(n));
        if (std::isfinite(nlen) && nlen > 1e-4f) {
          n /= nlen;
        } else {
          n = {0.f, 0.f, -1.f};
        }
      }
      if (n.dot(pt) > 0.f) n = -n;
      const float d = -n.dot(pt);
      float conf = 1.f;
      if (prior.confidence) {
        conf = prior.confidence[si];
        if (!std::isfinite(conf)) conf = 0.f;
        conf = std::clamp(conf, 0.f, 1.f);
      }
      float edge = 0.f;
      if (prior.edge) {
        const int x0 = std::clamp(int(std::floor(x * sx)), 0, sw - 1);
        const int x1 = std::clamp(int(std::ceil((x + 1) * sx)) - 1, x0, sw - 1);
        for (int ey = y0; ey <= y1 && edge == 0.f; ++ey)
          for (int ex = x0; ex <= x1; ++ex)
            if (prior.edge[size_t(ey) * sw + ex]) {
              edge = 1.f;
              break;
            }
      }
      const size_t di = size_t(y) * c.width + x;
      planes[4 * di + 0] = n[0];
      planes[4 * di + 1] = n[1];
      planes[4 * di + 2] = n[2];
      planes[4 * di + 3] = d;
      meta[4 * di + 0] = conf;
      meta[4 * di + 1] = edge;
      meta[4 * di + 2] = z;
      meta[4 * di + 3] = 0.f;
    }
  }
  // Pass 2: if no explicit edge map was supplied, derive edges from relative depth jumps.
  if (!prior.edge) {
    for (int y = 1; y < c.height - 1; ++y) {
      for (int x = 1; x < c.width - 1; ++x) {
        const size_t di = size_t(y) * c.width + x;
        const float z = meta[4 * di + 2];
        if (!(z > 0.f)) continue;
        const float z_l = meta[4 * (di - 1) + 2];
        const float z_r = meta[4 * (di + 1) + 2];
        const float z_u = meta[4 * (di - c.width) + 2];
        const float z_d = meta[4 * (di + c.width) + 2];
        float max_rel = 0.f;
        for (float zn : {z_l, z_r, z_u, z_d}) {
          if (zn > 0.f) max_rel = std::max(max_rel, std::abs(zn - z) / z);
        }
        if (max_rel > edge_rel) meta[4 * di + 1] = 1.f;
      }
    }
  }
}
}  // namespace acmmp::detail
