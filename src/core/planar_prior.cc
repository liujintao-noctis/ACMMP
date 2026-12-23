#include <cmath>
#include <opencv2/imgproc.hpp>

#include "core/reconstruction_internal.h"
namespace acmmp::detail {
Prior BuildPlanarPrior(const Maps& maps, const Lens& c, cv::Mat* mesh) {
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
    if (mesh) {
      for (auto line : {std::pair{a, b}, std::pair{b, d}, std::pair{d, a}})
        cv::line(*mesh, line.first, line.second, cv::Scalar(0, 0, 255));
    }
    // Plane through three support points, oriented toward the camera.
    auto p = xyz(a);
    cv::Vec3f n = (xyz(b) - p).cross(xyz(d) - p);
    double length = cv::norm(n);
    if (!(length > 0)) continue;
    n *= float((n.dot(p) > 0 ? -1. : 1.) / length);
    const int index = int(planes.size());
    planes.push_back({n, -n.dot(p)});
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
}  // namespace acmmp::detail
