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
  for (int x = 0; x < c.width; x += 5)
    for (int y = 0; y < c.height; y += 5) {
      float best = .1f;
      cv::Point q(-1, -1);
      for (int i = x; i < std::min(x + 5, c.width); ++i)
        for (int j = y; j < std::min(y + 5, c.height); ++j) {
          float v = cost.at<float>(j, i);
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
  auto ray = [&](cv::Point p) {
    return cv::Vec3f((p.x - c.K[2]) / c.K[0], (p.y - c.K[5]) / c.K[4], 1.f);
  };
  auto xyz = [&](cv::Point p) { return ray(p) * maps.packed.at<cv::Vec4f>(p)[3]; };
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
    float dist = -n.dot(p);
    float step = 1.f / std::max({cv::norm(a - b), cv::norm(a - d), cv::norm(b - d)});
    for (float u = 0; u < 1; u += step)
      for (float v = 0; v < 1 - u; v += step) {
        int x = int(u * a.x + v * b.x + (1. - u - v) * d.x);
        int y = int(u * a.y + v * b.y + (1. - u - v) * d.y);
        int k = y * c.width + x;
        float z = -dist / n.dot(ray({x, y}));
        out.mask[k] = z >= c.depth_min && z <= c.depth_max;
        if (out.mask[k]) {
          std::copy_n(n.val, 3, out.planes.data() + 4ull * k);
          out.planes[4ull * k + 3] = dist;
        }
      }
  }
  return out;
}
}  // namespace acmmp::detail
