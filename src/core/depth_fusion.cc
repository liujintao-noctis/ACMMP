#include <cmath>

#include "core/reconstruction_internal.h"
namespace acmmp::detail {
namespace {
using XYZ = cv::Vec3f;
XYZ BackprojectToWorld(const Lens& c, int x, int y, float z) {
  XYZ p{z * (x - c.K[2]) / c.K[0], z * (y - c.K[5]) / c.K[4], z};
  return cv::Matx33f(c.R).t() * (p - XYZ(c.t));
}
XYZ ProjectWorldToCamera(const Lens& c, XYZ p) {
  auto q = cv::Matx33f(c.R) * p + XYZ(c.t);
  if (!(q[2] > 0)) return {-1, -1, -1};
  return {c.K[0] * q[0] / q[2] + c.K[2], c.K[4] * q[1] / q[2] + c.K[5], q[2]};
}
}  // namespace
void FuseDepthMaps(const std::vector<Frame>& frames, const std::vector<Maps>& maps,
                   const Neighbors& refs, const Options& o, ThreadPool& pool, ResultSink& sink,
                   Statistics& stats, const std::atomic<bool>& cancel) {
  std::vector<std::vector<uint8_t>> used;
  for (auto& map : maps) used.emplace_back(map.depth.total());
  std::vector<Point> batch;
  batch.reserve(65536);
  auto flush = [&] {
    if (batch.empty()) return;
    auto t = Clock::now();
    Check(sink.OnPoints(batch.data(), batch.size()));
    stats.output_ms += Ms(t);
    stats.points += batch.size();
    batch.clear();
  };
  const float e2 = o.max_reprojection_error_px * o.max_reprojection_error_px;
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& f = frames[i];
    auto& c = f.lens;
    int count = refs[i].size();
    // Workers only read immutable geometry. Recheck all occupancy bits at commit.
    for (int y0 = 0; y0 < c.height; y0 += 32) {
      Cancelled(cancel);
      int rows = std::min(32, c.height - y0);
      std::vector<int> matches(size_t(rows) * c.width * count, -1);
      pool.For(rows, [&](int row) {
        int y = row + y0;
        for (int x = 0; x < c.width; x++) {
          float z = maps[i].depth.at<float>(y, x);
          if (!z || used[i][y * c.width + x]) continue;
          auto p = BackprojectToWorld(c, x, y, z);
          for (int k = 0; k < count; k++) {
            int j = refs[i][k];
            auto& other = frames[j].lens;
            auto uv = ProjectWorldToCamera(other, p);
            if (!(uv[0] >= 0 && uv[0] < other.width - .5f && uv[1] >= 0 &&
                  uv[1] < other.height - .5f))
              continue;
            int u = int(uv[0] + .5f), v = int(uv[1] + .5f);
            float d = maps[j].depth.at<float>(v, u);
            if (!d) continue;
            auto back = ProjectWorldToCamera(c, BackprojectToWorld(other, u, v, d));
            float dx = back[0] - x, dy = back[1] - y;
            if (back[2] > 0 && dx * dx + dy * dy < e2 &&
                std::abs(back[2] - z) / z < o.max_relative_depth_error)
              matches[(row * c.width + x) * count + k] = v * other.width + u;
          }
        }
      });
      for (int q = 0; q < rows * c.width; ++q) {
        int offset = y0 * c.width + q;
        if (used[i][offset]) continue;
        auto* hits = matches.data() + q * count;
        int valid = 0;
        for (int k = 0; k < count; k++) {
          if (hits[k] >= 0 && !used[refs[i][k]][hits[k]]) ++valid;
        }
        if (valid < o.min_consistent_views) continue;
        for (int k = 0; k < count; k++)
          if (hits[k] >= 0) used[refs[i][k]][hits[k]] = 1;
        int x = q % c.width, y = offset / c.width;
        auto nd = maps[i].packed.at<cv::Vec4f>(y, x);
        auto p = BackprojectToWorld(c, x, y, nd[3]);
        auto bgr = f.color.at<cv::Vec3b>(y, x);
        if (!std::isfinite(p.dot(p))) throw Status{Error::kInternal, "non-finite point", "fusion"};
        batch.push_back({{p[0], p[1], p[2]}, {nd[0], nd[1], nd[2]}, {bgr[2], bgr[1], bgr[0]}});
        if (batch.size() == 65536) flush();
      }
    }
  }
  flush();
}
}  // namespace acmmp::detail
