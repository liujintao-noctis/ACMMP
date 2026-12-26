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
XYZ CameraCenterWorld(const Lens& c) { return -cv::Matx33f(c.R).t() * XYZ(c.t); }
bool ValidNormal(XYZ n) {
  float norm2 = n.dot(n);
  return std::isfinite(norm2) && norm2 > 0.25f && norm2 < 2.25f;
}
float ObservationWeight(const Maps& m, int x, int y, XYZ p, XYZ n, XYZ cam_center) {
  float w = 1.f;
  if (!m.cost.empty()) {
    float cost = m.cost.at<float>(y, x);
    if (std::isfinite(cost)) w *= std::exp(-std::clamp(cost, 0.f, 2.f) / 0.35f);
  }
  XYZ ray = p - cam_center;
  float rlen = float(cv::norm(ray));
  if (rlen > 1e-6f && ValidNormal(n)) {
    float cos_inc = -n.dot(ray) / (rlen * float(cv::norm(n)));
    w *= std::max(0.05f, cos_inc);
  }
  return std::max(1e-4f, w);
}
}  // namespace
void FuseDepthMaps(const std::vector<Frame>& frames, const std::vector<Maps>& maps,
                   const Neighbors& refs, const Options& o, ThreadPool& pool, ResultSink& sink,
                   Statistics& stats, const std::atomic<bool>& cancel) {
  std::vector<std::vector<uint8_t>> used;
  for (auto& map : maps) used.emplace_back(map.depth.total());
  std::vector<XYZ> cam_centers(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) cam_centers[i] = CameraCenterWorld(frames[i].lens);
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
  const bool weighted = o.fusion_mode == 1;
  const bool check_normal = weighted && o.max_normal_angle_deg > 0.f;
  const float min_normal_cos =
      check_normal ? std::cos(o.max_normal_angle_deg * float(CV_PI / 180.0)) : -1.f;
  const bool check_free_space = weighted && o.min_free_space_violations > 0;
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
          auto nd_ref = maps[i].packed.at<cv::Vec4f>(y, x);
          XYZ n_ref{nd_ref[0], nd_ref[1], nd_ref[2]};
          const bool ref_n_ok = ValidNormal(n_ref);
          if (ref_n_ok) n_ref /= float(cv::norm(n_ref));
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
            if (!(back[2] > 0 && dx * dx + dy * dy < e2 &&
                  std::abs(back[2] - z) / z < o.max_relative_depth_error)) {
              // Negative sentinel (-2) marks a free-space violation: point floats in front of d.
              if (check_free_space && uv[2] < d * (1.f - o.free_space_ratio))
                matches[(row * c.width + x) * count + k] = -2;
              continue;
            }
            if (check_normal && ref_n_ok) {
              auto nd_src = maps[j].packed.at<cv::Vec4f>(v, u);
              XYZ n_src{nd_src[0], nd_src[1], nd_src[2]};
              if (ValidNormal(n_src)) {
                n_src /= float(cv::norm(n_src));
                if (n_ref.dot(n_src) < min_normal_cos) continue;
              }
            }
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
        int x = q % c.width, y = offset / c.width;
        if (!weighted) {
          for (int k = 0; k < count; k++)
            if (hits[k] >= 0) used[refs[i][k]][hits[k]] = 1;
          auto nd = maps[i].packed.at<cv::Vec4f>(y, x);
          auto p = BackprojectToWorld(c, x, y, nd[3]);
          auto bgr = f.color.at<cv::Vec3b>(y, x);
          if (!std::isfinite(p.dot(p)))
            throw Status{Error::kInternal, "non-finite point", "fusion"};
          batch.push_back({{p[0], p[1], p[2]}, {nd[0], nd[1], nd[2]}, {bgr[2], bgr[1], bgr[0]}});
          if (batch.size() == 65536) flush();
          continue;
        }
        // Weighted multi-view fusion (position, unit normal, RGB) + optional free-space rejection.
        auto nd0 = maps[i].packed.at<cv::Vec4f>(y, x);
        XYZ n0{nd0[0], nd0[1], nd0[2]};
        XYZ p0 = BackprojectToWorld(c, x, y, nd0[3]);
        auto bgr0 = f.color.at<cv::Vec3b>(y, x);
        float w0 = ObservationWeight(maps[i], x, y, p0, n0, cam_centers[i]);
        XYZ p_sum = p0 * w0;
        XYZ n_sum = ValidNormal(n0) ? (n0 / float(cv::norm(n0))) * w0 : XYZ{0, 0, 0};
        cv::Vec3f rgb_sum{bgr0[2] * w0, bgr0[1] * w0, bgr0[0] * w0};
        float w_sum = w0;
        int support_count = 1;
        for (int k = 0; k < count; ++k) {
          if (hits[k] < 0) continue;
          int j = refs[i][k];
          int idx = hits[k];
          if (used[j][idx]) continue;
          const auto& other = frames[j].lens;
          int u = idx % other.width, v = idx / other.width;
          auto nd_k = maps[j].packed.at<cv::Vec4f>(v, u);
          XYZ n_k{nd_k[0], nd_k[1], nd_k[2]};
          XYZ p_k = BackprojectToWorld(other, u, v, nd_k[3]);
          auto bgr_k = frames[j].color.at<cv::Vec3b>(v, u);
          float w_k = ObservationWeight(maps[j], u, v, p_k, n_k, cam_centers[j]);
          p_sum += p_k * w_k;
          if (ValidNormal(n_k)) n_sum += (n_k / float(cv::norm(n_k))) * w_k;
          rgb_sum += cv::Vec3f{bgr_k[2] * w_k, bgr_k[1] * w_k, bgr_k[0] * w_k};
          w_sum += w_k;
          ++support_count;
        }
        XYZ p_avg = p_sum * (1.f / w_sum);
        if (!std::isfinite(p_avg.dot(p_avg)))
          throw Status{Error::kInternal, "non-finite point", "fusion"};
        if (check_free_space) {
          int violations = 0;
          for (int k = 0; k < count; ++k)
            if (hits[k] == -2) ++violations;
          if (violations >= o.min_free_space_violations && violations >= support_count) continue;
        }
        for (int k = 0; k < count; ++k)
          if (hits[k] >= 0) used[refs[i][k]][hits[k]] = 1;
        used[i][offset] = 1;
        float nlen = float(cv::norm(n_sum));
        XYZ n_avg = nlen > 1e-6f ? n_sum * (1.f / nlen) : n0;
        auto clamp_u8 = [](float val) -> uint8_t {
          return uint8_t(std::clamp(int(std::lround(val)), 0, 255));
        };
        batch.push_back({{p_avg[0], p_avg[1], p_avg[2]},
                         {n_avg[0], n_avg[1], n_avg[2]},
                         {clamp_u8(rgb_sum[0] / w_sum), clamp_u8(rgb_sum[1] / w_sum),
                          clamp_u8(rgb_sum[2] / w_sum)}});
        if (batch.size() == 65536) flush();
      }
    }
  }
  flush();
}
}  // namespace acmmp::detail
