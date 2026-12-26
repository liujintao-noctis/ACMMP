#include <algorithm>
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

float ViewCos(XYZ ray, XYZ unit_normal) {
  float length = float(cv::norm(ray));
  return length > 1e-6f ? std::abs(unit_normal.dot(ray)) / length : 0.f;
}

bool DepthEdge(const cv::Mat& depth, int x, int y, float z, float threshold) {
  auto jump = [&](int u, int v) { return std::abs(depth.at<float>(v, u) - z) > z * threshold; };
  return (x > 0 && jump(x - 1, y)) || (x + 1 < depth.cols && jump(x + 1, y)) ||
         (y > 0 && jump(x, y - 1)) || (y + 1 < depth.rows && jump(x, y + 1));
}

enum class FusionStage : uint8_t { kStandard = 1, kWeak, kPrior };

// Every pass reads the same immutable measurements. Occupancy is committed in
// input order only after all the row workers have finished.
struct FusionPass {
  const std::vector<Frame>& frames;
  const std::vector<Maps>& maps;
  const std::vector<XYZ>& centers;
  const Options& o;
  FusionStage pass;
  const Options::FusionOptions& f = o.fusion;
  const bool weighted = o.fusion_mode == 1;
  const bool weak = pass == FusionStage::kWeak;
  const bool prior = pass == FusionStage::kPrior;
  const bool proportional = weighted && f.max_free_space_violation_ratio > 0.f;
  const bool guard = weighted && f.max_depth_grad_rel > 0.f;
  const float min_cos = weak ? std::max(0.35f, f.min_view_cos) : (weighted ? f.min_view_cos : 0.f);
  const float depth_error = prior  ? f.prior_max_rel_depth_error
                            : weak ? f.weak_tex_max_rel_depth_error
                                   : o.max_relative_depth_error;
  const float angle = prior  ? f.prior_max_normal_angle_deg
                      : weak ? f.weak_tex_max_normal_angle_deg
                             : o.max_normal_angle_deg;
  const float normal_cos = std::cos(angle * float(CV_PI / 180.0));
  const float e2 = o.max_reprojection_error_px * o.max_reprojection_error_px;

  bool Edge(int i, int x, int y, float z) const {
    if (!f.priors.empty() && f.priors[i].edge && f.priors[i].edge[y * frames[i].lens.width + x])
      return true;
    return DepthEdge(maps[i].depth, x, y, z, guard ? f.max_depth_grad_rel : 0.05f);
  }

  // Cached MVS normals are in world coordinates. Aligned priors are in camera coordinates.
  cv::Vec4f Packed(int i, int x, int y) const {
    if (!prior) return maps[i].packed.at<cv::Vec4f>(y, x);
    const auto& p = f.priors[i];
    const auto& c = frames[i].lens;
    int q = y * c.width + x;
    float z = p.depth[q];
    if (p.edge[q] ||
        !(p.confidence[q] > 0.f && p.confidence[q] >= f.prior_min_conf && p.confidence[q] <= 1.f) ||
        !(z > 0.f && z >= c.depth_min && z <= c.depth_max))
      return {};
    XYZ n = cv::Matx33f(c.R).t() * XYZ(p.normal + 3 * q);
    if (!ValidNormal(n)) return {};
    return {n[0], n[1], n[2], z};
  }

  int RequiredSources(int i, int x, int y, float z) const {
    if (!weighted) return o.min_consistent_views;
    int required = o.min_consistent_views;
    const auto& costs = maps[i].cost;
    if (prior) {
      // Do not put a completion in the measured free space of its own camera.
      float measured = maps[i].depth.at<float>(y, x);
      if (z < measured * (1.f - o.free_space_ratio)) return 0;
      if (!(measured > 0.f)) return f.prior_min_views;  // No MVS cost for a hole.
      required = f.prior_min_views;
    } else {
      if (weak) required = std::max(required, f.weak_tex_min_views);
      if ((guard || weak) && Edge(i, x, y, z)) {
        if (weak || (!costs.empty() && costs.at<float>(y, x) > f.edge_max_cost)) return 0;
        required = std::max(required, f.edge_min_consistent_views);
      }
    }
    // A prior must also earn extra support when replacing a high-cost estimate.
    if (f.high_cost_thresh > 0.f && !costs.empty() && costs.at<float>(y, x) > f.high_cost_thresh)
      required = std::max(required, f.high_cost_min_views);
    return required;
  }

  // Return the required number of supporting source pixels, or zero to reject.
  int Match(int i, int x, int y, const std::vector<int>& sources, int* hits) const {
    const auto& c = frames[i].lens;
    auto nd = Packed(i, x, y);
    float z = prior ? nd[3] : maps[i].depth.at<float>(y, x);
    if (!(z > 0.f)) return 0;
    int required = RequiredSources(i, x, y, z);
    if (!required || required > int(sources.size())) return 0;
    XYZ n{nd[0], nd[1], nd[2]};
    const bool valid_n = ValidNormal(n);
    if (valid_n) n /= float(cv::norm(n));
    auto p = BackprojectToWorld(c, x, y, z);
    if (min_cos > 0.f && (!valid_n || ViewCos(p - centers[i], n) < min_cos)) return 0;

    int checks = 0, violations = 0;
    for (int k = 0; k < int(sources.size()); ++k) {
      int j = sources[k];
      const auto& other = frames[j].lens;
      auto uv = ProjectWorldToCamera(other, p);
      if (!(uv[0] >= 0 && uv[0] < other.width - .5f && uv[1] >= 0 && uv[1] < other.height - .5f))
        continue;
      int u = int(uv[0] + .5f), v = int(uv[1] + .5f);
      float measured = maps[j].depth.at<float>(v, u);
      // Occluded projections and holes provide no visibility evidence. Only a
      // measured surface behind the prediction contradicts its occupancy.
      if ((proportional || weak || prior) && measured > 0.f &&
          measured >= uv[2] * (1.f - o.free_space_ratio)) {
        ++checks;
        if (uv[2] < measured * (1.f - o.free_space_ratio)) {
          if (weak || prior) return 0;
          ++violations;
          continue;
        }
      }
      auto supports = [&](int col, int row) {
        cv::Vec4f src;
        if (prior) {
          src = Packed(j, col, row);
          if (std::abs(uv[2] - src[3]) > depth_error * uv[2] ||
              uv[2] < maps[j].depth.at<float>(row, col) * (1.f - o.free_space_ratio))
            return false;
        }
        float d = prior ? src[3] : measured;
        if (!(d > 0.f)) return false;
        auto point = BackprojectToWorld(other, col, row, d);
        auto back = ProjectWorldToCamera(c, point);
        float dx = back[0] - x, dy = back[1] - y;
        if (!(back[2] > 0 && dx * dx + dy * dy < e2 && std::abs(back[2] - z) / z < depth_error)) {
          if (!weak && !prior && weighted && !proportional && o.min_free_space_violations > 0 &&
              uv[2] < d * (1.f - o.free_space_ratio))
            ++violations;
          return false;
        }
        bool costly = !prior && guard && !maps[j].cost.empty() &&
                      maps[j].cost.at<float>(row, col) > f.edge_max_cost;
        if ((weak || costly) && Edge(j, col, row, d)) return false;
        if (min_cos > 0.f || (weighted && angle > 0.f && valid_n)) {
          if (!prior) src = Packed(j, col, row);
          XYZ n_src{src[0], src[1], src[2]};
          if (!ValidNormal(n_src)) return min_cos == 0.f;
          n_src /= float(cv::norm(n_src));
          if (min_cos > 0.f && ViewCos(point - centers[j], n_src) < min_cos) return false;
          if (angle > 0.f && valid_n && n.dot(n_src) < normal_cos) return false;
        }
        return true;
      };
      if (supports(u, v)) {
        hits[k] = v * other.width + u;
      } else if (prior && !f.priors[j].edge[v * other.width + u]) {
        // A subpixel projection can straddle a masked confidence sample. Search
        // only the interpolation footprint, keeping one verified vote per camera.
        float best = 1.f;
        for (int r = int(uv[1]); r <= std::ceil(uv[1]) && r < other.height; ++r)
          for (int col = int(uv[0]); col <= std::ceil(uv[0]) && col < other.width; ++col) {
            if (r == v && col == u) continue;
            float dx = col - uv[0], dy = r - uv[1];
            float dist = dx * dx + dy * dy;
            if (dist < best && supports(col, r)) {
              best = dist;
              hits[k] = r * other.width + col;
            }
          }
      }
    }
    if (weak || prior) return required;
    if (proportional) {
      if ((o.min_free_space_violations > 0 && violations >= o.min_free_space_violations) ||
          (checks >= 3 && float(violations) / checks >= f.max_free_space_violation_ratio))
        return 0;
    } else if (violations >= o.min_free_space_violations) {
      // Legacy rejection needs violations >= support_count (unused sources + reference).
      required = std::max(required, violations);
    }
    return required;
  }

  float Weight(int i, int x, int y, XYZ p, XYZ n) const {
    if (!prior) return ObservationWeight(maps[i], x, y, p, n, centers[i]);
    return f.priors[i].confidence[y * frames[i].lens.width + x] *
           std::max(0.05f, ViewCos(p - centers[i], n / float(cv::norm(n))));
  }
};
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
  const bool weighted = o.fusion_mode == 1;
  const auto& options = o.fusion;
  if (weighted && (options.prior_completion || !options.priors.empty())) {
    if (options.priors.size() != frames.size())
      throw Status{Error::kInvalidArgument, "wrong fusion prior count", "fusion"};
    for (size_t i = 0; i < frames.size(); ++i) {
      const auto& p = options.priors[i];
      if (int(p.width) != frames[i].lens.width || int(p.height) != frames[i].lens.height ||
          (options.prior_completion && (!p.depth || !p.normal || !p.confidence || !p.edge)))
        throw Status{Error::kInvalidArgument, "missing or misaligned fusion prior", "fusion"};
    }
  }
  auto run = [&](FusionStage pass) {
    FusionPass fusion{frames, maps, cam_centers, o, pass};
    const uint8_t stage = uint8_t(pass);
    for (size_t i = 0; i < frames.size(); ++i) {
      auto& f = frames[i];
      auto& c = f.lens;
      int count = refs[i].size();
      // Workers only read immutable geometry. Recheck all occupancy bits at commit.
      for (int y0 = 0; y0 < c.height; y0 += 32) {
        Cancelled(cancel);
        int rows = std::min(32, c.height - y0);
        std::vector<int> matches(size_t(rows) * c.width * count, -1);
        std::vector<uint8_t> required(size_t(rows) * c.width);
        pool.For(rows, [&](int row) {
          int y = row + y0;
          for (int x = 0; x < c.width; ++x) {
            if (used[i][y * c.width + x]) continue;
            size_t q = size_t(row) * c.width + x;
            required[q] = fusion.Match(i, x, y, refs[i], matches.data() + q * count);
          }
        });
        for (int q = 0; q < rows * c.width; ++q) {
          int offset = y0 * c.width + q;
          if (!required[q] || used[i][offset]) continue;
          auto* hits = matches.data() + size_t(q) * count;
          // Only unused references can emit. Each source can confirm at most
          // one point per pass, including after the stricter pass used it.
          int valid = 0;
          for (int k = 0; k < count; k++) {
            if (hits[k] < 0) continue;
            int j = refs[i][k], idx = hits[k];
            if (used[j][idx] == stage) {
              hits[k] = -1;
              continue;
            }
            ++valid;
          }
          if (valid < required[q]) continue;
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
          XYZ p_sum{}, n_sum{}, rgb_sum{}, n0{};
          float w_sum = 0.f;
          auto accumulate = [&](int j, int u, int v) {
            auto nd = fusion.Packed(j, u, v);
            XYZ n{nd[0], nd[1], nd[2]};
            if (j == int(i)) n0 = n;
            auto p = BackprojectToWorld(frames[j].lens, u, v, nd[3]);
            auto bgr = frames[j].color.at<cv::Vec3b>(v, u);
            float w = fusion.Weight(j, u, v, p, n);
            p_sum += p * w;
            if (ValidNormal(n)) n_sum += (n / float(cv::norm(n))) * w;
            rgb_sum += XYZ{bgr[2] * w, bgr[1] * w, bgr[0] * w};
            w_sum += w;
          };
          accumulate(i, x, y);
          for (int k = 0; k < count; ++k) {
            int j = refs[i][k], idx = hits[k];
            if (idx < 0) continue;
            int width = frames[j].lens.width;
            accumulate(j, idx % width, idx / width);
          }
          XYZ p_avg = p_sum * (1.f / w_sum);
          if (!std::isfinite(p_avg.dot(p_avg)))
            throw Status{Error::kInternal, "non-finite point", "fusion"};
          for (int k = 0; k < count; ++k)
            if (hits[k] >= 0) used[refs[i][k]][hits[k]] = stage;
          used[i][offset] = stage;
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
  };
  run(FusionStage::kStandard);
  // Complete only the observations left over after the stricter pass.
  if (weighted && options.weak_tex_max_rel_depth_error > o.max_relative_depth_error)
    run(FusionStage::kWeak);
  if (weighted && options.prior_completion) run(FusionStage::kPrior);
  flush();
}
}  // namespace acmmp::detail
