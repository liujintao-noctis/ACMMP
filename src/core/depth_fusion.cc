#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <type_traits>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "core/reconstruction_internal.h"
namespace acmmp::detail {
namespace {
using XYZ = cv::Vec3f;
using Occupancy = std::vector<std::vector<uint8_t>>;

XYZ BackprojectToWorld(const Lens& c, float x, float y, float z) {
  XYZ p{z * (x - c.K[2]) / c.K[0], z * (y - c.K[5]) / c.K[4], z};
  const XYZ q = p - XYZ(c.t);
  // Dot with the columns directly, retaining the Matx reduction order.
  auto axis = [&](int k) { return XYZ{c.R[k], c.R[k + 3], c.R[k + 6]}.dot(q); };
  return {axis(0), axis(1), axis(2)};
}
XYZ ProjectWorldToCamera(const Lens& c, XYZ p, const float* far_limit = nullptr) {
  auto axis = [&](int k) { return XYZ(c.R + 3 * k).dot(p) + c.t[k]; };
  const float z = axis(2);
  if (!(z > 0) || (far_limit && z >= *far_limit)) return {-1, -1, -1};
  return {c.K[0] * axis(0) / z + c.K[2], c.K[4] * axis(1) / z + c.K[5], z};
}
XYZ CameraCenterWorld(const Lens& c) { return -cv::Matx33f(c.R).t() * XYZ(c.t); }
// Adding .5f to the float immediately below .5f rounds to 1, past the
// half-pixel boundary of a single-row or single-column map.
int NearestPixel(float coordinate, int extent) {
  return std::min(int(coordinate + .5f), extent - 1);
}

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

// Use the original BGR image on both the SDK and replay paths. The SDK gray
// pyramid may have been contrast enhanced and replay does not build it at all.
bool WeakTexture(const cv::Mat& image, int x, int y, float max_var) {
  int sum = 0, squares = 0, count = 0;
  for (int v = std::max(y - 1, 0); v <= std::min(y + 1, image.rows - 1); ++v) {
    const auto* row = image.ptr<cv::Vec3b>(v);
    for (int u = std::max(x - 1, 0); u <= std::min(x + 1, image.cols - 1); ++u) {
      const auto& bgr = row[u];
      int gray = (29 * bgr[0] + 150 * bgr[1] + 77 * bgr[2] + 128) >> 8;
      sum += gray;
      squares += gray * gray;
      ++count;
    }
  }
  return squares * count - sum * sum < max_var * count * count;
}

float Footprint(const Lens& lens, float z) { return z / std::max(lens.K[0], lens.K[4]); }

struct Observation {
  XYZ p, n;              // World position and unit normal.
  float u, v, z;         // Actual sampling ray and camera Z for the final check.
  int view, pixel;       // One color/cost/occupancy sample per camera.
  float reproj2, plane;  // Squared pixel error and unsigned world-space residual.
  float precision;       // Relative depth precision. Each view casts at most one vote.
  float joint_score = 0.f;
};

struct Candidate {
  Point point;
  float footprint, quality, thickness;
  uint8_t region = 0;
  bool pending = false;
};

// Workers may estimate from an immutable occupancy snapshot. A failed
// estimate can become valid if an earlier pixel claims a low-scoring vote.
struct StripEstimate {
  Point point;
  int observation_count;
  bool accepted;
};

// ValidateScene caps the source list at 32. Keep the per-pixel solve on the stack.
constexpr int kMaxObservations = 33;

// Small, fixed-size weighted order statistics for the median and MAD.
template <class Value>
float WeightedMedian(const float* weights, int count, float sum, Value value) {
  int order[kMaxObservations];
  for (int i = 0; i < count; ++i) {
    int k = i;
    while (k > 0 && value(order[k - 1]) > value(i)) {
      order[k] = order[k - 1];
      --k;
    }
    order[k] = i;
  }
  float mass = 0.f;
  for (int k = 0; k < count; ++k) {
    mass += weights[order[k]];
    if (mass >= 0.5f * sum) return value(order[k]);
  }
  return value(order[count - 1]);
}

// Use a measured point nearest the coordinate-wise weighted median. In a
// two-mode tie a coordinate-wise center alone can lie on neither surface.
int MedianObservation(const Observation* obs, const float* weights, int count, float sum) {
  XYZ center;
  for (int axis = 0; axis < 3; ++axis)
    center[axis] = WeightedMedian(weights, count, sum, [&](int i) { return obs[i].p[axis]; });
  int best = 0;
  float nearest = std::numeric_limits<float>::infinity();
  for (int i = 0; i < count; ++i) {
    XYZ d = obs[i].p - center;
    float dist = d.dot(d);
    if (dist < nearest || (dist == nearest && weights[i] > weights[best])) {
      nearest = dist;
      best = i;
    }
  }
  return best;
}

// A lone reference exactly between two clusters can itself be the weighted
// median. Resolve this case only if both sides have independent, tight support
// and the empty interval to the median exceeds the spread on either side.
bool SelectSeparatedMode(const Observation* obs, int count, const Observation& anchor, float delta,
                         float* weights) {
  struct Mode {
    int count = 0;
    float mass = 0.f, near = std::numeric_limits<float>::infinity(), far = 0.f;
  } modes[2];
  float signed_dist[kMaxObservations];
  for (int i = 0; i < count; ++i) {
    signed_dist[i] = anchor.n.dot(obs[i].p - anchor.p);
    if (&obs[i] == &anchor) continue;
    float d = std::abs(signed_dist[i]);
    if (d <= .5f * delta) return false;
    auto& m = modes[signed_dist[i] > 0.f];
    ++m.count;
    m.mass += weights[i];
    m.near = std::min(m.near, d);
    m.far = std::max(m.far, d);
  }
  for (const auto& m : modes)
    if (m.count < 2 || m.near < 3.f * (m.far - m.near)) return false;
  float sign = modes[1].mass >= modes[0].mass ? 1.f : -1.f;
  for (int i = 0; i < count; ++i)
    if (sign * signed_dist[i] <= 0.f) weights[i] = 0.f;
  return true;
}

enum class FusionStage : uint8_t { kStandard = 1, kWeak, kPrior };

// All passes read immutable geometry. Only the coupled path tracks pixel occupancy.
struct FusionPass {
  const std::vector<Frame>& frames;
  const std::vector<Maps>& maps;
  const std::vector<XYZ>& centers;
  const Options& o;
  FusionStage pass;
  const AccuracyOptions& accuracy;
  const JointScoreSample& calibration;
  const Occupancy* occupied = nullptr;
  const float* conflict_limits = nullptr;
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
  const bool plane_gate = weighted && (f.max_plane_dist_ratio > 0.f || f.max_plane_dist_m > 0.f);
  const bool joint = weighted && f.joint_consistency && !prior;
  const float joint_cos = std::cos(f.joint_normal_deg * float(CV_PI / 180.0));

  float PlaneLimit(float z) const {
    float limit = f.max_plane_dist_ratio > 0.f ? z * f.max_plane_dist_ratio
                                               : std::numeric_limits<float>::infinity();
    return f.max_plane_dist_m > 0.f ? std::min(limit, f.max_plane_dist_m) : limit;
  }

  bool Edge(int i, int x, int y, float z) const {
    if (!f.priors.empty() && f.priors[i].edge && f.priors[i].edge[y * frames[i].lens.width + x])
      return true;
    return DepthEdge(maps[i].depth, x, y, z, guard ? f.max_depth_grad_rel : 0.05f);
  }

  // A nearer measured surface occludes the candidate and is never a conflict.
  // Read the original nearest ray, not a 2x2 layer chosen to match the hypothesis.
  // Use one independent vote per paired camera, even when its pixel is occupied.
  bool VisibilityRejected(int i, int x, int y, XYZ p, int j, int u, int v, float projected,
                          int& strong_conflicts, int& weak_conflicts) const {
    float measured = maps[j].depth.at<float>(v, u);
    // A large gap can be a different layer at an occlusion boundary. In
    // that case keep the ordinary multi-camera conflict requirement.
    const float ratio = accuracy.high_coverage_conflict_depth_ratio;
    const bool single = ratio > 0.f && calibration.high_coverage[j] &&
                        projected < measured * (1.f - ratio) &&
                        projected >= measured * (1.f - o.free_space_ratio);
    if (!single && !(projected < measured * (1.f - f.conflict_depth_ratio))) return false;
    XYZ a = p - centers[i], b = p - centers[j];
    constexpr float cos80 = 0.17364818f;
    if (a.dot(b) < cos80 * std::sqrt(a.dot(a) * b.dot(b))) return false;
    if (!WeakTexture(frames[j].color, u, v, f.reliability_max_var))
      return single || ++strong_conflicts >= f.strong_conflict_views;
    // A weak source has to be more reliable. Missing costs or a tie do not
    // establish that ordering. Here a lower matching cost is better.
    if (!maps[i].cost.empty() && !maps[j].cost.empty() &&
        maps[j].cost.at<float>(v, u) < maps[i].cost.at<float>(y, x))
      return single || ++weak_conflicts >= f.weak_conflict_views;
    return false;
  }

  // Scan all non-reference cameras; reject once strong or weak free-space
  // conflicts reach their configured threshold.
  bool AnyViewRejectsVisibility(int i, int x, int y, XYZ p) const {
    int strong = 0, weak_votes = 0;
    for (int j = 0; j < int(frames.size()); ++j) {
      if (i == j) continue;
      const auto& other = frames[j].lens;
      auto uv = ProjectWorldToCamera(other, p, conflict_limits ? conflict_limits + j : nullptr);
      if (!(uv[0] >= 0.f && uv[0] < other.width - .5f && uv[1] >= 0.f &&
            uv[1] < other.height - .5f))
        continue;
      if (VisibilityRejected(i, x, y, p, j, NearestPixel(uv[0], other.width),
                             NearestPixel(uv[1], other.height), uv[2], strong, weak_votes))
        return true;
    }
    return false;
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

  enum class Surface { kDiscontinuous, kSmooth, kPlanar };

  // The first valid corner defines a tangent plane. Its camera-space dot
  // product is affine in image coordinates at unit Z. This separates nearby
  // parallel layers even when they both fit the round-trip depth gate.
  Surface Classify(const Lens& c, int x, int y, const cv::Vec4f* s, int mask) const {
    bool stable = true;
    int first = 0;  // Called with at least two valid corners.
    while (!(mask & (1 << first))) ++first;
    float lo = s[first][3], hi = lo;
    XYZ n{s[first][0], s[first][1], s[first][2]};
    if (!ValidNormal(n)) return Surface::kDiscontinuous;
    XYZ nc = cv::Matx33f(c.R) * n;
    float du = nc[0] / c.K[0], dv = nc[1] / c.K[4];
    float base = nc[2] + du * (x - c.K[2]) + dv * (y - c.K[5]);
    float origin = lo * (base + (first & 1) * du + (first >> 1) * dv);
    float residuals[4] = {};
    for (int k = first + 1; k < 4; ++k) {
      if (!(mask & (1 << k))) continue;
      lo = std::min(lo, s[k][3]);
      hi = std::max(hi, s[k][3]);
      XYZ m{s[k][0], s[k][1], s[k][2]};
      float dot = n.dot(m);
      float lengths = n.dot(n) * m.dot(m);
      if (!ValidNormal(m)) return Surface::kDiscontinuous;
      if (dot <= 0.f || dot * dot < .75f * lengths) return Surface::kDiscontinuous;
      if (dot * dot < .94f * lengths) stable = false;
      residuals[k] = s[k][3] * (base + (k & 1) * du + (k >> 1) * dv) - origin;
    }
    if (hi - lo > .02f * lo) return Surface::kDiscontinuous;
    // Detect both large gaps and two tight layers separated by a smaller
    // gap. A missing corner repeats the zero residual of the first sample.
    // A fixed four-input sorting network keeps this per-projection test branchless.
    auto order = [](float& a, float& b) {
      float lower = std::min(a, b);
      b = std::max(a, b);
      a = lower;
    };
    order(residuals[0], residuals[1]);
    order(residuals[2], residuals[3]);
    order(residuals[0], residuals[2]);
    order(residuals[1], residuals[3]);
    order(residuals[1], residuals[2]);
    float spread = residuals[3] - residuals[0];
    float limit =
        std::min({.0075f * lo, 4.f * Footprint(c, lo), PlaneLimit(lo)}) * std::sqrt(n.dot(n));
    if (spread > 1.75f * limit) return Surface::kDiscontinuous;
    float gap = std::max(
        {residuals[1] - residuals[0], residuals[2] - residuals[1], residuals[3] - residuals[2]});
    if (gap > limit || (gap > .35f * limit && gap > .85f * spread)) return Surface::kDiscontinuous;
    return stable ? Surface::kPlanar : Surface::kSmooth;
  }

  struct Sample {
    int u, v;
    float x, y;
    cv::Vec4f nd;
    float precision = 1.f;
  };

  // Interpolate only a continuous footprint. At a discontinuity choose a
  // measured ray on the predicted layer, never attach its Z to another ray.
  bool Subpixel(int j, XYZ uv, Sample& out) const {
    const auto& c = frames[j].lens;
    const auto* edges = f.priors.empty() ? nullptr : f.priors[j].edge;
    if (prior && edges[out.v * c.width + out.u]) return false;
    int x0 = int(uv[0]), y0 = int(uv[1]);
    float dx = uv[0] - x0, dy = uv[1] - y0;
    int nearest = (out.v - y0) * 2 + out.u - x0;
    cv::Vec4f s[4];
    int mask = 0, count = 0;
    bool edge = false;
    for (int k = 0; k < 4; ++k) {
      int x = x0 + (k & 1), y = y0 + (k >> 1);
      if (x >= c.width || y >= c.height) continue;
      if (edges && edges[y * c.width + x]) edge = true;
      s[k] = Packed(j, x, y);
      if (s[k][3] > 0.f && std::isfinite(s[k][3])) {
        ++count;
        mask |= 1 << k;
      }
    }
    // A hole or an off-layer corner may leave a measured triangle that
    // contains the projection. Never extrapolate across its missing vertex.
    int support = mask;
    Surface surface = count == 4 && !edge ? Classify(c, x0, y0, s, mask) : Surface::kDiscontinuous;
    float w[4] = {(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy};
    if (surface == Surface::kDiscontinuous && !edge && count >= 3 && f.robust_3d_fusion && !prior &&
        (mask & (1 << nearest))) {
      int k = nearest ^ 3;
      if (count == 3) {
        // Only one bit is missing in the four-bit mask.
        k = 0;
        while (mask & (1 << k)) ++k;
      }
      float a = (k & 1) ? 1.f - dx : dx, b = (k & 2) ? 1.f - dy : dy;
      support &= ~(1 << k);
      if (a + b >= 1.f &&
          (count == 3 || std::abs(s[k][3] - uv[2]) > std::abs(s[nearest][3] - uv[2]))) {
        if (Classify(c, x0, y0, s, support) == Surface::kPlanar) {
          w[k] = 0.f;
          w[k ^ 1] = 1.f - b;
          w[k ^ 2] = 1.f - a;
          w[k ^ 3] = a + b - 1.f;
          surface = Surface::kPlanar;
          count = 3;
        }
      }
    }
    if (surface != Surface::kDiscontinuous) {
      XYZ n{};
      float inv_z = 0.f;
      for (int k = 0; k < 4; ++k) {
        if (!(support & (1 << k))) continue;
        inv_z += w[k] / s[k][3];
        n += XYZ{s[k][0], s[k][1], s[k][2]} * w[k];
      }
      // Inverse depth is affine on a plane. With stable normals, estimate
      // its intercept from all valid rays to reduce subpixel noise.
      float depth = 1.f / inv_z;
      if (surface == Surface::kPlanar && f.robust_3d_fusion && (dx > 0.f || dy > 0.f)) {
        XYZ nc = cv::Matx33f(c.R) * n;
        float du = nc[0] / c.K[0], dv = nc[1] / c.K[4];
        float denom = nc[2] + du * (uv[0] - c.K[2]) + dv * (uv[1] - c.K[5]);
        if (std::abs(denom) > .25f) {
          float intercept = 0.f;
          for (int k = 0; k < 4; ++k)
            if (support & (1 << k))
              intercept += s[k][3] * (denom + ((k & 1) - dx) * du + ((k >> 1) - dy) * dv);
          depth = intercept / (count * denom);
          // Inverse standard error relative to one equally precise depth.
          out.precision = std::sqrt(float(count));
        }
      }
      if (count == 4 || out.precision > 1.f) {
        out.nd = {n[0], n[1], n[2], depth};
        out.x = uv[0];
        out.y = uv[1];
        return true;
      }
    }
    float best = std::numeric_limits<float>::infinity(), best_dist = best;
    int chosen = -1;
    for (int k = 0; k < 4; ++k) {
      if (!(mask & (1 << k)) || (dx == 0.f && (k & 1)) || (dy == 0.f && (k & 2))) continue;
      float ex = (k & 1) - dx, ey = (k >> 1) - dy;
      float error = std::abs(s[k][3] - uv[2]), dist = ex * ex + ey * ey;
      if (error < best || (error == best && dist < best_dist)) {
        best = error;
        best_dist = dist;
        chosen = k;
      }
    }
    if (chosen < 0 || best > depth_error * uv[2]) return false;
    // Let prediction choose the layer. Only prefer the nearest ray if the
    // two samples themselves agree on a plane, even at a hole or border.
    if (!edge && chosen != nearest && (mask & (1 << nearest)) &&
        std::abs(s[nearest][3] - s[chosen][3]) <= .005f * uv[2] &&
        std::abs(s[nearest][3] - uv[2]) <= depth_error * uv[2] &&
        Classify(c, x0, y0, s, (1 << chosen) | (1 << nearest)) == Surface::kPlanar)
      chosen = nearest;
    out.nd = s[chosen];
    out.u = x0 + (chosen & 1);
    out.v = y0 + (chosen >> 1);
    out.x = float(out.u);
    out.y = float(out.v);
    return true;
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
      if (weak) {
        if (f.weak_tex_max_var > 0.f && !WeakTexture(frames[i].color, x, y, f.weak_tex_max_var))
          return 0;
        required = std::max(required, f.weak_tex_min_views);
      }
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
  // The legacy instantiation only records pixel indices. Refined fusion also
  // retains the exact 3D measurements so reduction cannot round them a second time.
  template <bool refine = false>
  int Match(int i, int x, int y, const std::vector<int>& sources, int* hits,
            Observation* obs = nullptr) const {
    const auto& c = frames[i].lens;
    auto nd = Packed(i, x, y);
    float z = prior ? nd[3] : maps[i].depth.at<float>(y, x);
    if (!(z > 0.f)) return 0;
    int required = RequiredSources(i, x, y, z);
    if (!required || required > int(sources.size())) return 0;
    XYZ n{nd[0], nd[1], nd[2]};
    const bool valid_n = ValidNormal(n);
    if (joint && !valid_n) return 0;
    if (valid_n) n /= float(cv::norm(n));
    auto p = BackprojectToWorld(c, x, y, z);
    if (min_cos > 0.f && (!valid_n || ViewCos(p - centers[i], n) < min_cos)) return 0;
    if constexpr (refine) {
      obs[0] = {p, valid_n ? n : XYZ{}, float(x), float(y), z, i, y * c.width + x, 0.f, 0.f, 1.f};
    }

    int checks = 0, violations = 0;
    const bool check_visibility = weighted && f.visibility_conflicts && !prior &&
                                  !(joint && f.visibility_all_views) &&
                                  WeakTexture(frames[i].color, x, y, f.reliability_max_var);
    int strong_conflicts = 0, weak_conflicts = 0;
    for (int k = 0; k < int(sources.size()); ++k) {
      int j = sources[k];
      const auto& other = frames[j].lens;
      auto uv = ProjectWorldToCamera(other, p);
      if (!(uv[0] >= 0 && uv[0] < other.width - .5f && uv[1] >= 0 && uv[1] < other.height - .5f))
        continue;
      int u = NearestPixel(uv[0], other.width), v = NearestPixel(uv[1], other.height);
      if (check_visibility && !f.visibility_all_views &&
          VisibilityRejected(i, x, y, p, j, u, v, uv[2], strong_conflicts, weak_conflicts))
        return 0;
      Sample sample{u, v, float(u), float(v), {}};
      const bool subpixel = refine && f.subpixel_match;
      const bool sampled = !subpixel || Subpixel(j, uv, sample);
      float measured = subpixel && sampled && !prior ? sample.nd[3] : maps[j].depth.at<float>(v, u);
      u = sample.u;
      v = sample.v;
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
      if (!sampled) {
        if (!weak && !prior && !proportional && o.min_free_space_violations > 0 &&
            uv[2] < measured * (1.f - o.free_space_ratio))
          ++violations;
        continue;
      }
      auto supports = [&](int col, int row) {
        cv::Vec4f src;
        if (prior) {
          src = subpixel ? sample.nd : Packed(j, col, row);
          if (std::abs(uv[2] - src[3]) > depth_error * uv[2] ||
              uv[2] < maps[j].depth.at<float>(row, col) * (1.f - o.free_space_ratio))
            return false;
        }
        float d = prior ? src[3] : measured;
        if (!(d > 0.f)) return false;
        if constexpr (refine) {
          // A claimed ray cannot vote again this pass. Keep the round trip
          // when its failure could count as a free-space violation. Prior
          // completion also needs the original test to choose its 2x2 ray.
          if (!prior && occupied && uv[2] >= d * (1.f - o.free_space_ratio) &&
              (*occupied)[j][row * other.width + col] == uint8_t(pass))
            return false;
        }
        float px = subpixel ? sample.x : float(col), py = subpixel ? sample.y : float(row);
        auto point = BackprojectToWorld(other, px, py, d);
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
        if (refine || min_cos > 0.f || (weighted && angle > 0.f && valid_n)) {
          if (!prior) src = subpixel ? sample.nd : Packed(j, col, row);
          XYZ n_src{src[0], src[1], src[2]};
          if (ValidNormal(n_src)) {
            n_src /= float(cv::norm(n_src));
            if (min_cos > 0.f && ViewCos(point - centers[j], n_src) < min_cos) return false;
            if (angle > 0.f && valid_n && n.dot(n_src) < normal_cos) return false;
          } else {
            if (min_cos > 0.f || plane_gate || joint) return false;
            n_src = {};
          }
          if constexpr (refine) {
            float plane = std::abs(n_src.dot(p - point));
            if (plane_gate && plane > PlaneLimit(uv[2])) return false;
            obs[k + 1] = {
                point, n_src,           px, py, d, j, row * other.width + col, dx * dx + dy * dy,
                plane, sample.precision};
            if (joint) {
              float cosine = std::clamp(n.dot(n_src), -1.f, 1.f);
              if (cosine <= joint_cos) return false;
              // Pixel round trip, relative Z error and normal angle in radians.
              float error = std::sqrt(obs[k + 1].reproj2) + 200.f * std::abs(back[2] - z) / z +
                            10.f * std::acos(cosine);
              obs[k + 1].joint_score = std::exp(-error);
            }
          }
        }
        return true;
      };
      if (supports(u, v)) {
        hits[k] = v * other.width + u;
      } else if (prior && !subpixel && !f.priors[j].edge[v * other.width + u]) {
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
    if (check_visibility && f.visibility_all_views) {
      // Evaluate the wider visibility set only for candidates that can clear
      // the minimum support count. Unpaired cameras may veto but never vote.
      int votes = 0;
      for (size_t k = 0; k < sources.size(); ++k) votes += hits[k] >= 0;
      if (votes < required) return 0;
      if (AnyViewRejectsVisibility(i, x, y, p)) return 0;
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

  bool Verified(XYZ p, const Observation* obs, int count, int required) const {
    required = std::max(required, count / 2);  // At least half the original source votes.
    int support = 0;
    for (int i = 0; i < count; ++i) {
      const auto& a = obs[i];
      XYZ uv = ProjectWorldToCamera(frames[a.view].lens, p);
      float dx = uv[0] - a.u, dy = uv[1] - a.v;
      bool good = uv[2] > 0.f && dx * dx + dy * dy < e2 &&
                  std::abs(uv[2] - a.z) < depth_error * a.z &&
                  (!plane_gate || std::abs(a.n.dot(p - a.p)) <= PlaneLimit(uv[2]));
      if (!i && !good) return false;  // The reference must still see this point.
      if (i && good && ++support >= required) return true;
    }
    return false;
  }

  bool RobustEstimate(const Observation* obs, int count, int required, float footprint,
                      float* weights, float* final_weights, float& sum, XYZ& p) const {
    const auto& anchor = obs[MedianObservation(obs, weights, count, sum)];
    p = anchor.p;
    // Bound influence in units of the local footprint and accepted depth
    // interval. Trim a second, separated sheet before the two Huber steps.
    float offsets[kMaxObservations];
    for (int i = 0; i < count; ++i) {
      XYZ d = obs[i].p - anchor.p;
      offsets[i] = ValidNormal(anchor.n) ? std::abs(anchor.n.dot(d)) : std::sqrt(d.dot(d));
    }
    float mad = WeightedMedian(weights, count, sum, [&](int i) { return offsets[i]; });
    float delta = std::min(3.f * footprint, .45f * depth_error * obs[0].z);
    // A single high weight can make MAD zero. Only trim a second layer
    // when at least two measurements form a tight, separated cluster.
    float width = std::max(.125f * delta, 2.f * mad);
    float gap = std::numeric_limits<float>::infinity();
    int tight = 0;
    for (int i = 0; i < count; ++i) {
      if (offsets[i] <= width)
        ++tight;
      else
        gap = std::min(gap, offsets[i]);
    }
    bool split =
        count >= 5 && mad > .5f * delta && SelectSeparatedMode(obs, count, anchor, delta, weights);
    if (!split) {
      float trim = tight >= 2 && gap > 4.f * width ? width : 3.f * delta;
      for (int i = 0; i < count; ++i)
        if (offsets[i] > trim) weights[i] = 0.f;
    }
    for (int iter = 0; iter < 2; ++iter) {
      XYZ update{};
      sum = 0.f;
      for (int i = 0; i < count; ++i) {
        XYZ d = obs[i].p - p;
        float r2 = d.dot(d);
        float w = weights[i] * (r2 > delta * delta ? delta / std::sqrt(r2) : 1.f);
        final_weights[i] = w;
        update += d * w;
        sum += w;
      }
      if (!(sum > 0.f)) return false;
      p += update * (1.f / sum);
    }
    if (!Verified(p, obs, count, required)) {
      int best = int(std::max_element(weights, weights + count) - weights);
      p = obs[best].p;
      if (!Verified(p, obs, count, required)) return false;
      std::fill_n(final_weights, count, 0.f);
      final_weights[best] = sum = 1.f;
    }
    return true;
  }

  // Compare each measurement with its own camera's prior, in camera Z.
  // Subpixel samples use the same discrete ray as color, cost and occupancy.
  float PriorPenalty(const Observation* obs, int count) const {
    const int sources = count - 1;
    constexpr float kMaxRelativeDifference = .04f;
    float disagreement = 0.f;
    for (int k = 0; k < count; ++k) {
      const auto& a = obs[k];
      const auto& p = f.priors[a.view];
      const auto& lens = frames[a.view].lens;
      const float z = p.depth[a.pixel], confidence = p.confidence[a.pixel];
      if (!(z > 0.f && z >= lens.depth_min && z <= lens.depth_max && confidence > 0.f &&
            confidence <= 1.f))
        continue;
      const float difference = std::abs(z / a.z - 1.f);
      disagreement +=
          std::min(1.f, difference / kMaxRelativeDifference) * std::min(1.f, 3.f * confidence);
    }
    return accuracy.joint_prior_penalty * disagreement / (count * sources);
  }

  bool Estimate(const Observation* obs, int count, int required, Candidate& result) const {
    const auto& ref = obs[0];
    float joint_sum = 0.f;
    if (joint) {
      // Reduce only the votes left after the coupled path's occupancy recheck.
      for (int k = 1; k < count; ++k) joint_sum += obs[k].joint_score;
      const int sources = count - 1;
      // Both the early bound and the texture-specific gate must use the
      // same score, including after a source was claimed earlier in the strip.
      if (calibration.support_cap > 1.f && sources > 1)
        joint_sum *= std::sqrt(std::min(float(sources), calibration.support_cap));
      if (joint_sum <= sources * std::min(f.joint_min_score, f.joint_weak_min_score)) return false;
      const auto& image = frames[ref.view].color;
      const int x = ref.pixel % image.cols, y = ref.pixel / image.cols;
      const bool flat = WeakTexture(image, x, y, f.reliability_max_var);
      const float threshold = flat ? f.joint_weak_min_score : f.joint_min_score;
      if (joint_sum <= sources * threshold) return false;
      // A prior can only veto a marginal result. Skip all prior reads for
      // failed rays and for three or more independent source observations.
      if (sources <= 2 && accuracy.joint_prior_penalty > 0.f &&
          joint_sum <= sources * threshold * (1.f + PriorPenalty(obs, count)))
        return false;
      // The visibility veto depends only on the original reference ray and
      // immutable maps. Test it after the joint score discards weak matches,
      // before averaging. An occupancy change rechecks both predicates.
      if (flat && f.visibility_conflicts && f.visibility_all_views &&
          AnyViewRejectsVisibility(ref.view, x, y, ref.p))
        return false;
    }
    float footprint = Footprint(frames[ref.view].lens, ref.z);
    if (!(footprint > 0.f && std::isfinite(footprint))) return false;
    float weights[kMaxObservations], final_weights[kMaxObservations];
    float sum = 0.f, quality_sum = 0.f, best_baseline = 0.f;
    XYZ ray = ref.p - centers[ref.view];
    for (int i = 0; i < count; ++i) {
      const auto& a = obs[i];
      const auto& lens = frames[a.view].lens;
      float w = Weight(a.view, a.pixel % lens.width, a.pixel / lens.width, a.p, a.n);
      weights[i] = w;
      if (i && (f.robust_3d_fusion || f.decouple_support_dedup)) {
        // sin(parallax) saturates at about five degrees. Pure rotations
        // carry little independent depth information but still get a vote.
        XYZ other = ref.p - centers[a.view];
        XYZ cross = ray.cross(other);
        float denom = ray.dot(ray) * other.dot(other);
        float sine = denom > 0.f ? std::sqrt(cross.dot(cross) / denom) : 0.f;
        float baseline = std::clamp(sine * 12.f, 0.05f, 1.f);
        best_baseline = std::max(best_baseline, baseline);
        float scale = plane_gate ? PlaneLimit(a.z) : Footprint(lens, a.z);
        float residual = a.plane / scale;
        w *= baseline / (1.f + .25f * (a.reproj2 / e2 + residual * residual));
      }
      if (f.robust_3d_fusion) weights[i] = w * a.precision;
      if (i) {
        quality_sum += w;
        sum += weights[i];
      }
    }
    // Comparing the reference with the best available baseline also handles
    // co-located cameras without giving the reference an arbitrary 20x weight.
    float reference_quality = weights[0] * best_baseline;
    if (f.robust_3d_fusion) weights[0] = reference_quality;
    sum += weights[0];
    if (!(sum > 0.f && std::isfinite(sum))) return false;
    // Rank first by the number of supporting cameras. Break ties using
    // reference reliability and mean reliability across all measurements.
    float quality =
        float(count - 1) + 0.5f * (reference_quality + (quality_sum + reference_quality) / count);
    if (!std::isfinite(quality)) return false;

    XYZ p{};
    if (f.robust_3d_fusion) {
      if (!RobustEstimate(obs, count, required, footprint, weights, final_weights, sum, p))
        return false;
    } else {
      for (int i = 0; i < count; ++i) {
        final_weights[i] = weights[i];
        p += obs[i].p * weights[i];
      }
      p *= 1.f / sum;
    }
    if (!std::isfinite(p.dot(p))) return false;
    if (joint && f.decouple_support_dedup) {
      // Rank by geometric evidence actually retained after trimming a second layer.
      quality = 0.f;
      for (int k = 1; k < count; ++k)
        if (final_weights[k] > 0.f) quality += obs[k].joint_score;
    }
    XYZ normal{}, rgb{};
    float scatter = 0.f;
    for (int i = 0; i < count; ++i) {
      const auto& a = obs[i];
      float w = final_weights[i];
      normal += a.n * w;
      float residual = a.n.dot(a.p - p);
      scatter += w * residual * residual;
      auto& frame = frames[a.view];
      auto bgr = frame.color.at<cv::Vec3b>(a.pixel / frame.lens.width, a.pixel % frame.lens.width);
      rgb += XYZ{bgr[2] * w, bgr[1] * w, bgr[0] * w};
    }
    float length = float(cv::norm(normal));
    normal = length > 1.e-6f ? normal / length : ref.n;
    if (f.decouple_support_dedup && !ValidNormal(normal)) return false;
    auto channel = [&](float val) { return uint8_t(std::clamp(std::lround(val / sum), 0L, 255L)); };
    // Normal distance tolerance follows the retained observations' scatter.
    // Its cap is independent of the tangential thinning radius.
    float thickness = std::min(
        {.1f * footprint + 2.5f * std::sqrt(scatter / sum), 1.25f * footprint, PlaneLimit(ref.z)});
    result = {{{p[0], p[1], p[2]},
               {normal[0], normal[1], normal[2]},
               {channel(rgb[0]), channel(rgb[1]), channel(rgb[2])}},
              footprint,
              quality,
              thickness};
    return true;
  }

  bool Reduce(Observation* obs, const int* hits, int sources, int required, Candidate& out) const {
    int count = 1;
    for (int k = 0; k < sources; ++k) {
      if (hits[k] < 0) continue;
      if (count != k + 1) obs[count] = obs[k + 1];
      ++count;
    }
    return count > required && Estimate(obs, count, required, out);
  }
};

// Probe raw measured rays before occupancy, interpolation and any prior penalty.
// Reuse Match so the geometric tests and the score have exactly the same units.
JointScoreSample SampleJointScores(const std::vector<Frame>& frames, const std::vector<Maps>& maps,
                                   const std::vector<XYZ>& centers, const Neighbors& refs,
                                   Options o, const AccuracyOptions& accuracy,
                                   const std::atomic<bool>& cancel) {
  JointScoreSample result;
  if (frames.empty()) return result;
  result.high_coverage.resize(frames.size());
  o.fusion.subpixel_match = false;
  const AccuracyOptions off{0.f, false, 0.f};
  const JointScoreSample unadjusted;
  const FusionPass raw{frames, maps, centers, o, FusionStage::kStandard, off, unadjusted};
  constexpr size_t kSampleBudget = 16384;
  const size_t per_view = std::max<size_t>(1, kSampleBudget / frames.size());
  for (size_t i = 0; i < frames.size(); ++i) {
    Cancelled(cancel);
    if (refs[i].size() < 3) continue;
    const auto& frame = frames[i];
    const size_t first_position = result.positions;
    const size_t first_passed = result.passed;
    const size_t pixels = maps[i].depth.total();
    const size_t step = (pixels + per_view - 1) / per_view;
    // Stagger the position inside each stratum. A fixed offset would sample
    // only one image column when step is a multiple of the image width.
    uint32_t phase = 0;
    for (size_t start = 0; start < pixels; start += step) {
      ++result.positions;
      phase += 0x9e3779b9u;
      const size_t span = std::min(step, pixels - start);
      const size_t pixel = start + ((uint64_t(phase) * span) >> 32);
      const int x = pixel % frame.lens.width, y = pixel / frame.lens.width;
      int hits[kMaxObservations - 1];
      Observation obs[kMaxObservations];
      std::fill_n(hits, refs[i].size(), -1);
      const int need = raw.Match<true>(int(i), x, y, refs[i], hits, obs);
      if (!need) continue;
      int sources = 0;
      float sum = 0.f;
      for (size_t k = 0; k < refs[i].size(); ++k) {
        if (hits[k] < 0) continue;
        ++sources;
        sum += obs[k + 1].joint_score;
      }
      if (sources < std::max(3, need)) continue;
      const auto& f = o.fusion;
      const bool flat = WeakTexture(frame.color, x, y, f.reliability_max_var);
      ++result.eligible;
      result.passed += sum > sources * (flat ? f.joint_weak_min_score : f.joint_min_score);
    }
    // Count holes and unsupported rays in the denominator. A small patch
    // of good measurements cannot establish coverage for the whole camera.
    const size_t positions = result.positions - first_position;
    const size_t passed = result.passed - first_passed;
    result.high_coverage[i] = positions >= 64 && 3 * passed >= positions;
  }
  // Require enough samples and positive evidence. When rejections outnumber
  // passes by more than two to one, raise the effective source cap continuously.
  if (accuracy.adaptive_joint_score && result.eligible >= 128 && result.passed >= 16) {
    const float failures = float(result.eligible - result.passed);
    result.support_cap = std::clamp(failures / (2.f * result.passed), 1.f, 4.f);
  }
  return result;
}

// Include geometry and appearance in ties, never a frame index or worker ID.
bool Better(const Candidate& a, const Candidate& b) {
  if (a.quality != b.quality) return a.quality > b.quality;
  if (a.footprint != b.footprint) return a.footprint < b.footprint;
  if (a.thickness != b.thickness) return a.thickness < b.thickness;
  if (a.point.xyz != b.point.xyz) return a.point.xyz < b.point.xyz;
  if (a.point.normal != b.point.normal) return a.point.normal < b.point.normal;
  return a.point.rgb < b.point.rgb;
}

// Chained spatial hash. Allocate nodes only for accepted surfaces, in pages
// so growing a large cloud never needs two full copies of the index.
class SurfaceGrid {
  struct Node {
    XYZ p, n;
    float footprint, thickness;
    uint32_t next;
    bool pending;
  };
  static constexpr unsigned kPage = 1024;
  std::vector<std::unique_ptr<Node[]>> pages;
  std::vector<uint32_t> heads;
  std::vector<double> cells;
  uint32_t size = 0;
  size_t limit;
  float scale, cosine;

  uint32_t Hash(int x, int y, int z, uint32_t layer) const {
    return (uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(z) * 83492791u ^
            layer * 2654435761u) &
           (heads.size() - 1);
  }

  // Hash collisions only add exact geometric checks. A pending neighbor
  // cannot suppress another point until both reach the global merge.
  bool Duplicate(uint32_t head, XYZ p, XYZ n, const Candidate& a, bool& pending) const {
    while (head) {
      const Node& b = pages[(head - 1) / kPage][(head - 1) % kPage];
      head = b.next;
      XYZ d = p - b.p;
      float pixel = std::min(a.footprint, b.footprint);
      float radius = pixel * scale;
      if (d.dot(d) >= radius * radius || n.dot(b.n) <= cosine) continue;
      // Check both tangent planes with the tighter of their measured spreads.
      float thickness = std::min(a.thickness, b.thickness);
      if (std::abs(n.dot(d)) > thickness || std::abs(b.n.dot(d)) > thickness) continue;
      if (!b.pending) return true;
      pending = true;
    }
    return false;
  }

 public:
  SurfaceGrid(const Options::FusionOptions& f, size_t candidates, size_t bytes, double cell)
      : scale(f.dedup_cell_scale > 0.f ? f.dedup_cell_scale : 1.f),
        cosine(std::max(0.f, std::cos(f.dedup_normal_deg * float(CV_PI / 180.0)))) {
    if (cell > 0.) cells.push_back(cell);
    size_t buckets = 1;
    while (buckets < candidates && buckets * 2 * sizeof(uint32_t) <= bytes / 6) buckets *= 2;
    heads.resize(buckets);
    limit = (bytes - buckets * sizeof(uint32_t)) / (kPage * sizeof(Node));
  }

  bool Insert(const Candidate& a, bool& pending) {
    XYZ p(a.point.xyz.data()), n(a.point.normal.data());
    double radius = double(scale) * a.footprint;
    if (cells.empty()) cells.push_back(1.8 * radius);
    // Use a separate cell size for each factor of four. Every retained radius
    // is <= its cell size. Query all occupied scales, at most 27 cells each.
    double cell = cells.front();
    while (radius > cell) cell *= 4;
    while (radius <= cell / 4) cell /= 4;
    if (std::find(cells.begin(), cells.end(), cell) == cells.end()) cells.push_back(cell);
    uint32_t bucket = 0;
    for (uint32_t layer = 0; layer < cells.size(); ++layer) {
      double inv = 1. / cells[layer], reach = std::min(1., radius * inv);
      int lo[3], hi[3], center[3];
      for (int k = 0; k < 3; ++k) {
        // Clamping extreme scene offsets only increases hash collisions.
        double q = std::clamp(p[k] * inv, -1.e9, 1.e9);
        lo[k] = int(std::floor(q - reach));
        hi[k] = int(std::floor(q + reach));
        center[k] = int(std::floor(q));
      }
      uint32_t home = Hash(center[0], center[1], center[2], layer);
      if (cells[layer] == cell) bucket = home;
      if (Duplicate(heads[home], p, n, a, pending)) return false;
      for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
          for (int x = lo[0]; x <= hi[0]; ++x) {
            uint32_t h = Hash(x, y, z, layer);
            if (h != home && Duplicate(heads[h], p, n, a, pending)) return false;
          }
    }
    if (size == UINT32_MAX)
      throw Status{Error::kResource, "too many surface representatives", "fusion"};
    if (size % kPage == 0) {
      if (pages.size() >= limit)
        throw Status{Error::kResource, "surface grid exceeds host memory budget", "fusion"};
      pages.emplace_back(std::make_unique<Node[]>(kPage));
    }
    pages.back()[size % kPage] = {p, n, a.footprint, a.thickness, heads[bucket], pending};
    heads[bucket] = ++size;
    return true;
  }
};

std::FILE* OpenFusionScratchFile(const std::string& scratch_dir) {
#ifndef _WIN32
  // Never redirect a potentially large spill to the system volume when the
  // caller's selected location is unavailable.
  const char* dir = scratch_dir.empty() ? std::getenv("TMPDIR") : scratch_dir.c_str();
  if (dir && *dir) {
    auto path = (std::filesystem::path(dir) / "acmmp_fusion_XXXXXX").string();
    int fd = ::mkstemp(path.data());
    if (fd < 0) return nullptr;
    if (::unlink(path.c_str()) == 0) {
      if (auto* file = ::fdopen(fd, "w+b")) return file;
    }
    ::close(fd);
    return nullptr;
  }
#endif
  return std::tmpfile();
}

// The same sorted runs can live in RAM or in one anonymous file. Keep a
// small window per run during the final k-way merge.
struct CandidateRun {
  static_assert(std::is_trivially_copyable_v<Candidate>);
  std::vector<Candidate> data;
  size_t pos = 0, remaining = 0;
  long offset = 0;
  bool filtered = false;

  void Spill(std::FILE* file) {
    offset = std::ftell(file);
    remaining = data.size();
    if (offset < 0 || std::fwrite(data.data(), sizeof(Candidate), remaining, file) != remaining)
      throw Status{Error::kIo, "cannot write fusion candidates", "fusion"};
    std::vector<Candidate>().swap(data);
  }

  void Read(std::FILE* file, Candidate* dest, size_t n) {
    if (std::fseek(file, offset, SEEK_SET) || std::fread(dest, sizeof(Candidate), n, file) != n)
      throw Status{Error::kIo, "cannot read fusion candidates", "fusion"};
    offset += n * sizeof(Candidate);
    remaining -= n;
  }

  bool Ready(std::FILE* file, size_t window) {
    if (pos < data.size()) return true;
    if (!remaining) return false;
    data.resize(std::min(window, remaining));
    Read(file, data.data(), data.size());
    pos = 0;
    return true;
  }
};

constexpr int kRegionBits = 7;
constexpr int kRegions = 1 << kRegionBits;
constexpr size_t kGridBytesPerPoint = 64;  // One node plus hash slots, rounded up.
constexpr size_t kGridSlack = 65536;       // Last, partially used page.

// Spatial partitioning changes scheduling only. A point whose search sphere
// touches another region must wait for the global merge. Propagate this status
// to every lower-ranked point that a pending point could suppress. All other
// decisions are final by induction in quality order, including at tile seams.
void PartitionRuns(std::vector<CandidateRun>& runs, const Options::FusionOptions& f, double cell,
                   ThreadPool& pool, const std::atomic<bool>& cancel) {
  double inv = 1. / (64 * cell);
  double scale = f.dedup_cell_scale > 0.f ? f.dedup_cell_scale : 1.f;
  std::vector<std::array<size_t, kRegions>> offsets(runs.size());
  pool.For(int(runs.size()), [&](int k) {
    Cancelled(cancel);
    for (auto& a : runs[k].data) {
      uint32_t hash = 0;
      double radius = a.footprint * scale * inv;
      // An orthogonal change of basis avoids deferring entire axis-aligned
      // walls when a partition boundary happens to coincide with a wall.
      auto& p = a.point.xyz;
      double x = p[0], y = p[1], z = p[2];
      for (double coord : {x + 2 * y + 2 * z, 2 * x + y - 2 * z, -2 * x + 2 * y - z}) {
        double q = std::clamp(coord * (inv / 3), -1.e9, 1.e9) + .5, bin = std::floor(q);
        hash = hash * 16777619u ^ uint32_t(int(bin));
        a.pending |= std::min(q - bin, bin + 1 - q) <= radius;
      }
      a.region = (hash * 2654435761u) >> (32 - kRegionBits);
      ++offsets[k][a.region];
    }
  });
  std::vector<CandidateRun> regions(kRegions);
  pool.For(kRegions, [&](int j) {
    size_t size = 0;
    for (auto& offset : offsets) {
      size_t n = offset[j];
      offset[j] = size;
      size += n;
    }
    regions[j].data.resize(size);
  });
  pool.For(int(runs.size()), [&](int k) {
    for (const auto& a : runs[k].data) regions[a.region].data[offsets[k][a.region]++] = a;
  });
  runs = std::move(regions);
}

// Never suppress a point until its entire spatial region has voted.
void SortRuns(std::vector<CandidateRun>& runs, const Options::FusionOptions& f, double cell,
              bool filter, ThreadPool& pool, const std::atomic<bool>& cancel) {
  pool.For(int(runs.size()), [&](int j) {
    auto& run = runs[j];
    auto& data = run.data;
    if (data.empty()) return;
    Cancelled(cancel);
    std::sort(data.begin(), data.end(), Better);
    if (!filter) return;
    SurfaceGrid grid(f, data.size(), kGridBytesPerPoint * data.size() + kGridSlack, cell);
    size_t keep = 0;
    for (size_t i = 0; i < data.size(); ++i) {
      if ((i & 4095) == 0) Cancelled(cancel);
      auto& a = data[i];
      if (grid.Insert(a, a.pending)) data[keep++] = a;
    }
    data.resize(keep);
    run.filtered = true;
  });
}

using RegionRuns = std::array<std::vector<CandidateRun>, kRegions>;

// Read complete regions in bounded batches. A highly concentrated region
// larger than the working set stays in sorted runs for the exact global merge.
void CombineRegions(RegionRuns& regions, std::vector<CandidateRun>& output, std::FILE* file,
                    size_t capacity, const Options::FusionOptions& f, double cell, ThreadPool& pool,
                    const std::atomic<bool>& cancel) {
  std::vector<CandidateRun> batch;
  size_t used = 0;
  auto flush = [&] {
    if (batch.empty()) return;
    SortRuns(batch, f, cell, true, pool, cancel);
    if (std::fseek(file, 0, SEEK_END))
      throw Status{Error::kIo, "cannot append fusion candidates", "fusion"};
    for (auto& run : batch) {
      run.Spill(file);
      output.push_back(std::move(run));
    }
    batch.clear();
    used = 0;
  };
  for (auto& parts : regions) {
    Cancelled(cancel);
    size_t count = 0;
    for (auto& run : parts) count += run.remaining;
    if (!count) continue;
    if (count > capacity) {
      for (auto& run : parts) output.push_back(std::move(run));
      continue;
    }
    if (used + count > capacity) flush();
    auto& data = batch.emplace_back().data;
    data.resize(count);
    size_t pos = 0;
    for (auto& run : parts) {
      size_t n = run.remaining;
      run.Read(file, data.data() + pos, n);
      pos += n;
    }
    used += count;
  }
  flush();
}

template <class Emit>
void FuseIndependent(const std::vector<Frame>& frames, const std::vector<Maps>& maps,
                     const std::vector<XYZ>& centers, const Neighbors& refs, const Options& o,
                     ThreadPool& pool, Statistics& stats, const std::atomic<bool>& cancel,
                     const AccuracyOptions& accuracy, const JointScoreSample& sample, Emit emit) {
  const auto& f = o.fusion;
  std::vector<FusionPass> passes;
  passes.push_back({frames, maps, centers, o, FusionStage::kStandard, accuracy, sample});
  if (f.weak_tex_max_rel_depth_error > o.max_relative_depth_error)
    passes.push_back({frames, maps, centers, o, FusionStage::kWeak, accuracy, sample});
  if (f.prior_completion)
    passes.push_back({frames, maps, centers, o, FusionStage::kPrior, accuracy, sample});

  struct Tile {
    int view, start, end;
  };
  constexpr int kTile = 65536;
  std::vector<Tile> tiles;
  std::vector<float> samples;
  size_t pixels = 0, resident = 65536 * (sizeof(Point) + 27);
  for (int i = 0; i < int(maps.size()); ++i) {
    Cancelled(cancel);
    const auto& m = maps[i];
    for (const auto* mat : {&m.depth, &m.cost, &m.packed, &frames[i].color, &frames[i].gray})
      resident += mat->total() * mat->elemSize();
    int n = int(m.depth.total());
    if (!f.priors.empty()) {
      const auto& p = f.priors[i];
      resident += size_t(n) *
                  (4 * bool(p.depth) + 12 * bool(p.normal) + 4 * bool(p.confidence) + bool(p.edge));
    }
    pixels += n;
    for (int start = 0; start < n; start += kTile)
      tiles.push_back({i, start, std::min(n, start + kTile)});
    // The sampled median only tunes hash occupancy. Actual tests always
    // use both points' own footprints, including across hash levels.
    for (int q = 0; q < n; q += 4093) {
      float z = m.depth.at<float>(q / m.depth.cols, q % m.depth.cols);
      float pixel = Footprint(frames[i].lens, z);
      if (pixel > 0.f && std::isfinite(pixel)) samples.push_back(pixel);
    }
  }
  if (tiles.empty()) return;
  std::sort(samples.begin(), samples.end());
  double cell = samples.empty() ? 0.
                                : 1.8 * samples[samples.size() / 2] *
                                      (f.dedup_cell_scale > 0.f ? f.dedup_cell_scale : 1.f);
  resident += tiles.size() * (2 * sizeof(Tile) + 2 * sizeof(CandidateRun) + sizeof(CandidateRun*));
  resident += samples.capacity() * sizeof(float);
  size_t budget = size_t(o.host_memory_budget_mb) * 1024 * 1024;
  if (budget <= resident + (1u << 20))
    throw Status{Error::kResource, "no memory for fusion candidates", "fusion"};
  size_t available = budget - resident;
  constexpr size_t kLocalBytes = sizeof(Candidate) + kGridBytesPerPoint;
  constexpr size_t kOverhead = kRegions * kGridSlack;
  const bool partition = cell > 0. && pixels > 2 * kTile && available > 4 * kOverhead;
  const bool spill = partition ? pixels > (available - kOverhead) / kLocalBytes
                               : pixels * sizeof(Candidate) > available / 2;
  std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
      spill ? OpenFusionScratchFile(o.scratch_directory) : nullptr, &std::fclose);
  if (spill && !file) throw Status{Error::kIo, "cannot open fusion scratch file", "fusion"};
  // Reuse a bounded working set for external sorting, leaving headroom
  // for allocation granularity, run descriptors and the sort/merge buffers.
  const size_t working = std::min<size_t>(available - available / 4, 512u << 20);
  const size_t capacity =
      partition ? (working - kOverhead) / kLocalBytes : available / sizeof(Candidate);
  size_t block = spill ? std::min<size_t>(64, capacity / kTile) : tiles.size();
  if (!block) throw Status{Error::kResource, "no memory for fusion tiles", "fusion"};

  RegionRuns regions;
  std::vector<CandidateRun> runs;
  size_t candidates = 0;
  for (size_t start = 0; start < tiles.size(); start += block) {
    int batch = int(std::min(block, tiles.size() - start));
    std::vector<CandidateRun> chunks(batch);
    pool.For(batch, [&](int k) {
      auto tile = tiles[start + k];
      int i = tile.view, width = frames[i].lens.width;
      const auto& sources = refs[i];
      auto& data = chunks[k].data;
      data.reserve(tile.end - tile.start);
      Observation obs[kMaxObservations];
      int hits[kMaxObservations - 1];
      for (int q = tile.start; q < tile.end; ++q) {
        if ((q & 4095) == 0) Cancelled(cancel);
        for (const auto& pass : passes) {
          std::fill_n(hits, sources.size(), -1);
          int need = pass.Match<true>(i, q % width, q / width, sources, hits, obs);
          if (!need) continue;
          Candidate a;
          if (!pass.Reduce(obs, hits, int(sources.size()), need, a)) continue;
          data.push_back(a);
          break;  // Only recover reference pixels which failed stricter checks.
        }
      }
    });
    if (partition) PartitionRuns(chunks, f, cell, pool, cancel);
    SortRuns(chunks, f, cell, partition && !spill, pool, cancel);
    for (size_t j = 0; j < chunks.size(); ++j) {
      auto& run = chunks[j];
      if (run.data.empty()) continue;
      candidates += run.data.size();
      if (spill) run.Spill(file.get());
      if (partition && spill)
        regions[j].push_back(std::move(run));
      else
        runs.push_back(std::move(run));
    }
  }
  if (!candidates) return;
  if (partition && spill)
    CombineRegions(regions, runs, file.get(), capacity, f, cell, pool, cancel);
  if (spill) {
    if (std::fflush(file.get()) || std::fseek(file.get(), 0, SEEK_END))
      throw Status{Error::kIo, "cannot finalize fusion candidates", "fusion"};
    long bytes = std::ftell(file.get());
    if (bytes < 0) throw Status{Error::kIo, "cannot size fusion candidates", "fusion"};
    stats.scratch_bytes += size_t(bytes);
  }

  size_t window = std::min<size_t>(1024, available / (4 * runs.size() * sizeof(Candidate)));
  if (!window) throw Status{Error::kResource, "no memory for fusion merge", "fusion"};
  auto worse = [](const CandidateRun* a, const CandidateRun* b) {
    return Better(b->data[b->pos], a->data[a->pos]);
  };
  std::priority_queue<CandidateRun*, std::vector<CandidateRun*>, decltype(worse)> heap(worse);
  for (auto& run : runs)
    if (run.Ready(file.get(), window)) heap.push(&run);
  size_t storage = sizeof(Candidate) * (spill ? runs.size() * window : pixels);
  SurfaceGrid grid(f, partition ? candidates / 8 : candidates, available - storage, cell);
  size_t processed = 0;
  while (!heap.empty()) {
    if ((processed++ & 4095) == 0) Cancelled(cancel);
    auto* run = heap.top();
    heap.pop();
    const auto& a = run->data[run->pos++];
    bool pending = false;
    if ((run->filtered && !a.pending) || grid.Insert(a, pending)) emit(a.point);
    if (run->Ready(file.get(), window)) heap.push(run);
  }
}
}  // namespace
FusionStripPlan PlanFusionStrip(const Options& o, int width, int height, size_t sources) {
  const auto& f = o.fusion;
  const bool refine =
      o.fusion_mode == 1 && (f.joint_consistency || f.subpixel_match || f.robust_3d_fusion ||
                             f.max_plane_dist_ratio > 0.f || f.max_plane_dist_m > 0.f);
  if (width <= 0 || height <= 0 || !sources || (o.fusion_mode == 1 && f.decouple_support_dedup))
    return {0, 0, false};
  const size_t per_pixel =
      refine ? (sources + 1) * sizeof(Observation) + sizeof(StripEstimate) : sources * sizeof(int);
  const size_t row_bytes = size_t(width) * per_pixel;
  const int rows =
      std::min(height, refine ? int(std::clamp<size_t>((16u << 20) / row_bytes, 1, 32)) : 32);
  return {rows, rows * (row_bytes + size_t(width) * sizeof(uint8_t)), refine};
}

void FuseDepthMaps(const std::vector<Frame>& frames, const std::vector<Maps>& maps,
                   const Neighbors& refs, const Options& o, ThreadPool& pool, ResultSink& sink,
                   Statistics& stats, const std::atomic<bool>& cancel) {
  FuseDepthMaps(frames, maps, refs, o, pool, sink, stats, cancel, {});
}

void FuseDepthMaps(const std::vector<Frame>& frames, const std::vector<Maps>& maps,
                   const Neighbors& refs, const Options& o, ThreadPool& pool, ResultSink& sink,
                   Statistics& stats, const std::atomic<bool>& cancel,
                   const AccuracyOptions& requested, JointScoreSample* sample) {
  ValidateAccuracyOptions(o, requested);
  const auto accuracy = EffectiveAccuracy(o, requested);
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
  auto finish = [&] {
    flush();
    if (auto* consumer = dynamic_cast<FusedMapsSink*>(&sink)) {
      Cancelled(cancel);
      const auto start = Clock::now();
      consumer->OnFused(frames, maps, pool);
      stats.output_ms += Ms(start);
    }
  };
  const bool weighted = o.fusion_mode == 1;
  const auto& options = o.fusion;
  if (maps.size() != frames.size() || refs.size() != frames.size())
    throw Status{Error::kInvalidArgument, "inconsistent fusion view counts", "fusion"};
  for (const auto& list : refs)
    if (list.size() >= kMaxObservations)
      throw Status{Error::kInvalidArgument, "too many fusion sources", "fusion"};
  if (weighted && (options.prior_completion || !options.priors.empty())) {
    if (options.priors.size() != frames.size())
      throw Status{Error::kInvalidArgument, "wrong fusion prior count", "fusion"};
    for (size_t i = 0; i < frames.size(); ++i) {
      const auto& p = options.priors[i];
      if (int(p.width) != frames[i].lens.width || int(p.height) != frames[i].lens.height ||
          (accuracy.joint_prior_penalty > 0.f && (!p.depth || !p.confidence)) ||
          (options.prior_completion && (!p.depth || !p.normal || !p.confidence || !p.edge)))
        throw Status{Error::kInvalidArgument, "missing or misaligned fusion prior", "fusion"};
    }
  }
  JointScoreSample measured;
  if (accuracy.NeedsJointSample())
    measured = SampleJointScores(frames, maps, cam_centers, refs, o, accuracy, cancel);
  if (sample) *sample = measured;
  if (weighted && options.decouple_support_dedup) {
    FuseIndependent(frames, maps, cam_centers, refs, o, pool, stats, cancel, accuracy, measured,
                    [&](const Point& point) {
                      batch.push_back(point);
                      if (batch.size() == 65536) flush();
                    });
    finish();
    return;
  }
  Occupancy used;
  for (auto& map : maps) used.emplace_back(map.depth.total());
  std::vector<float> conflict_limits;
  if (weighted && options.visibility_conflicts && options.visibility_all_views) {
    // Prune only when neither the ordinary nor the single-camera veto
    // can pass VisibilityRejected's strict < test, even at the farthest pixel.
    conflict_limits.resize(maps.size());
    pool.For(int(maps.size()), [&](int i) {
      Cancelled(cancel);
      double farthest;
      cv::minMaxLoc(maps[i].depth, nullptr, &farthest);
      const float ratio = accuracy.high_coverage_conflict_depth_ratio;
      const bool single =
          ratio > 0.f && size_t(i) < measured.high_coverage.size() && measured.high_coverage[i];
      const float eff_ratio =
          single ? std::min(options.conflict_depth_ratio, ratio) : options.conflict_depth_ratio;
      conflict_limits[i] = float(farthest) * (1.f - eff_ratio);
    });
  }
  auto run = [&](FusionStage pass) {
    FusionPass fusion{frames,   maps,  cam_centers,           o, pass, accuracy,
                      measured, &used, conflict_limits.data()};
    const uint8_t stage = uint8_t(pass);
    for (size_t i = 0; i < frames.size(); ++i) {
      auto& f = frames[i];
      auto& c = f.lens;
      const int count = int(refs[i].size());
      const auto plan = PlanFusionStrip(o, c.width, c.height, count);
      if (!plan.rows) continue;
      // Workers only read immutable geometry. Recheck all occupancy bits at commit.
      const int strip = plan.rows;
      const bool refine = plan.refine;
      // A hit is the validity bit for the corresponding observation. Reuse
      // the strip without clearing hundreds of bytes of unused geometry per
      // pixel. Each worker resets the small hit list before publishing it.
      const size_t capacity = size_t(strip) * c.width;
      std::vector<int> matches(refine ? 0 : capacity * count);
      std::vector<uint8_t> required(capacity);
      std::vector<Observation> observations(refine ? capacity * (count + 1) : 0);
      std::vector<StripEstimate> estimates(refine ? capacity : 0);
      for (int y0 = 0; y0 < c.height; y0 += strip) {
        Cancelled(cancel);
        int rows = std::min(strip, c.height - y0);
        pool.For(rows, [&](int row) {
          int y = row + y0;
          // A worker owns a row of width * (count + 1) observations. Pack
          // only the votes the serial commit may need, including rejections.
          auto* next = refine ? observations.data() + size_t(row) * c.width * (count + 1) : nullptr;
          for (int x = 0; x < c.width; ++x) {
            size_t q = size_t(row) * c.width + x;
            if (used[i][y * c.width + x]) {
              required[q] = 0;
              continue;
            }
            if (!refine) {
              auto* hits = matches.data() + q * count;
              std::fill_n(hits, count, -1);
              required[q] = fusion.Match(i, x, y, refs[i], hits);
              continue;
            }
            int hits[kMaxObservations];
            std::fill_n(hits, count, -1);
            auto* obs = next;
            const int need = fusion.Match<true>(i, x, y, refs[i], hits, obs);
            required[q] = 0;
            if (!need) continue;
            int n = 1;
            for (int k = 0; k < count; ++k) {
              if (hits[k] < 0 || used[refs[i][k]][hits[k]] == stage) continue;
              if (n != k + 1) obs[n] = obs[k + 1];
              ++n;
            }
            if (n <= need) continue;
            required[q] = need;
            auto& estimate = estimates[q];
            estimate.observation_count = n;
            next += n;
            Candidate candidate;
            estimate.accepted = fusion.Estimate(obs, n, need, candidate);
            if (estimate.accepted) estimate.point = candidate.point;
          }
        });
        // Walk the same packed rows without growing StripEstimate or changing
        // the strip budget. Only pixels with a nonzero requirement own slots.
        size_t row_end = 0, next_observation = 0;
        for (size_t q = 0; q < size_t(rows) * size_t(c.width); ++q) {
          size_t offset = size_t(y0) * size_t(c.width) + q;
          if (!required[q]) continue;
          if (refine) {
            // Commit in raster order. Only votes claimed earlier in this
            // strip can change the result. Preserve source order and repeat
            // the complete reduction on any change, including rejections.
            auto& estimate = estimates[q];
            if (q >= row_end) {
              const size_t first = q - q % c.width;
              next_observation = first * (count + 1);
              row_end = first + c.width;
            }
            auto* obs = observations.data() + next_observation;
            next_observation += estimate.observation_count;
            if (used[i][offset]) continue;
            int n = 1;
            for (int k = 1; k < estimate.observation_count; ++k) {
              if (used[obs[k].view][obs[k].pixel] == stage) continue;
              if (n != k) obs[n] = obs[k];
              ++n;
            }
            if (n != estimate.observation_count) {
              Candidate candidate;
              if (n <= required[q] || !fusion.Estimate(obs, n, required[q], candidate)) continue;
              estimate.point = candidate.point;
            } else if (!estimate.accepted) {
              continue;
            }
            for (int k = 0; k < n; ++k) used[obs[k].view][obs[k].pixel] = stage;
            batch.push_back(estimate.point);
            if (batch.size() == 65536) flush();
            continue;
          }
          if (used[i][offset]) continue;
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
  finish();
}
}  // namespace acmmp::detail
