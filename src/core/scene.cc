#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <unordered_map>

#include "core/reconstruction_internal.h"
namespace acmmp::detail {
void ValidateAccuracyOptions(const Options& o, const AccuracyOptions& a) {
  if (!(a.joint_prior_penalty >= 0.f && a.joint_prior_penalty <= 2.f))
    throw Status{Error::kInvalidArgument, "joint_prior_penalty must be in [0, 2]", "initialize"};
  const auto& f = o.fusion;
  const bool visibility =
      o.fusion_mode == 1 && f.joint_consistency && f.visibility_conflicts && f.visibility_all_views;
  if (!(a.high_coverage_conflict_depth_ratio >= 0.f &&
        a.high_coverage_conflict_depth_ratio < (visibility ? o.free_space_ratio : 1.f)))
    throw Status{Error::kInvalidArgument,
                 "high_coverage_conflict_depth_ratio must be in [0, free_space_ratio)",
                 "initialize"};
}

AccuracyOptions EffectiveAccuracy(const Options& o, AccuracyOptions a) {
  if (o.fusion_mode != 1 || !o.fusion.joint_consistency) return {0.f, false, 0.f};
  // Missing priors only affect the prior term. Sampling uses measured maps.
  if (o.fusion.priors.empty()) a.joint_prior_penalty = 0.f;
  if (!o.fusion.visibility_conflicts || !o.fusion.visibility_all_views)
    a.high_coverage_conflict_depth_ratio = 0.f;
  return a;
}

// Check the final map size before scheduling any GPU work.
void ValidateJointPriors(const Scene& scene, const Options& o) {
  if (o.fusion.priors.size() != scene.views.size())
    throw Status{Error::kInvalidArgument, "wrong fusion prior count", "validate"};
  for (size_t i = 0; i < scene.views.size(); ++i) {
    const auto& view = scene.views[i];
    const auto c = ScaleCamera(view.camera, o.max_image_size);
    const auto& p = o.fusion.priors[i];
    if (!p.depth || !p.confidence || p.width != c.width || p.height != c.height)
      throw Status{Error::kInvalidArgument, "expected aligned prior depth and confidence",
                   "validate", view.view_id};
  }
}

void ValidateOptions(const Options& o) {
  const auto& f = o.fusion;
  auto views = [](int n) { return n >= 1 && n <= 32; };
  auto angle = [](float degrees) { return degrees > 0.f && degrees <= 180.f; };
  if (!(f.min_view_cos >= 0.f && f.min_view_cos <= 1.f && f.max_depth_grad_rel >= 0.f &&
        std::isfinite(f.max_depth_grad_rel) && views(f.edge_min_consistent_views) &&
        f.edge_max_cost >= 0.f && f.edge_max_cost <= 2.f && f.high_cost_thresh >= 0.f &&
        f.high_cost_thresh <= 2.f && views(f.high_cost_min_views) &&
        f.max_free_space_violation_ratio >= 0.f && f.max_free_space_violation_ratio <= 1.f &&
        f.weak_tex_max_rel_depth_error >= 0.f && f.weak_tex_max_rel_depth_error < 1.f &&
        angle(f.weak_tex_max_normal_angle_deg) && f.weak_tex_min_views >= 3 &&
        views(f.weak_tex_min_views) && f.prior_min_conf >= 0.f && f.prior_min_conf <= 1.f &&
        f.prior_max_rel_depth_error > 0.f && f.prior_max_rel_depth_error < 1.f &&
        angle(f.prior_max_normal_angle_deg) && f.prior_min_views >= 2 && views(f.prior_min_views) &&
        f.max_plane_dist_ratio >= 0.f && f.max_plane_dist_ratio < 1.f &&
        f.max_plane_dist_m >= 0.f && std::isfinite(f.max_plane_dist_m) &&
        f.weak_tex_max_var >= 0.f && std::isfinite(f.weak_tex_max_var) &&
        f.dedup_cell_scale >= 0.f && std::isfinite(f.dedup_cell_scale) &&
        f.dedup_normal_deg >= 0.f && f.dedup_normal_deg <= 90.f && angle(f.joint_normal_deg) &&
        f.joint_min_score >= 0.f && f.joint_min_score < 1.f && f.joint_weak_min_score >= 0.f &&
        f.joint_weak_min_score < 1.f && f.reliability_max_var >= 0.f &&
        std::isfinite(f.reliability_max_var) && f.conflict_depth_ratio > 0.f &&
        f.conflict_depth_ratio < 1.f && views(f.strong_conflict_views) &&
        views(f.weak_conflict_views) && (!f.decouple_support_dedup || f.dedup_normal_deg > 0.f)))
    throw Status{Error::kInvalidArgument, "invalid weighted fusion parameters", "initialize"};
  if (o.device_id < 0 || o.cpu_threads < 0 || o.gpu_streams < 0 || o.gpu_memory_budget_mb < 0 ||
      o.gpu_memory_reserve_mb < 0 || o.host_memory_budget_mb <= 0 || o.max_image_size > 65535 ||
      o.max_image_size < 0 || o.max_image_size == 1 || o.min_scale_size < 2 || o.patch_size < 3 ||
      o.patch_size % 2 == 0 || o.patch_size > 255 || o.radius_increment < 1 ||
      o.radius_increment >= o.patch_size ||
      (o.center_cross && (o.patch_size != 11 || o.radius_increment != 2)) ||
      !(o.sigma_spatial > 0 && o.sigma_color > 0 &&
        std::isfinite(o.sigma_color + o.sigma_spatial)) ||
      o.top_k < 0 || o.top_k > 32 || o.patchmatch_iterations < 1 ||
      o.patchmatch_iterations > 1000 || o.geometric_iterations < 0 ||
      o.geometric_iterations > 1000 || o.min_consistent_views < 1 || o.min_consistent_views > 32 ||
      !(o.max_reprojection_error_px > 0 && o.max_relative_depth_error > 0 &&
        std::isfinite(o.max_reprojection_error_px + o.max_relative_depth_error)) ||
      o.fusion_mode < 0 || o.fusion_mode > 1 ||
      !(o.planar_max_normal_angle_deg > 0 && o.planar_max_normal_angle_deg <= 180.f &&
        o.planar_max_plane_residual_rel > 0 && o.planar_max_edge_grad > 0 &&
        std::isfinite(o.planar_max_normal_angle_deg + o.planar_max_plane_residual_rel +
                      o.planar_max_edge_grad)) ||
      !(o.low_light_clahe_clip > 0 && std::isfinite(o.low_light_clahe_clip)) ||
      !(o.max_normal_angle_deg >= 0 && o.max_normal_angle_deg <= 180.f &&
        std::isfinite(o.max_normal_angle_deg)) ||
      o.min_free_space_violations < 0 || o.min_free_space_violations > 32 ||
      !(o.free_space_ratio > 0 && o.free_space_ratio < 0.9f && std::isfinite(o.free_space_ratio)) ||
      !(o.external_prior_weight >= 0 && o.external_prior_weight <= 1.f &&
        o.external_prior_low_tex_var > 0 && o.external_prior_cost_thresh >= 0 &&
        o.external_prior_cost_thresh <= 2.f && o.external_prior_depth_sigma_rel > 0 &&
        o.external_prior_angle_sigma_deg > 0 && o.external_prior_angle_sigma_deg <= 180.f &&
        o.external_prior_depth_edge_rel > 0 && o.external_prior_completion_conf >= 0 &&
        o.external_prior_completion_conf <= 1.f &&
        std::isfinite(o.external_prior_weight + o.external_prior_low_tex_var +
                      o.external_prior_cost_thresh + o.external_prior_depth_sigma_rel +
                      o.external_prior_angle_sigma_deg + o.external_prior_depth_edge_rel +
                      o.external_prior_completion_conf)) ||
      o.apd_max_radius < 4 || o.apd_max_radius > 256 || o.apd_num_anchors < 1 ||
      o.apd_num_anchors > 8 || (o.apd_taps != 9 && o.apd_taps != 13 && o.apd_taps != 25) ||
      !(o.apd_strong_var > 0 && o.apd_center_weight >= 0 && o.apd_center_weight <= 1.f &&
        o.apd_plane_rel > 0 && o.apd_trigger_cost >= 0 && o.apd_trigger_cost <= 2.f &&
        o.apd_min_conf >= 0 && o.apd_min_conf <= 1.f &&
        std::isfinite(o.apd_strong_var + o.apd_center_weight + o.apd_plane_rel)))
    throw Status{Error::kInvalidArgument, "invalid runtime or matching parameters", "initialize"};
}
void ValidateCameraAndImage(const Camera& c, const ImageView& im, uint32_t view_id,
                            bool derive_depth) {
  auto fail = [&](const char* msg) {
    throw Status{Error::kInvalidArgument, msg, "validate", view_id};
  };
  int channels = im.format == PixelFormat::kGray8
                     ? 1
                     : (im.format == PixelFormat::kRgb8 || im.format == PixelFormat::kBgr8 ? 3 : 0);
  if (!im.data || !channels || im.width != c.width || im.height != c.height || !c.width ||
      !c.height || uint64_t(c.width) * c.height > INT32_MAX / 4 ||
      im.stride < uint64_t(c.width) * channels)
    fail("invalid image buffer or dimensions");
  ValidateCamera(c, view_id, derive_depth);
}
void ValidateCamera(const Camera& c, uint32_t view_id, bool derive_depth) {
  auto fail = [&](const char* msg) {
    throw Status{Error::kInvalidArgument, msg, "validate", view_id};
  };
  if (!c.width || !c.height || uint64_t(c.width) * c.height > INT32_MAX / 4)
    fail("invalid camera dimensions");
  const auto& k = c.intrinsic;
  for (auto x : k)
    if (!std::isfinite(float(x))) fail("invalid K");
  if (!(float(k[0]) > 0 && float(k[4]) > 0 && std::isfinite(1.f / float(k[0])) &&
        std::isfinite(1.f / float(k[4])) && k[1] == 0 && k[3] == 0 && k[6] == 0 && k[7] == 0 &&
        k[8] == 1 &&
        ((derive_depth && c.depth_min == 0 && c.depth_max == 0) ||
         (float(c.depth_min) > 0 && float(c.depth_max) > float(c.depth_min) &&
          std::isfinite(float(c.depth_max))))))
    fail("invalid pinhole or depth interval");
  const auto& t = c.T_cw;
  for (auto x : t)
    if (!std::isfinite(float(x))) fail("non-finite T_cw");
  cv::Matx33d r(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]);
  if (cv::norm(r * r.t() - cv::Matx33d::eye()) > 1e-4 || cv::determinant(r) < 0 || t[12] != 0 ||
      t[13] != 0 || t[14] != 0 || t[15] != 1)
    fail("invalid rigid T_cw");
}
Neighbors ValidateScene(const Scene& scene, const Options& options) {
  std::unordered_map<uint32_t, int> ids;
  if (scene.views.empty()) throw Status{Error::kInvalidArgument, "empty scene", "validate"};
  for (const auto& v : scene.views) {
    auto fail = [&](const char* msg) {
      throw Status{Error::kInvalidArgument, msg, "validate", v.view_id};
    };
    if (!ids.emplace(v.view_id, ids.size()).second) fail("duplicate ID");
    ValidateCameraAndImage(v.camera, v.image, v.view_id);
    if (v.prior.depth || v.prior.normal || v.prior.confidence || v.prior.edge) {
      if (v.prior.width != v.image.width || v.prior.height != v.image.height)
        fail("prior dimensions must match image dimensions");
    }
    if (v.source_view_ids.size() > 32 ||
        int(v.source_view_ids.size()) < options.min_consistent_views)
      fail("source count outside fusion minimum or kernel limit");
  }
  Neighbors refs;
  for (auto& v : scene.views) {
    auto& src = refs.emplace_back();
    std::set<uint32_t> seen;
    for (auto id : v.source_view_ids) {
      if (id == v.view_id || !seen.insert(id).second || !ids.count(id))
        throw Status{Error::kInvalidArgument, "self, duplicate or missing neighbor", "validate",
                     v.view_id};
      src.push_back(ids.at(id));
    }
  }
  return refs;
}

PassDependencies::PassDependencies(const Neighbors& refs, bool ordered)
    : pending(refs.size()), next(refs.size()) {
  if (ordered)
    for (int i = 0; i < int(refs.size()); i++)
      for (auto j : refs[i])
        if (j < i) {
          pending[i]++;
          next[j].push_back(i);
        }
}

Camera ScaleCamera(Camera c, int edge) {
  const auto native_edge = std::max(c.width, c.height);
  if (edge == 0 || edge >= int(native_edge)) return c;
  const double s = double(edge) / native_edge;
  auto resize = [&](uint32_t& n, int f, int center) {
    int out = std::max(1, int(std::round(n * s)));
    double ratio = double(out) / n;
    c.intrinsic[f] *= ratio;
    c.intrinsic[center] = (c.intrinsic[center] + .5) * ratio - .5;
    n = out;
  };
  resize(c.width, 0, 2);
  resize(c.height, 4, 5);
  return c;
}
Lens ToLens(const Camera& c) {
  Lens l{};
  std::copy(c.intrinsic.begin(), c.intrinsic.end(), l.K);
  for (int j = 0; j < 3; ++j) {
    std::copy_n(&c.T_cw[j * 4], 3, l.R + j * 3);
    l.t[j] = c.T_cw[j * 4 + 3];
  }
  l.width = c.width;
  l.height = c.height;
  l.depth_min = c.depth_min;
  l.depth_max = c.depth_max;
  return l;
}

// A generation owns its backing until every consumer of its last view is done.
DepthMapStore::DepthMapStore(const std::vector<Frame>& frames, const std::string& scratch,
                             Statistics& stats) {
  size_t bytes = 0;
  for (auto& v : frames) bytes += 24 * v.gray.total();
  if (scratch.empty()) {
    resident_bytes = bytes;
    backing = std::shared_ptr<void>(cv::fastMalloc(bytes), cv::fastFree);
  } else {
    std::string path = scratch + "/acmmp-XXXXXX";
    int fd = mkstemp(path.data());
    if (fd < 0) throw Status{Error::kIo, "cannot create spill file", "store"};
    if (unlink(path.c_str()) != 0) {
      close(fd);
      throw Status{Error::kIo, "cannot unlink spill file", "store"};
    }
    void* ptr = MAP_FAILED;
    if (posix_fallocate(fd, 0, bytes) == 0)
      ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) throw Status{Error::kResource, "depth store allocation failed", "store"};
    stats.scratch_bytes += bytes;
    backing = std::shared_ptr<void>(ptr, [bytes](void* p) { munmap(p, bytes); });
  }
  float* p = static_cast<float*>(backing.get());
  for (auto& v : frames) {
    auto n = v.gray.total();
    auto s = v.gray.size();
    data.push_back(
        {cv::Mat(s, CV_32FC4, p), cv::Mat(s, CV_32F, p + 4 * n), cv::Mat(s, CV_32F, p + 5 * n)});
    p += 6 * n;
  }
}
}  // namespace acmmp::detail
