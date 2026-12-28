#include "acmmp/view_selection.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <queue>
#include <unordered_map>

#include "core/reconstruction_internal.h"

namespace acmmp {
namespace {
using detail::ThreadPool;
using Vec = cv::Vec3d;
using Mask = std::vector<uint8_t>;
constexpr double kDegrees = 180 / CV_PI;

[[noreturn]] void Reject(const std::string& message, int64_t id = -1) {
  throw Status{Error::kInvalidArgument, message, "selection", id};
}

void ValidateSelectionOptions(const SelectionOptions& o) {
  const auto cells = int64_t(o.grid_cols) * o.grid_rows;
  if ((o.mode != SelectionMode::kAll && o.mode != SelectionMode::kFixed &&
       o.mode != SelectionMode::kAuto) ||
      (o.scoring_mode != PairScoring::kCombined &&
       o.scoring_mode != PairScoring::kValidSharedPoints) ||
      o.cpu_threads < 0 || o.max_reference_views < 0 ||
      (o.mode == SelectionMode::kFixed && !o.max_reference_views) ||
      !(o.target_supported_track_ratio > 0 && o.target_supported_track_ratio <= 1) ||
      o.min_valid_points < 1 || !(o.max_reprojection_error_px > 0) || o.grid_cols < 1 ||
      o.grid_rows < 1 || cells > INT32_MAX || o.min_occupied_cells < 1 ||
      o.min_occupied_cells > cells || o.min_shared_cells < 1 || o.min_shared_cells > cells ||
      o.min_shared_points < 1 || o.min_source_views < 2 ||
      o.max_source_views < o.min_source_views || o.max_source_views > 8 ||
      !(o.min_pair_score >= 0) ||
      !(o.min_triangulation_angle_p75_deg >= 0 &&
        o.min_triangulation_angle_p75_deg < o.preferred_angle_min_deg &&
        o.preferred_angle_min_deg <= o.preferred_angle_max_deg &&
        o.preferred_angle_max_deg < o.max_weighted_angle_deg && o.max_weighted_angle_deg <= 180) ||
      !(o.first_support_weight > 0 && o.second_support_weight > 0 &&
        o.redundant_support_weight >= 0 && o.coverage_gain_weight >= 0 &&
        o.coverage_gain_weight <= 1) ||
      !std::isfinite(
          o.min_pair_score + o.max_reprojection_error_px +
          (o.first_support_weight + o.second_support_weight + o.redundant_support_weight) *
              INT32_MAX))
    Reject("invalid frame or pair selection options");
}

double Quantile(const std::vector<double>& sorted, double q) {
  double f = (sorted.size() - 1) * q;
  size_t i = size_t(f);
  return sorted[i] + (f - i) * (sorted[size_t(std::ceil(f))] - sorted[i]);
}

// Match slots refer to a view's compact, unique, valid observations.
struct Hit {
  int point, cell;
};
struct Edge {
  int other;
  double score;
  std::vector<int> slots;
};
struct Node {
  View view;
  Vec center, axis;
  cv::Matx33d rotation;
  std::vector<Hit> hits;
  std::vector<Vec> probes;
  std::vector<Edge> edges;
  double median_depth = 0;
  cv::Point2d Project(Vec x) const {
    auto& k = view.camera.intrinsic;
    return {x[0] / x[2] * k[0] + k[2], x[1] / x[2] * k[4] + k[5]};
  }
};

void ImageStats(const ImageView& im, ViewDecision& d) {
  cv::Mat gray, img(im.height, im.width, im.format == PixelFormat::kGray8 ? CV_8U : CV_8UC3,
                    const_cast<uint8_t*>(im.data), im.stride);
  if (im.format == PixelFormat::kGray8)
    gray = img;
  else
    cv::cvtColor(img, gray,
                 im.format == PixelFormat::kRgb8 ? cv::COLOR_RGB2GRAY : cv::COLOR_BGR2GRAY);
  double scale = 900. / std::max(im.width, im.height);
  if (scale < 1) {
    cv::Mat resized;
    cv::resize(gray, resized,
               {std::max(1, cvRound(gray.cols * scale)), std::max(1, cvRound(gray.rows * scale))},
               0, 0, cv::INTER_AREA);
    gray = resized;
  }
  cv::Scalar mean, sd;
  cv::meanStdDev(gray, mean, sd);
  const double clipped =
      double(cv::countNonZero(gray <= 5) + cv::countNonZero(gray >= 250)) / gray.total();
  d.exposure = std::max(0., 1. - clipped / .45) * std::min(1., sd[0] / 15.);
  cv::Mat blurred, gradient;
  cv::GaussianBlur(gray, blurred, {3, 3}, .65);
  cv::Laplacian(blurred, gradient, CV_32F, 3);
  double lap = gradient.dot(gradient);
  cv::Sobel(blurred, gradient, CV_32F, 1, 0);
  double grad = gradient.dot(gradient);
  cv::Sobel(blurred, gradient, CV_32F, 0, 1);
  d.sharpness = lap / (grad + gradient.dot(gradient) + gray.total());
}

void PrepareNode(const RegisteredView& v, const SelectionOptions& o,
                 const std::vector<std::pair<int, const Observation*>>& obs,
                 const std::vector<Vec>& xyz, Node& n, ViewDecision& d) {
  detail::ValidateCameraAndImage(v.camera, v.image, v.view_id, true);
  n.view = {v.view_id, v.camera, v.image, {}};
  d.view_id = v.view_id;
  auto& c = n.view.camera;
  auto& t = c.T_cw;
  Vec offset{t[3], t[7], t[11]};
  n.rotation = {t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]};
  n.center = n.rotation.t() * (-offset);
  n.axis = {t[8], t[9], t[10]};
  std::vector<double> depths;
  for (auto [id, ob] : obs) {
    Vec x = n.rotation * xyz[id] + offset;
    if (!(x[2] > 0)) continue;
    auto uv = n.Project(x);
    if (!(uv.x >= 0 && uv.y >= 0 && uv.x < c.width && uv.y < c.height &&
          std::hypot(uv.x - ob->u, uv.y - ob->v) <= o.max_reprojection_error_px))
      continue;
    int col = std::min(o.grid_cols - 1, int(uv.x / c.width * o.grid_cols));
    int row = std::min(o.grid_rows - 1, int(uv.y / c.height * o.grid_rows));
    n.hits.push_back({id, row * o.grid_cols + col});
  }
  std::sort(n.hits.begin(), n.hits.end(), [](Hit a, Hit b) { return a.point < b.point; });
  n.hits.erase(
      std::unique(n.hits.begin(), n.hits.end(), [](Hit a, Hit b) { return a.point == b.point; }),
      n.hits.end());
  std::vector<int> cells;
  for (auto h : n.hits) {
    depths.push_back(n.axis.dot(xyz[h.point]) + offset[2]);
    cells.push_back(h.cell);
  }
  std::sort(cells.begin(), cells.end());
  d.valid_points = n.hits.size();
  d.occupied_cells = std::unique(cells.begin(), cells.end()) - cells.begin();
  if (d.valid_points < o.min_valid_points)
    d.reason = "insufficient_points";
  else if (d.occupied_cells < o.min_occupied_cells)
    d.reason = "insufficient_cells";
  if (!d.reason.empty()) return;
  ImageStats(v.image, d);
  std::sort(depths.begin(), depths.end());
  n.median_depth = Quantile(depths, .5);
  if (c.depth_min == 0 && c.depth_max == 0) {
    c.depth_min = .45 * depths[size_t(depths.size() * .01)];
    c.depth_max = 1.5 * depths[size_t(depths.size() * .99)];
    if (!(float(c.depth_min) > 0 && float(c.depth_max) > float(c.depth_min) &&
          std::isfinite(float(c.depth_max))))
      Reject("derived depth range outside representable limits", v.view_id);
  }
  const auto& k = c.intrinsic;
  for (double q : {.10, .35, .65, .90}) {
    double z = Quantile(depths, q);
    for (int y = 0; y < 6; y++)
      for (int x = 0; x < 8; x++) {
        double u = (x + .5) * c.width / 8. - .5;
        double v = (y + .5) * c.height / 6. - .5;
        Vec ray{(u - k[2]) / k[0], (v - k[5]) / k[4], 1};
        n.probes.push_back(n.center + n.rotation.t() * (z * ray));
      }
  }
}

double Overlap(const Node& from, const Node& to) {
  int count = 0;
  const auto& c = to.view.camera;
  for (const auto& p : from.probes) {
    Vec x = to.rotation * (p - to.center);
    if (x[2] <= 0) continue;
    auto uv = to.Project(x);
    if (uv.x >= 0 && uv.y >= 0 && uv.x <= c.width - 1 && uv.y <= c.height - 1) ++count;
  }
  return double(count) / from.probes.size();
}

double TimeDifferenceSeconds(int64_t a, int64_t b) {
  // Subtract before conversion so nearby timestamps retain microsecond precision.
  // Unsigned subtraction also covers intervals spanning the full signed range.
  return (uint64_t(std::max(a, b)) - uint64_t(std::min(a, b))) * 1e-6;
}

double TimestampDecaySeconds(const SparseScene& in) {
  std::vector<double> delta;
  std::optional<int64_t> last;
  for (auto& v : in.views) {
    if (!v.timestamp_us) continue;
    if (last) {
      if (*v.timestamp_us < *last) return 0;
      if (*v.timestamp_us > *last) delta.push_back(TimeDifferenceSeconds(*v.timestamp_us, *last));
    }
    last = v.timestamp_us;
  }
  if (delta.empty()) return 0;
  std::sort(delta.begin(), delta.end());
  return 3 * Quantile(delta, .5);
}

struct Pair {
  PairDecision decision;
  Edge ij, ji;
};

void ScorePair(const SparseScene& in, const SelectionOptions& o, const std::vector<Vec>& xyz,
               const std::vector<Node>& nodes, int i, double tau, Pair& p) {
  const int j = p.ij.other;
  const auto& a = nodes[i];
  const auto& b = nodes[j];
  auto& d = p.decision;
  d.view_id = a.view.view_id;
  d.other_id = b.view.view_id;
  d.shared_points = p.ij.slots.size();
  d.observed_overlap = 2. * d.shared_points / (a.hits.size() + b.hits.size());
  const double axis = std::clamp(a.axis.dot(b.axis), -1., 1.);
  d.axis_deg = kDegrees * std::acos(axis);
  auto ti = in.views[i].timestamp_us, tj = in.views[j].timestamp_us;
  if (ti && tj) d.dt_s = TimeDifferenceSeconds(*ti, *tj);
  std::vector<int> left, right;
  std::vector<double> angles;
  for (int m = 0; m < d.shared_points; m++) {
    auto u = a.hits[p.ij.slots[m]], v = b.hits[p.ji.slots[m]];
    left.push_back(u.cell);
    right.push_back(v.cell);
    Vec x = xyz[u.point] - a.center, y = xyz[u.point] - b.center;
    double angle =
        kDegrees * std::acos(std::clamp(x.dot(y) / (cv::norm(x) * cv::norm(y)), -1., 1.));
    angles.push_back(angle);
    double rise = (angle - o.min_triangulation_angle_p75_deg) /
                  (o.preferred_angle_min_deg - o.min_triangulation_angle_p75_deg);
    double fall =
        (o.max_weighted_angle_deg - angle) / (o.max_weighted_angle_deg - o.preferred_angle_max_deg);
    d.angle_factor += std::clamp(std::min(rise, fall), 0., 1.);
  }
  auto distinct = [](std::vector<int>& cells) {
    std::sort(cells.begin(), cells.end());
    return std::unique(cells.begin(), cells.end()) - cells.begin();
  };
  d.cells_i = distinct(left);
  d.cells_j = distinct(right);
  d.angle_factor /= d.shared_points;
  std::sort(angles.begin(), angles.end());
  d.median_deg = Quantile(angles, .5);
  d.p75_deg = angles[size_t(.75 * d.shared_points)];
  if (d.shared_points < o.min_shared_points)
    d.reason = "insufficient_shared_points";
  else if (std::min(d.cells_i, d.cells_j) < o.min_shared_cells)
    d.reason = "insufficient_shared_cells";
  else if (d.p75_deg < o.min_triangulation_angle_p75_deg)
    d.reason = "insufficient_parallax";
  if (!d.reason.empty()) return;
  d.pose_overlap = std::sqrt(Overlap(a, b) * Overlap(b, a));
  d.score = d.shared_points;
  if (o.scoring_mode == PairScoring::kCombined) {
    const double m = .80 + .05 * (d.observed_overlap + d.pose_overlap + d.angle_factor) +
                     .03 * std::max(0., axis);
    d.score *= o.use_timestamp && d.dt_s && tau > 0 ? m + .02 * std::exp(-*d.dt_s / tau) : m / .98;
  }
  if (d.score < o.min_pair_score) d.reason = "below_pair_score";
  p.ij.score = p.ji.score = d.score;
}

std::vector<Node> BuildGraph(const SparseScene& in, const SelectionOptions& o, ThreadPool& pool,
                             SelectionReport& r) {
  int n = in.views.size();
  std::unordered_map<uint32_t, int> views;
  std::unordered_map<uint64_t, int> points;
  std::vector<Vec> xyz;
  for (int i = 0; i < n; i++)
    if (!views.emplace(in.views[i].view_id, i).second)
      Reject("duplicate view ID", in.views[i].view_id);
  for (const auto& p : in.points) {
    if (!points.emplace(p.point_id, xyz.size()).second) Reject("duplicate sparse point ID");
    xyz.emplace_back(p.xyz.data());
  }
  std::vector<std::vector<std::pair<int, const Observation*>>> rows(n);
  for (const auto& ob : in.observations) {
    auto v = views.find(ob.view_id);
    auto p = points.find(ob.point_id);
    if (v == views.end() || p == points.end())
      Reject("unknown observation view or point", ob.view_id);
    rows[v->second].emplace_back(p->second, &ob);
  }
  std::vector<Node> nodes(n);
  r.views.resize(n);
  pool.For(n, [&](int i) { PrepareNode(in.views[i], o, rows[i], xyz, nodes[i], r.views[i]); });

  std::vector<double> focus, counts;
  std::vector<std::vector<std::pair<int, int>>> tracks(xyz.size());
  for (int i = 0; i < n; i++)
    if (r.views[i].reason.empty()) {
      auto& d = r.views[i];
      focus.push_back(d.sharpness);
      counts.push_back(std::log1p(d.valid_points));
      for (int j = 0; j < d.valid_points; j++) tracks[nodes[i].hits[j].point].emplace_back(i, j);
    }
  if (counts.empty()) Reject("no view passes sparse observation thresholds");
  std::sort(focus.begin(), focus.end());
  std::sort(counts.begin(), counts.end());
  auto normalized = [](const std::vector<double>& sample, double value) {
    const double lo = Quantile(sample, .1), hi = Quantile(sample, .9);
    return hi == lo ? .5 : std::clamp((value - lo) / (hi - lo), 0., 1.);
  };
  // Each worker owns one half-row of the sparse graph. Merge rows in input order.
  std::vector<std::map<int, Pair>> pairs(n);
  const double tau = TimestampDecaySeconds(in);
  pool.For(n, [&](int i) {
    auto& d = r.views[i];
    if (!d.reason.empty()) return;
    d.quality = .5 * normalized(focus, d.sharpness) + .3 * d.exposure +
                .2 * normalized(counts, std::log1p(d.valid_points));
    for (int a = 0; a < d.valid_points; a++) {
      int key = nodes[i].hits[a].point;
      for (auto [j, b] : tracks[key])
        if (j > i) {
          auto& p = pairs[i][j];
          p.ij.slots.push_back(a);
          p.ji.slots.push_back(b);
        }
    }
    for (auto& [j, p] : pairs[i]) {
      p.ij.other = j;
      p.ji.other = i;
      ScorePair(in, o, xyz, nodes, i, tau, p);
    }
  });
  for (int i = 0; i < n; i++) {
    for (auto& [j, p] : pairs[i]) {
      if (p.decision.reason.empty()) {
        nodes[i].edges.push_back(std::move(p.ij));
        nodes[j].edges.push_back(std::move(p.ji));
      }
      r.pairs.push_back(std::move(p.decision));
    }
    std::sort(nodes[i].edges.begin(), nodes[i].edges.end(), [&](const Edge& a, const Edge& b) {
      return nodes[a.other].view.view_id < nodes[b.other].view.view_id;
    });
  }
  return nodes;
}

int Components(const std::vector<Node>& nodes, const Mask& active, std::vector<int>& labels) {
  int count = 0;
  labels.assign(active.size(), -1);
  for (int i = 0; i < int(nodes.size()); i++) {
    if (!active[i] || labels[i] >= 0) continue;
    std::queue<int> q;
    q.push(i);
    labels[i] = count++;
    while (!q.empty()) {
      int v = q.front();
      q.pop();
      for (auto& edge : nodes[v].edges)
        if (active[edge.other] && labels[edge.other] < 0) {
          labels[edge.other] = labels[v];
          q.push(edge.other);
        }
    }
  }
  return count;
}

Mask FindEligibleViews(const std::vector<Node>& nodes, const SelectionOptions& o,
                       SelectionReport& r) {
  Mask active(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) active[i] = r.views[i].reason.empty();
  // Remove unsupported vertices to a fixed point. A removed view cannot be a source.
  bool changed;
  do {
    changed = false;
    for (size_t i = 0; i < nodes.size(); ++i)
      if (active[i]) {
        int degree = 0;
        for (auto& e : nodes[i].edges) degree += active[e.other];
        r.views[i].eligible_neighbors = degree;
        if (degree < o.min_source_views) {
          r.views[i].reason = "insufficient_neighbors";
          active[i] = false;
          changed = true;
        }
      }
  } while (changed);
  r.eligible_views = std::count(active.begin(), active.end(), 1);
  std::vector<int> labels;
  r.components = Components(nodes, active, labels);
  for (size_t i = 0; i < nodes.size(); ++i) r.views[i].component = labels[i];
  if (!r.components) Reject("no view has sufficient eligible source views");
  if (r.components != 1) {
    int i = std::find(labels.begin(), labels.end(), 1) - labels.begin();
    Reject("eligible view graph disconnected into " + std::to_string(r.components) + " components",
           r.views[i].view_id);
  }
  if (o.mode == SelectionMode::kFixed && o.max_reference_views > r.eligible_views)
    Reject("requested fixed budget exceeds eligible view count");
  return active;
}

struct Choice {
  const Edge* edge;
  SourceDecision decision;
};
using Picks = std::vector<std::vector<Choice>>;

void SelectSources(const std::vector<Node>& nodes, int i, const Mask& active,
                   const SelectionOptions& o, std::vector<Choice>& picks, int bridge = -1) {
  const Node& v = nodes[i];
  std::vector<Choice> options;
  for (auto& e : v.edges)
    if (active[e.other]) {
      Choice choice{&e, {}};
      choice.decision.view_id = v.view.view_id;
      choice.decision.source_id = nodes[e.other].view.view_id;
      choice.decision.base_score = e.score;
      options.push_back(choice);
    }
  std::vector<int> hits(v.hits.size());
  int limit = std::min(o.max_source_views, int(options.size()));
  for (int round = 1; round <= limit; round++) {
    double best_gain = 1;
    for (auto& item : options) {
      auto& d = item.decision;
      d.first = d.second = d.redundant = 0;
      for (int k : item.edge->slots) {
        if (hits[k] == 0)
          d.first++;
        else if (hits[k] == 1)
          d.second++;
        else
          d.redundant++;
      }
      d.gain = d.first * o.first_support_weight + d.second * o.second_support_weight +
               d.redundant * o.redundant_support_weight;
      best_gain = std::max(best_gain, d.gain);
    }
    Choice* best = nullptr;
    double w = o.complementary_selection ? o.coverage_gain_weight : 0;
    for (auto& item : options) {
      auto& d = item.decision;
      if (d.round) continue;
      d.score = d.base_score * (1 - w + w * d.gain / best_gain);
      if (bridge >= 0 && round == limit && item.edge->other != bridge) continue;
      if (!best || d.score > best->decision.score) best = &item;
    }
    best->decision.round = round;
    best->decision.bridge = round == limit && bridge >= 0;
    picks.push_back(*best);
    for (int k : best->edge->slots) hits[k]++;
  }
}

// Selected arcs may form separate clusters. Build a spanning tree preferring existing
// arcs, then reserve at most one child-to-parent slot in each row. Never add weak edges.
void ConnectSourceGraph(const std::vector<Node>& nodes, const Mask& active,
                        const SelectionOptions& o, Picks& picks) {
  int n = nodes.size();
  std::vector<int> parent(n);
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&](int i) {
    while (parent[i] != i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  std::vector<std::vector<int>> tree(n);
  int components = std::count(active.begin(), active.end(), 1);
  auto link = [&](int i, int j) {
    int a = root(i), b = root(j);
    if (a == b) return;
    parent[a] = b;
    --components;
    tree[i].push_back(j);
    tree[j].push_back(i);
  };
  for (int i = 0; i < n; i++)
    for (auto& x : picks[i]) link(i, x.edge->other);
  if (components == 1) return;
  std::vector<std::pair<int, const Edge*>> bridges;
  for (int i = 0; i < n; i++)
    if (active[i])
      for (auto& e : nodes[i].edges)
        if (e.other > i && active[e.other] && root(i) != root(e.other)) bridges.emplace_back(i, &e);
  std::stable_sort(bridges.begin(), bridges.end(),
                   [](auto a, auto b) { return a.second->score > b.second->score; });
  for (auto [i, e] : bridges) link(i, e->other);
  if (components != 1) Reject("no eligible connection across selected components");
  auto has = [&](int i, int j) {
    return std::any_of(picks[i].begin(), picks[i].end(),
                       [&](const auto& x) { return x.edge->other == j; });
  };
  std::queue<std::pair<int, int>> q;
  q.emplace(std::find(active.begin(), active.end(), 1) - active.begin(), -1);
  while (!q.empty()) {
    auto [i, previous] = q.front();
    q.pop();
    for (int j : tree[i])
      if (j != previous) {
        if (!has(i, j) && !has(j, i)) {
          picks[j].clear();
          SelectSources(nodes, j, active, o, picks[j], i);
        }
        q.emplace(j, i);
      }
  }
}

struct Subset {
  Picks picks;
  Mask supported;
  int count = 0;
};

Subset EvaluateSubset(const std::vector<Node>& nodes, const Mask& active, const SelectionOptions& o,
                      int points, ThreadPool& pool) {
  Subset s{Picks(nodes.size()), Mask(points)};
  pool.For(nodes.size(), [&](int i) {
    if (active[i]) SelectSources(nodes, i, active, o, s.picks[i]);
  });
  ConnectSourceGraph(nodes, active, o, s.picks);
  for (size_t i = 0; i < nodes.size(); i++)
    if (active[i]) {
      Mask hits(nodes[i].hits.size());
      for (auto& x : s.picks[i])
        for (int slot : x.edge->slots) {
          int key = nodes[i].hits[slot].point;
          if (++hits[slot] == 2 && !s.supported[key]) {
            s.supported[key] = 1;
            s.count++;
          }
        }
    }
  return s;
}

// Rank views by new observations of distinct scene points. Downweight crowded image
// cells and near-duplicate camera centers so the budget covers the full trajectory.
std::vector<int> RankReferenceViews(const std::vector<Node>& nodes, const Mask& active,
                                    const SelectionReport& r, int points) {
  std::vector<int> lengths(points), seen(points);
  std::vector<double> density(points);
  for (size_t i = 0; i < nodes.size(); i++)
    if (active[i]) {
      std::map<int, int> cells;
      for (auto h : nodes[i].hits) ++cells[h.cell];
      for (auto h : nodes[i].hits) {
        ++lengths[h.point];
        density[h.point] += 1 / std::sqrt(cells[h.cell]);
      }
    }
  for (int j = 0; j < points; j++) density[j] = lengths[j] < 3 ? 0 : density[j] / lengths[j];
  Mask used(nodes.size());
  std::vector<double> novelty(nodes.size(), 1);
  std::vector<int> order;
  constexpr double reward[] = {1, .91, .74, .20, .10, .06, 0};
  while (int(order.size()) < r.eligible_views) {
    int best = -1;
    double high = -1;
    for (int i = 0; i < int(nodes.size()); i++)
      if (active[i] && !used[i]) {
        double gain = 0;
        for (auto h : nodes[i].hits) gain += density[h.point] * reward[std::min(seen[h.point], 6)];
        gain = (gain + 1e-9) * novelty[i] * (.68 + .32 * r.views[i].quality);
        if (gain > high || (gain == high && nodes[i].view.view_id < nodes[best].view.view_id)) {
          high = gain;
          best = i;
        }
      }
    used[best] = true;
    order.push_back(best);
    auto& b = nodes[best];
    for (auto h : b.hits) ++seen[h.point];
    for (size_t i = 0; i < nodes.size(); i++)
      if (active[i] && !used[i]) {
        auto& a = nodes[i];
        double separation =
            cv::norm(a.center - b.center) / std::min(a.median_depth, b.median_depth);
        double near =
            std::max(0., 1 - separation / .07) * std::max(0., 1 - cv::norm(a.axis - b.axis) / .35);
        novelty[i] = std::min(novelty[i], 1 - .78 * near);
      }
  }
  return order;
}

// At the minimum degree, removing one view forces its minimum-degree neighbors
// out too. Try these groups only when no single removal preserves the graph.
std::vector<int> FindRemovalGroup(const std::vector<Node>& nodes, const std::vector<int>& order,
                                  const std::vector<int>& degree, int min_degree, int limit,
                                  Mask& kept) {
  Mask tried(nodes.size());
  std::vector<int> labels;
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const int start = *it;
    if (!kept[start] || tried[start] || degree[start] != min_degree) continue;
    auto remaining = degree;
    std::vector<int> group{start};
    kept[start] = false;
    for (size_t i = 0; i < group.size(); ++i)
      for (const auto& edge : nodes[group[i]].edges) {
        int j = edge.other;
        if (kept[j] && --remaining[j] < min_degree) {
          group.push_back(j);
          kept[j] = false;
        }
      }
    if (int(group.size()) <= limit && Components(nodes, kept, labels) == 1) return group;
    for (int j : group) kept[j] = tried[j] = true;
  }
  return {};
}

// Reverse the global ranking, removing low-gain views only while preserving
// connectivity and minimum degree. All resulting budgets have a valid view graph.
std::vector<std::vector<int>> PlanViewRemovals(const std::vector<Node>& nodes, const Mask& active,
                                               const SelectionOptions& o, const SelectionReport& r,
                                               int points) {
  auto order = RankReferenceViews(nodes, active, r, points);
  Mask kept = active;
  std::vector<int> degree, labels;
  std::vector<std::vector<int>> removed;
  for (auto& d : r.views) degree.push_back(d.eligible_neighbors);
  int goal = o.mode == SelectionMode::kFixed ? o.max_reference_views : o.min_source_views + 1;
  int count = r.eligible_views;
  while (count > goal) {
    std::vector<int> group;
    for (auto it = order.rbegin(); it != order.rend(); ++it)
      if (kept[*it]) {
        auto& edges = nodes[*it].edges;
        if (std::any_of(edges.begin(), edges.end(), [&](auto& e) {
              return kept[e.other] && degree[e.other] <= o.min_source_views;
            }))
          continue;
        kept[*it] = false;
        if (Components(nodes, kept, labels) == 1) {
          group.push_back(*it);
          break;
        }
        kept[*it] = true;
      }
    if (group.empty() && count - goal > 1)
      group = FindRemovalGroup(nodes, order, degree, o.min_source_views, count - goal, kept);
    if (group.empty()) break;
    count -= int(group.size());
    for (int i : group)
      for (const auto& e : nodes[i].edges) --degree[e.other];
    removed.push_back(std::move(group));
  }
  return removed;
}

Subset ApplyReferenceBudget(const std::vector<Node>& nodes, Mask& active, const SelectionOptions& o,
                            SelectionReport& r, int points, ThreadPool& pool) {
  auto full = EvaluateSubset(nodes, active, o, points, pool);
  r.full_supported_tracks = full.count;
  if (o.mode == SelectionMode::kAll) {
    r.retained_tracks = full.count;
    r.supported_track_ratio = full.count ? 1. : 0.;
    return full;
  }
  if (o.mode == SelectionMode::kAuto && !full.count)
    Reject("auto mode needs tracks supported by two selected sources");
  auto removed = PlanViewRemovals(nodes, active, o, r, points);
  int count = r.eligible_views;
  for (const auto& group : removed) {
    count -= int(group.size());
    for (int i : group) active[i] = false;
  }
  if (o.max_reference_views && count > o.max_reference_views)
    Reject("view budget cannot preserve connectivity and minimum source count");
  std::vector<int> lengths(points);
  int potential = 0;
  auto add = [&](int i) {
    for (auto h : nodes[i].hits)
      if (full.supported[h.point] && ++lengths[h.point] == 3) ++potential;
  };
  for (size_t i = 0; i < nodes.size(); ++i)
    if (active[i]) add(i);
  while (true) {
    // Restore entire groups so every intermediate graph meets the minimum degree.
    const bool at_limit =
        removed.empty() ||
        (o.max_reference_views && count + int(removed.back().size()) > o.max_reference_views);
    // Use the same ratio comparison for the upper bound and the accepted subset.
    if (o.mode == SelectionMode::kFixed || at_limit ||
        double(potential) / full.count >= o.target_supported_track_ratio) {
      auto subset = EvaluateSubset(nodes, active, o, points, pool);
      int retained = 0;
      for (int p = 0; p < points; p++) retained += full.supported[p] && subset.supported[p];
      r.retained_tracks = retained;
      r.supported_tracks = subset.count;
      r.supported_track_ratio = full.count ? double(retained) / full.count : 0;
      if (o.mode == SelectionMode::kFixed ||
          r.supported_track_ratio >= o.target_supported_track_ratio)
        return subset;
    }
    if (at_limit) Reject("supported track target not reached within reference budget");
    for (int i : removed.back()) {
      active[i] = true;
      ++count;
      add(i);
    }
    removed.pop_back();
  }
}
}  // namespace

void detail::SelectViews(const SparseScene& input, const SelectionOptions& options, Scene& output,
                         SelectionReport& report) {
  ValidateSelectionOptions(options);
  if (input.views.size() < 3 || input.views.size() >= INT32_MAX || input.points.empty() ||
      input.points.size() >= INT32_MAX || input.observations.empty())
    Reject("expected at least three views and sparse tracks with observations");
  int threads = options.cpu_threads ? options.cpu_threads : 4;
  ThreadPool pool(std::min(
      {threads, int(input.views.size()), int(std::max(1u, std::thread::hardware_concurrency()))}));
  auto nodes = BuildGraph(input, options, pool, report);
  auto active = FindEligibleViews(nodes, options, report);
  auto result = ApplyReferenceBudget(nodes, active, options, report, input.points.size(), pool);
  Scene prepared;
  for (size_t i = 0; i < nodes.size(); i++) {
    auto& d = report.views[i];
    if (!active[i]) {
      if (d.reason.empty()) d.reason = "reference_budget";
      continue;
    }
    auto& view = nodes[i].view;
    for (auto& item : result.picks[i]) {
      report.sources.push_back(item.decision);
      view.source_view_ids.push_back(item.decision.source_id);
    }
    prepared.views.push_back(std::move(view));
    d.selected = true;
  }
  report.selected_views = prepared.views.size();
  report.supported_tracks = result.count;
  output = std::move(prepared);
}

namespace {
// One observed landmark votes once per camera, even if its track has multiple
// features in the same image. Store only pairs that actually share a landmark.
struct SeedPair {
  int shared = 0;
  double score = 0;
};
struct SeedView {
  Vec center, axis;
  std::vector<int> tracks;
  std::map<int, SeedPair> pairs;
  double quality = 0;
  double nearest = std::numeric_limits<double>::infinity();
  bool selected = false;
};

double SeedMedian(std::vector<double>& values) {
  std::sort(values.begin(), values.end());
  return Quantile(values, .5);
}

double SeedPoseDistance(const SeedView& a, const SeedView& b, double scale) {
  const auto degrees = kDegrees * std::acos(std::clamp(a.axis.dot(b.axis), -1., 1.));
  return std::hypot(cv::norm(a.center - b.center) / scale, degrees / 25.);
}

std::vector<SeedView> SeedGraph(const SparseScene& scene) {
  std::vector<SeedView> views(scene.views.size());
  std::unordered_map<uint32_t, int> cameras;
  std::unordered_map<uint64_t, int> points;
  for (int i = 0; i < int(views.size()); ++i) {
    const auto& v = scene.views[i];
    if (!cameras.emplace(v.view_id, i).second) Reject("duplicate seed view", v.view_id);
    detail::ValidateCamera(v.camera, v.view_id, true);
    const auto& t = v.camera.T_cw;
    cv::Matx33d r(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]);
    views[i].center = -r.t() * Vec(t[3], t[7], t[11]);
    views[i].axis = Vec(t[8], t[9], t[10]);
  }
  std::vector<std::vector<int>> tracks(scene.points.size());
  for (int i = 0; i < int(tracks.size()); ++i)
    if (!points.emplace(scene.points[i].point_id, i).second) Reject("duplicate seed point");
  for (const auto& obs : scene.observations) {
    auto camera = cameras.find(obs.view_id);
    auto point = points.find(obs.point_id);
    if (camera == cameras.end() || point == points.end() || !std::isfinite(obs.u) ||
        !std::isfinite(obs.v))
      Reject("invalid seed track observation", obs.view_id);
    tracks[point->second].push_back(camera->second);
  }
  for (int p = 0; p < int(tracks.size()); ++p) {
    auto& ids = tracks[p];
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (ids.size() < 2) Reject("sparse track needs two distinct training views");
    const Vec xyz(scene.points[p].xyz.data());
    std::vector<Vec> rays;
    for (int i : ids) {
      Vec ray = xyz - views[i].center;
      if (!(views[i].axis.dot(ray) > 0) || !std::isfinite(cv::norm(ray)))
        Reject("invalid or behind-camera seed landmark", scene.views[i].view_id);
      views[i].tracks.push_back(p);
      ray /= cv::norm(ray);
      for (size_t k = 0; k < rays.size(); ++k) {
        int j = ids[k];
        double angle = kDegrees * std::acos(std::clamp(ray.dot(rays[k]), -1., 1.));
        double wide = std::max(0., angle - 28.) / 21.;
        double score = angle < 1.e-5 ? 0. : std::min(angle / 5., 1.) * std::exp(-wide * wide);
        auto& pair = views[i].pairs[j];
        ++pair.shared;
        pair.score += score;
        views[j].pairs[i] = pair;
      }
      rays.push_back(ray);
    }
  }
  return views;
}
}  // namespace

Scene detail::SelectSeedSubset(const SparseScene& input, int budget) {
  if (input.views.size() < 3 || input.views.size() > 65535 || input.points.empty() ||
      input.points.size() >= INT32_MAX)
    Reject("seed selection needs 3..65535 cameras and sparse tracks");
  const int n = int(input.views.size());
  if (!budget) budget = n <= 60 ? n : 56;
  if (budget < 3 || budget > n) Reject("seed keyframe count outside [3, training views]");
  auto views = SeedGraph(input);
  std::vector<double> ranges, scores;
  for (auto& v : views) {
    if (v.tracks.empty()) Reject("seed view has no tracks");
    std::vector<double> d;
    for (int p : v.tracks) d.push_back(cv::norm(v.center - Vec(input.points[p].xyz.data())));
    ranges.push_back(SeedMedian(d));
    d.clear();
    for (const auto& pair : v.pairs) d.push_back(pair.second.score);
    std::sort(d.begin(), d.end(), std::greater<double>());
    d.resize(4);
    v.quality = std::accumulate(d.begin(), d.end(), 0.);
    scores.push_back(v.quality);
  }
  const double scale = std::max(.25, SeedMedian(ranges) * .22);
  const double typical = std::max(1.e-12, SeedMedian(scores));
  int next = 0;
  double best = -1;
  for (int i = 0; i < n; ++i) {
    auto& v = views[i];
    v.quality = std::sqrt(std::clamp(v.quality / typical, .12, 2.));
    double total = 0;
    for (const auto& other : views) total += SeedPoseDistance(v, other, scale);
    double value = v.quality / (1. + total / n);
    if (value > best) {
      best = value;
      next = i;
    }
  }
  // Farthest-first pose coverage with a bonus for the second and third
  // observations of a track. Strict comparisons break ties in input order.
  std::vector<int> seen(input.points.size());
  for (int k = 0; k < budget; ++k) {
    auto& chosen = views[next];
    chosen.selected = true;
    for (int p : chosen.tracks) ++seen[p];
    if (k + 1 == budget) break;
    int last = next;
    best = -1;
    for (int i = 0; i < n; ++i) {
      auto& v = views[i];
      if (v.selected) continue;
      auto pair = v.pairs.find(last);
      double overlap =
          pair == v.pairs.end()
              ? 0.
              : pair->second.shared / std::sqrt(double(v.tracks.size()) * chosen.tracks.size());
      double pose = SeedPoseDistance(v, chosen, scale);
      v.nearest = std::min(v.nearest, .74 * std::min(pose, 4.) + .26 * (1. - overlap));
      constexpr double weight[] = {.35, 1., .9, .4, .1, 0.};
      double gain = 0;
      for (int p : v.tracks) gain += weight[std::min(5, seen[p])];
      double value =
          v.nearest * (.8 + .2 * v.quality) + .12 * gain / v.tracks.size() + .065 * v.quality;
      if (value > best) {
        next = i;
        best = value;
      }
    }
  }
  Scene output;
  for (int i = 0; i < n; ++i) {
    if (!views[i].selected) continue;
    const auto& v = input.views[i];
    std::vector<std::pair<double, int>> ranked;
    for (const auto& [j, pair] : views[i].pairs)
      if (views[j].selected && pair.score > 0) ranked.emplace_back(-pair.score, j);
    if (ranked.size() < 2) Reject("insufficient selected parallax neighbours", v.view_id);
    std::sort(ranked.begin(), ranked.end());
    auto& out = output.views.emplace_back();
    out.view_id = v.view_id;
    out.camera = v.camera;
    out.image = v.image;
    for (size_t j = 0; j < std::min<size_t>(8, ranked.size()); ++j)
      out.source_view_ids.push_back(input.views[ranked[j].second].view_id);
  }
  return output;
}
}  // namespace acmmp
