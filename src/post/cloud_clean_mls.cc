#include "post/cloud_clean_mls.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <opencv2/core.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/thread_pool.h"

namespace acmmp::post {
namespace {
namespace fs = std::filesystem;
using Vec = cv::Vec3f;

constexpr size_t kRecord = 27;
constexpr size_t kBatch = 65536;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

void CheckEndian() {
  const uint16_t one = 1;
  if (*reinterpret_cast<const unsigned char*>(&one) != 1)
    throw std::runtime_error("binary ACMMP PLY requires a little-endian host");
}

size_t ReadHeader(std::ifstream& in) {
  std::string line;
  auto next = [&]() {
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("comment ", 0) != 0 && line.rfind("obj_info ", 0) != 0) return line;
    }
    throw std::runtime_error("truncated PLY header");
  };
  if (next() != "ply" || next() != "format binary_little_endian 1.0")
    throw std::runtime_error("expected binary_little_endian PLY");
  std::istringstream row(next());
  size_t n;
  std::string element, vertex, extra;
  if (!(row >> element >> vertex >> n) || element != "element" || vertex != "vertex" ||
      (row >> extra) || n > INT32_MAX)
    throw std::runtime_error("invalid PLY vertex count");
  for (auto key : {"x", "y", "z", "nx", "ny", "nz"})
    if (next() != std::string("property float ") + key)
      throw std::runtime_error("expected ACMMP XYZ and normal properties");
  for (std::string key : {"red", "green", "blue"}) {
    auto property = next();
    if (property != "property uchar " + key && property != "property uchar " + key.substr(0, 1))
      throw std::runtime_error("expected ACMMP RGB properties");
  }
  if (next() != "end_header") throw std::runtime_error("unexpected PLY elements");
  return n;
}

struct Site {
  Vec p;
  int id;
};

float Squared(Vec v) { return v.dot(v); }

struct Bounds {
  Vec lo, hi;
  float Distance2(Vec p) const {
    Vec d;
    for (int i = 0; i < 3; ++i) d[i] = std::max(0.f, std::max(lo[i] - p[i], p[i] - hi[i]));
    return Squared(d);
  }
};

// Consecutive small leaves keep radius scans local. Splitting on the longest side
// avoids allocating a dense grid for rooms with widely varying sampling density.
class SpatialIndex {
 public:
  SpatialIndex(const std::vector<Point>& points, detail::ThreadPool& pool) {
    sites.reserve(points.size());
    for (const auto& p : points) {
      Vec xyz(p.xyz.data()), n(p.normal.data());
      if (!std::isfinite(Squared(xyz)) || !std::isfinite(Squared(n)))
        throw std::invalid_argument("non-finite PLY vertex or normal");
      sites.push_back({xyz, int(sites.size())});
    }
    if (sites.empty()) return;
    nodes_.reserve(sites.size() / 6 + 1);
    nodes_.resize(1);
    // First partition into independent contiguous ranges. Relative child offsets
    // let us splice the subtrees into one flat array in a deterministic order.
    constexpr int block = 65536;
    Build(nodes_, 0, 0, int(sites.size()), block);
    std::vector<std::vector<Node>> parts(nodes_.size());
    pool.For(int(parts.size()), [&](int i) {
      const auto& root = nodes_[i];
      if (root.start < 0) return;
      auto& part = parts[i];
      part.reserve((root.end - root.start) / 6 + 1);
      part.resize(1);
      Build(part, 0, root.start, root.end, 24);
    });
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& part = parts[i];
      if (part.size() <= 1) continue;
      nodes_[i].start = int(i) - int(nodes_.size());
      nodes_[i].end = part[0].end;
      nodes_.insert(nodes_.end(), part.begin() + 1, part.end());
    }
  }

  std::vector<Site> sites;

  // The current squared radius may shrink while the visitor collects nearest samples.
  template <bool nearest = false, class Visitor>
  void Search(Vec p, const float& radius2, const Visitor& visit, int index = 0) const {
    const auto& node = nodes_[index];
    if (node.start >= 0) {
      for (int j = node.start; j < node.end; ++j) {
        float d2 = Squared(sites[j].p - p);
        if (d2 <= radius2) {
          visit(j, d2);
          if constexpr (nearest)
            if (radius2 == 0) return;  // Eight coincident neighbors already found.
        }
      }
      return;
    }
    int near = index - node.start, far = near + 1;
    if constexpr (nearest) {
      const int axis = node.end;
      float delta = p[axis] - Split(node.box, axis);
      if (delta >= 0) std::swap(near, far);
      Search<true>(p, radius2, visit, near);
      if (delta * delta > radius2) return;
    } else if (nodes_[near].box.Distance2(p) <= radius2) {
      Search(p, radius2, visit, near);
    }
    if (nodes_[far].box.Distance2(p) <= radius2) Search<nearest>(p, radius2, visit, far);
  }

 private:
  struct Node {
    Bounds box;
    // Leaf: [start,end). Interior: negative relative child offset, split axis.
    int start, end;
  };
  std::vector<Node> nodes_;

  static float Split(const Bounds& box, int axis) {
    const float a = box.lo[axis], b = box.hi[axis];
    const float mid = a + .5f * (b - a);
    return mid > a ? mid : b;  // Adjacent floats must still separate.
  }

  void Build(std::vector<Node>& nodes, int index, int begin, int end, int limit) {
    Bounds box{sites[begin].p, sites[begin].p};
    for (int j = begin + 1; j < end; ++j) {
      for (int k = 0; k < 3; ++k) {
        box.lo[k] = std::min(box.lo[k], sites[j].p[k]);
        box.hi[k] = std::max(box.hi[k], sites[j].p[k]);
      }
    }
    Vec extent = box.hi - box.lo;
    int k = int(std::max_element(extent.val, extent.val + 3) - extent.val);
    if (end - begin <= limit || extent[k] == 0) {
      nodes[index] = {box, begin, end};
      return;
    }
    float mid = Split(box, k);
    auto cut = std::partition(sites.begin() + begin, sites.begin() + end,
                              [=](const Site& s) { return s.p[k] < mid; });
    int split = int(cut - sites.begin()), left = int(nodes.size());
    nodes[index] = {box, index - left, k};
    nodes.resize(nodes.size() + 2);
    Build(nodes, left, begin, split, limit);
    Build(nodes, left + 1, split, end, limit);
  }
};

struct Neighborhood {
  float spacing;
  float mean;
  float sixth;
  float eighth2;
};

// Exact 8-NN, excluding this index but retaining other observations at the same location.
Neighborhood Measure(const SpatialIndex& index, int i) {
  std::array<float, 8> d;
  d.fill(std::numeric_limits<float>::infinity());
  index.Search<true>(index.sites[i].p, d.back(), [&](int j, float dist) {
    if (i == j || dist >= d.back()) return;
    int k = 7;
    while (k && dist < d[k - 1]) {
      d[k] = d[k - 1];
      --k;
    }
    d[k] = dist;
  });
  const float eighth2 = d.back();
  if (!std::isfinite(eighth2))
    throw std::invalid_argument("neighbor distances outside float range");
  float sum = 0;
  for (float& r : d) {
    r = std::sqrt(r);
    sum += r;
  }
  return {.5f * (d[3] + d[4]), sum * .125f, d[5], eighth2};
}

enum class State : uint8_t { Keep, Radius, Statistical, Normal, Cluster };

// One entry per occupied voxel. Negative parent values store the number of points
// in a component (not its voxel count). Resolve hash collisions with exact keys.
class Components {
  struct Cell {
    std::array<int, 3> key;
    int parent, next;
  };
  std::vector<int> buckets_;
  std::vector<Cell> cells_;

  size_t Hash(const std::array<int, 3>& key) const {
    return ((uint32_t(key[0]) * 73856093u) ^ (uint32_t(key[1]) * 19349663u) ^
            (uint32_t(key[2]) * 83492791u)) &
           (buckets_.size() - 1);
  }
  int Find(const std::array<int, 3>& key) const {
    for (int j = buckets_[Hash(key)]; j >= 0; j = cells_[j].next)
      if (cells_[j].key == key) return j;
    return -1;
  }
  int Root(int i) {
    int j = i;
    while (cells_[j].parent >= 0) j = cells_[j].parent;
    while (i != j) {
      int next = cells_[i].parent;
      cells_[i].parent = j;
      i = next;
    }
    return j;
  }
  void Join(int i, int j) {
    i = Root(i);
    j = Root(j);
    if (i == j) return;
    if (cells_[j].parent < cells_[i].parent) std::swap(i, j);
    cells_[i].parent += cells_[j].parent;
    cells_[j].parent = i;
  }

 public:
  void Prune(const std::vector<Site>& sites, float width, int minimum, std::vector<State>& state) {
    size_t capacity = 16;
    while (capacity < sites.size() / 4) capacity *= 2;
    buckets_.assign(capacity, -1);
    cells_.reserve(sites.size() / 8);
    std::vector<int> labels(sites.size(), -1);
    const double inv = 1. / width;
    for (size_t i = 0; i < sites.size(); ++i) {
      if (state[i] != State::Keep) continue;
      std::array<int, 3> key;
      for (int k = 0; k < 3; ++k) {
        double coordinate = std::floor((double(sites[i].p[k]) - sites[0].p[k]) * inv);
        if (coordinate <= INT32_MIN || coordinate >= INT32_MAX)
          throw std::runtime_error("cloud extent too large for voxel grid");
        key[k] = int(coordinate);
      }
      int cell = Find(key);
      if (cell < 0) {
        cell = int(cells_.size());
        int& head = buckets_[Hash(key)];
        cells_.push_back({key, -1, head});
        head = cell;
      } else {
        --cells_[cell].parent;
      }
      labels[i] = cell;
    }
    // Only one half of the 26-neighborhood is needed for undirected connectivity.
    for (int i = 0; i < int(cells_.size()); ++i) {
      const auto& key = cells_[i].key;
      for (int z = -1; z <= 0; ++z)
        for (int y = -1; y <= 1; ++y)
          for (int x = -1; x <= 1; ++x) {
            if (z * 9 + y * 3 + x >= 0) continue;
            int other = Find({key[0] + x, key[1] + y, key[2] + z});
            if (other >= 0) Join(i, other);
          }
    }
    for (size_t i = 0; i < sites.size(); ++i)
      if (labels[i] >= 0 && -cells_[Root(labels[i])].parent < minimum) state[i] = State::Cluster;
  }
};

struct Projection {
  float offset = 0.f;
  bool reject = false;
};

// Support stays fixed during the short MLS solve. Offset is always relative to the
// input sample and along its original unit normal. Each pass is a Jacobi update.
Projection Project(const SpatialIndex& index, int i, float spacing, const std::vector<Vec>& normals,
                   const std::vector<State>& state, const std::vector<float>& offsets,
                   float min_cos, bool smooth) {
  const Vec p = index.sites[i].p, n = normals[i];
  if (spacing <= 0 || Squared(n) < .5f) return {};
  const float radius2 = 6.25f * spacing * spacing;
  if (!(radius2 > 0.f) || !std::isfinite(radius2) || !std::isfinite(1.f / radius2))
    throw std::invalid_argument("neighborhood radius outside float range");
  const float inv = 1.f / radius2;
  constexpr float cos20 = .93969262f;
  Vec sum{};
  float weight = 0, num = 0, den = 0;
  int count = 0, compatible = 0;
  index.Search(p, radius2, [&](int j, float d2) {
    if (i == j || state[j] != State::Keep) return;
    const Vec nj = normals[j];
    if (Squared(nj) < .5f) return;
    const float w = 1.f - .8f * d2 * inv;
    ++count;
    weight += w;
    sum += nj * w;
    const float alignment = n.dot(nj);
    if (!smooth || alignment <= cos20) return;
    // Minimize sum w_j (n_j . (p_i + t n_i - p_j))^2 with a bilateral
    // weight in signed height and angular distance. Do not bridge parallel skins.
    float h = nj.dot(index.sites[j].p - p) + offsets[j];
    float delta = h - alignment * offsets[i];
    float range = 1.f - delta * delta * (2.f * inv);
    if (range <= 0) return;
    float ww = w * (alignment - cos20) * range;
    num += ww * h * alignment;
    den += ww * alignment * alignment;
    ++compatible;
  });
  if (count < 5) return {offsets[i], false};
  float length = std::sqrt(Squared(sum));
  float coherence = length / weight;
  if (coherence > .975f && sum.dot(n) < min_cos * length) return {offsets[i], true};
  if (!smooth || compatible < 6 || compatible < count - compatible || den <= 0)
    return {offsets[i], false};
  // Include dissimilar neighbors in the dispersion test, even though they have
  // no weight in the plane fit. This freezes the crease between orthogonal walls.
  float gain = .9f * std::clamp((coherence - .93f) / .07f, 0.f, 1.f);
  return {offsets[i] + gain * (num / den - offsets[i]), false};
}

template <class F>
void ParallelFor(detail::ThreadPool& pool, int n, F f) {
  constexpr int block = 1024;
  pool.For(1 + (n - 1) / block, [&](int b) {
    int start = b * block;
    for (int i = start; i < start + std::min(n - start, block); ++i) f(i);
  });
}

float FilterSpacing(const SpatialIndex& index, const std::vector<Neighborhood>& local, float sigma,
                    std::vector<State>& state, CloudCleanStats& stats) {
  std::vector<float> medians;
  medians.reserve(local.size());
  double sum = 0, sum2 = 0;
  for (const auto& s : local) {
    if (s.spacing > 0) medians.push_back(s.spacing);
    sum += s.mean;
    sum2 += double(s.mean) * s.mean;
  }
  if (medians.empty()) return 0;
  auto mid = medians.begin() + medians.size() / 2;
  std::nth_element(medians.begin(), mid, medians.end());
  stats.median_spacing = *mid;
  auto p99 = medians.begin() + medians.size() * 99 / 100;
  std::nth_element(mid, p99, medians.end());
  double mean = sum / local.size();
  double sd = std::sqrt(std::max(0., sum2 / local.size() - mean * mean));
  // On a regular grid an entire straight boundary can exceed mean + 3 sigma.
  // Also check its neighbors' sampling density before declaring it isolated.
  const float threshold = std::max(1.8f * stats.median_spacing, float(mean + sigma * sd));
  for (size_t i = 0; i < local.size(); ++i) {
    const auto& s = local[i];
    if (s.sixth > 2.5f * s.spacing) {
      state[i] = State::Radius;
      continue;
    }
    if (s.mean <= threshold) continue;
    std::array<float, 8> nearby{};
    size_t count = 0;
    index.Search(index.sites[i].p, s.eighth2, [&](int j, float) {
      if (size_t(j) != i && count < nearby.size()) nearby[count++] = local[j].spacing;
    });
    std::sort(nearby.begin(), nearby.end());
    const float scale = .5f * (nearby[3] + nearby[4]);
    if (s.sixth > 2.5f * scale)
      state[i] = State::Radius;
    else if (s.mean > 1.5f * scale)
      state[i] = State::Statistical;
  }
  // The upper quantile keeps sparse yet connected surfaces in the same component.
  return 4.f * *p99;
}
}  // namespace

std::vector<Point> ReadCloud(const fs::path& path) {
  CheckEndian();
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  size_t n = ReadHeader(in);
  if (in.tellg() < 0 || uint64_t(in.tellg()) + kRecord * n != fs::file_size(path))
    throw std::runtime_error("invalid PLY payload length: " + path.string());
  std::vector<Point> points(n);
  std::vector<char> bytes(kBatch * kRecord);
  for (size_t start = 0; start < n; start += kBatch) {
    size_t count = std::min(kBatch, n - start);
    if (!in.read(bytes.data(), std::streamsize(count * kRecord)))
      throw std::runtime_error("truncated PLY: " + path.string());
    for (size_t j = 0; j < count; ++j) {
      const char* data = bytes.data() + kRecord * j;
      auto& p = points[start + j];
      std::memcpy(p.xyz.data(), data, 12);
      std::memcpy(p.normal.data(), data + 12, 12);
      std::memcpy(p.rgb.data(), data + 24, 3);
    }
  }
  return points;
}

void WriteCloud(const fs::path& path, const std::vector<Point>& points) {
  CheckEndian();
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  // Exclusive creation closes the race between a path check and a truncating open.
  std::unique_ptr<std::FILE, decltype(&std::fclose)> out(std::fopen(path.c_str(), "wbx"),
                                                        &std::fclose);
  if (!out) throw std::runtime_error("cannot create new PLY: " + path.string());
  if (std::fprintf(out.get(),
                   "ply\nformat binary_little_endian 1.0\nelement vertex %zu\n"
                   "property float x\nproperty float y\nproperty float z\nproperty float nx\n"
                   "property float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\n"
                   "property uchar blue\nend_header\n",
                   points.size()) < 0)
    throw std::runtime_error("cannot write PLY header: " + path.string());
  std::vector<char> bytes(kBatch * kRecord);
  for (size_t start = 0; start < points.size(); start += kBatch) {
    size_t count = std::min(kBatch, points.size() - start);
    for (size_t j = 0; j < count; ++j) {
      char* data = bytes.data() + kRecord * j;
      const auto& p = points[start + j];
      std::memcpy(data, p.xyz.data(), 12);
      std::memcpy(data + 12, p.normal.data(), 12);
      std::memcpy(data + 24, p.rgb.data(), 3);
    }
    if (std::fwrite(bytes.data(), kRecord, count, out.get()) != count)
      throw std::runtime_error("cannot write PLY vertices: " + path.string());
  }
  if (std::fclose(out.release())) throw std::runtime_error("cannot close PLY: " + path.string());
}

CloudCleanStats CleanCloud(std::vector<Point>& points, const CloudCleanOptions& o) {
  if (o.threads < 1 || o.mls_iters < 0 || o.mls_iters > 2 || o.min_cluster < 0 ||
      !(o.sor_sigma > 0 && std::isfinite(o.sor_sigma)) ||
      !(o.normal_angle > 0 && o.normal_angle <= 180) || points.size() > INT32_MAX)
    throw std::invalid_argument("invalid cloud cleaning options or point count");
  CloudCleanStats stats;
  stats.input = points.size();
  const int n = int(points.size());
  detail::ThreadPool pool(std::min(o.threads, n));
  SpatialIndex index(points, pool);
  if (n < o.min_cluster || n <= 8) {
    if (n < o.min_cluster) points.clear();
    stats.output = points.size();
    stats.removed_cluster = stats.input - stats.output;
    return stats;
  }

  std::vector<Vec> normals(n);
  std::vector<Neighborhood> local(n);
  ParallelFor(pool, n, [&](int i) {
    Vec normal(points[index.sites[i].id].normal.data());
    if (Squared(normal) > 1.e-12f) normals[i] = normal * (1.f / std::sqrt(Squared(normal)));
    local[i] = Measure(index, i);
  });
  std::vector<State> state(n, State::Keep);
  float cell_width = FilterSpacing(index, local, o.sor_sigma, state, stats);

  std::vector<float> offsets(n), next(n);
  const float min_cos = std::cos(o.normal_angle * float(CV_PI / 180));
  for (int pass = 0; pass < std::max(1, o.mls_iters); ++pass) {
    auto filtered = state;
    ParallelFor(pool, n, [&](int i) {
      if (state[i] != State::Keep) return;
      auto result =
          Project(index, i, local[i].spacing, normals, state, offsets, min_cos, o.mls_iters > 0);
      if (pass == 0 && result.reject) filtered[i] = State::Normal;
      next[i] = result.offset;
    });
    state.swap(filtered);
    offsets.swap(next);
  }
  if (o.min_cluster > 1 && cell_width > 0)
    Components().Prune(index.sites, cell_width, o.min_cluster, state);

  std::vector<uint8_t> keep(n);
  for (int i = 0; i < n; ++i) {
    auto& site = index.sites[i];
    switch (state[i]) {
      case State::Keep: {
        keep[site.id] = 1;
        if (offsets[i] != 0) {
          ++stats.moved;
          Vec p = site.p + normals[i] * offsets[i];
          std::copy_n(p.val, 3, points[site.id].xyz.data());
        }
        break;
      }
      case State::Radius:
        ++stats.removed_radius;
        break;
      case State::Statistical:
        ++stats.removed_statistical;
        break;
      case State::Normal:
        ++stats.removed_normal;
        break;
      case State::Cluster:
        ++stats.removed_cluster;
        break;
    }
  }
  for (int i = 0; i < n; ++i)
    if (keep[i]) points[stats.output++] = points[i];
  points.resize(stats.output);
  return stats;
}
}  // namespace acmmp::post
