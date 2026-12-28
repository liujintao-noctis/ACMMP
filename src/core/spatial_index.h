#pragma once

#include <algorithm>
#include <cmath>
#include <opencv2/core.hpp>
#include <vector>

#include "acmmp/acmmp_types.h"
#include "runtime/thread_pool.h"

namespace acmmp::spatial {
using Vec = cv::Vec3f;
struct Site {
  Vec p;
  int id;
};

inline float Squared(Vec v) { return v.dot(v); }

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
            if (radius2 == 0) return;  // Only coincident neighbours remain.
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

}  // namespace acmmp::spatial
