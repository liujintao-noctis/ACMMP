#include "core/seed_cloud.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <opencv2/imgproc.hpp>

#include "core/spatial_index.h"

namespace acmmp::seed {
namespace {
using Vec = cv::Vec3f;
using detail::ThreadPool;
using spatial::SpatialIndex;

Vec Unit(Vec v) {
  const float norm2 = v.dot(v);
  return norm2 > 1.e-12f && std::isfinite(norm2) ? v / std::sqrt(norm2) : Vec{};
}

std::array<float, 3> Coords(Vec v) { return {v[0], v[1], v[2]}; }

// A block owns whole support bytes, so no two workers ever set bits in the same byte.
template <class F>
void Blocks(ThreadPool& pool, size_t n, F fn) {
  constexpr size_t block = 512;
  pool.For(int((n + block - 1) / block), [&](int k) {
    size_t first = k * block;
    fn(first, std::min(first + block, n));
  });
}

struct Projection {
  detail::Lens lens;
  Vec center;
  cv::Mat depth, normals, bgr, smooth;

  explicit Projection(const SeedMap& m)
      : lens(detail::ToLens(m.camera)), depth(m.depth), normals(m.normals), bgr(m.bgr) {
    if (depth.empty() || depth.type() != CV_32FC1 ||
        (normals.type() != CV_32FC3 && normals.type() != CV_32FC4) || bgr.type() != CV_8UC3 ||
        depth.size() != cv::Size(lens.width, lens.height) || depth.size() != normals.size() ||
        depth.size() != bgr.size())
      throw std::invalid_argument("misaligned seed maps");
    center = -cv::Matx33f(lens.R).t() * Vec(lens.t);
    cv::Mat valid = (depth > .15f) & (depth < 100.f), filtered, lo, hi;
    depth.copyTo(filtered, valid);
    cv::erode(filtered, lo, cv::Mat());
    cv::dilate(filtered, hi, cv::Mat());
    smooth = valid & ((hi - lo) < (.02f * filtered + .005f));
  }
};

struct Votes {
  int support = 0, conflicts = 0;
  bool covered = false;
  bool Reliable(int minimum) const {
    return support >= minimum && conflicts <= std::max(2, support);
  }
};

Votes Measure(const std::vector<Projection>& views, const Point& point,
              std::vector<cv::Vec3b>* colors = nullptr, uint8_t* bits = nullptr, size_t stride = 0,
              size_t index = 0) {
  Votes votes;
  Vec p(point.xyz.data()), normal(point.normal.data());
  for (size_t v = 0; v < views.size(); ++v) {
    const auto& m = views[v];
    const auto& c = m.lens;
    auto axis = [&](int j) { return Vec(c.R + j * 3).dot(p) + c.t[j]; };
    float z = axis(2);
    if (!(z > .15f && z < 100)) continue;
    float u = axis(0) * c.K[0] / z + c.K[2], w = axis(1) * c.K[4] / z + c.K[5];
    if (!(u >= .5f && w >= .5f && u < c.width - 1.5f && w < c.height - 1.5f)) continue;
    int x = int(std::floor(u + .5f)), y = int(std::floor(w + .5f));
    float depth = m.depth.at<float>(y, x);
    if (!(depth > .15f && depth < 100.f)) continue;
    votes.conflicts += z < depth - (.025f * depth + .01f);
    if (std::abs(depth - z) > .01f * depth + .002f) continue;
    votes.covered = true;
    if (!m.smooth.at<uint8_t>(y, x)) continue;
    Vec d = m.center - p;
    // Up to 78 degrees incidence and 30 degrees normal separation.
    if (std::abs(normal.dot(d)) < .20791169f * std::sqrt(d.dot(d))) continue;
    Vec measured(m.normals.ptr<float>(y) + x * m.normals.channels());
    float alignment = normal.dot(measured);
    if (!(alignment >= .8660254f && std::isfinite(alignment))) continue;
    ++votes.support;
    if (colors) {
      colors->push_back(m.bgr.at<cv::Vec3b>(y, x));
      bits[v * stride + index / 8] |= uint8_t(128u >> (index % 8));
    }
  }
  return votes;
}

template <size_t N>
struct Nearest {
  std::array<float, N> distance;
  std::array<int, N> ids;
  Nearest(const SpatialIndex& tree, Vec center, int exclude = -1) {
    distance.fill(std::numeric_limits<float>::infinity());
    ids.fill(-1);
    tree.Search<true>(center, distance.back(), [&](int site, float d) {
      const auto id = tree.sites[site].id;
      if (id == exclude || d >= distance.back()) return;
      size_t j = N - 1;
      while (j && d < distance[j - 1]) {
        distance[j] = distance[j - 1];
        ids[j] = ids[j - 1];
        --j;
      }
      distance[j] = d;
      ids[j] = id;
    });
    if (ids.back() < 0)
      throw std::invalid_argument("insufficient finite neighbours for seed cloud");
  }
};

struct Surface {
  float mean = 0;
  bool flat = false;
};

std::vector<Surface> Curvature(const std::vector<Point>& points, ThreadPool& pool) {
  SpatialIndex index(points, pool);
  std::vector<Surface> local(points.size());
  Blocks(pool, index.sites.size(), [&](size_t first, size_t end) {
    for (size_t i = first; i < end; ++i) {
      const auto& site = index.sites[i];
      const Nearest<20> near(index, site.p, site.id);
      Vec n{};
      for (auto j : near.ids) n += Vec(points[j].normal.data());
      n = Unit(n);
      double sum = 0, square = 0;
      for (size_t j = 0; j < near.ids.size(); ++j) {
        sum += std::sqrt(near.distance[j]);
        float cosine = n.dot(Vec(points[near.ids[j]].normal.data()));
        double angle = std::acos(std::clamp(cosine, -1.f, 1.f));
        square += angle * angle;
      }
      local[site.id] = {float(sum / 20.), square < 20 * (CV_PI / 18.) * (CV_PI / 18.)};
    }
  });
  return local;
}

struct Centroid {
  Point point{};
  size_t population = 0;
  Votes votes;
  float score = 0;
};

std::vector<Centroid> Merge(const std::vector<Point>& points, const std::vector<Surface>& local,
                            bool flat, double cut) {
  struct Cell {
    std::array<int32_t, 3> xyz;
    int id;
  };
  std::vector<Cell> cells;
  const float width = flat ? kFlatVoxel : kDetailVoxel;
  for (int i = 0; i < int(points.size()); ++i) {
    if (local[i].flat != flat || local[i].mean > cut) continue;
    Cell cell{{}, i};
    for (int k = 0; k < 3; ++k) {
      double coord = std::floor(points[i].xyz[k] / width);
      if (coord < INT32_MIN || coord > INT32_MAX)
        throw std::invalid_argument("seed outside voxel range");
      cell.xyz[k] = int32_t(coord);
    }
    cells.push_back(cell);
  }
  std::sort(cells.begin(), cells.end(), [](const Cell& a, const Cell& b) {
    return a.xyz == b.xyz ? a.id < b.id : a.xyz < b.xyz;
  });
  std::vector<Centroid> output;
  for (size_t i = 0; i < cells.size();) {
    // Anchor the two hemispheres on the first observed surface in each cell.
    Vec anchor(points[cells[i].id].normal.data());
    size_t count[2] = {};
    cv::Vec3d pos[2]{}, normals[2]{};
    size_t j = i;
    while (j < cells.size() && cells[i].xyz == cells[j].xyz) {
      const auto& point = points[cells[j++].id];
      Vec n(point.normal.data());
      int side = anchor.dot(n) < 0;
      pos[side] += cv::Vec3d(Vec(point.xyz.data()));
      normals[side] += cv::Vec3d(n);
      ++count[side];
    }
    for (int side = 0; side < 2; ++side) {
      if (!count[side] || cv::norm(normals[side]) <= .6 * count[side]) continue;
      auto& item = output.emplace_back();
      item.population = count[side];
      item.score = float(count[side]);
      item.point.xyz = Coords(Vec(pos[side] / double(count[side])));
      item.point.normal = Coords(Unit(Vec(normals[side] / double(count[side]))));
    }
    i = j;
  }
  return output;
}

// Interleave three 21-bit coordinates. One local winner per Morton interval
// keeps a high density wall from consuming the detail budget.
uint64_t Interleave(uint64_t x) {
  x = (x | (x << 32)) & 0x1f00000000ffffULL;
  x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
  x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
  x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
  return (x | (x << 2)) & 0x1249249249249249ULL;
}

void Limit(std::vector<Centroid>& cells, size_t count) {
  if (cells.size() <= count) return;
  if (!count) {
    cells.clear();
    return;
  }
  auto lo = cells.front().point.xyz, hi = lo;
  for (const auto& c : cells) {
    for (int j = 0; j < 3; ++j) {
      lo[j] = std::min(lo[j], c.point.xyz[j]);
      hi[j] = std::max(hi[j], c.point.xyz[j]);
    }
  }
  double span = 0;
  for (int j = 0; j < 3; ++j) span = std::max(span, double(hi[j]) - lo[j]);
  double scale = span > 0 ? 2097151. / span : 0;
  std::vector<std::pair<uint64_t, size_t>> order;
  order.reserve(cells.size());
  for (size_t i = 0; i < cells.size(); ++i) {
    uint64_t key = 0;
    for (int j = 0; j < 3; ++j)
      key |= Interleave(uint64_t((double(cells[i].point.xyz[j]) - lo[j]) * scale)) << j;
    order.emplace_back(key, i);
  }
  std::sort(order.begin(), order.end());
  std::vector<Centroid> output;
  output.reserve(count);
  for (size_t j = 0; j < count; ++j) {
    const size_t begin = j * order.size() / count, end = (j + 1) * order.size() / count;
    auto best = order[begin].second;
    for (size_t k = begin + 1; k < end; ++k) {
      auto id = order[k].second;
      if (cells[id].score > cells[best].score) best = id;
    }
    output.push_back(cells[best]);
  }
  cells = std::move(output);
}

void Verify(std::vector<Centroid>& cells, const std::vector<Projection>& views, int minimum,
            ThreadPool& pool) {
  Blocks(pool, cells.size(), [&](size_t a, size_t b) {
    for (size_t i = a; i < b; ++i) {
      auto& c = cells[i];
      c.votes = Measure(views, c.point);
      c.score =
          float(std::sqrt(c.population) * std::min(c.votes.support, 8) / (1 + c.votes.conflicts));
    }
  });
  cells.erase(std::remove_if(cells.begin(), cells.end(),
                             [&](const auto& c) { return !c.votes.Reliable(minimum); }),
              cells.end());
}

void AddSeeds(std::vector<SeedPoint>& seeds, const std::vector<Centroid>& cells, bool flat,
              int minimum) {
  for (const auto& c : cells) {
    const auto& v = c.votes;
    double confidence = .35 + .45 * std::min(1., double(v.support) / (minimum + 3)) +
                        .2 * std::min(1., std::log1p(c.population) / 3.) - .1 * v.conflicts;
    seeds.push_back(
        {c.point, 0, uint8_t(flat), uint16_t(v.support), float(std::clamp(confidence, 0., 1.))});
  }
}

void ColorAndSupport(SeedCloud& cloud, const std::vector<Projection>& views, ThreadPool& pool) {
  const size_t n = cloud.seeds.size(), stride = (n + 7) / 8;
  cloud.support.resize(stride * views.size());
  Blocks(pool, n, [&](size_t a, size_t b) {
    std::vector<cv::Vec3b> colors;
    for (size_t i = a; i < b; ++i) {
      auto& p = cloud.seeds[i];
      colors.clear();
      auto v = Measure(views, p.point, &colors, cloud.support.data(), stride, i);
      if (v.support != p.support_views) throw std::logic_error("inconsistent seed supports");
      p.point.rgb = MedianRgb(colors);
    }
  });
}

void Radii(std::vector<SeedPoint>& points, const SpatialIndex& tree, const std::vector<Point>& all,
           ThreadPool& pool) {
  Blocks(pool, points.size(), [&](size_t a, size_t b) {
    for (size_t i = a; i < b; ++i) {
      auto& q = points[i];
      Vec p(q.point.xyz.data()), n(q.point.normal.data());
      const Nearest<3> near(tree, p, int(i));
      float distances[3]{};
      for (int j = 0; j < 3; ++j) {
        Vec d = Vec(all[near.ids[j]].xyz.data()) - p;
        Vec tangent = d - n * n.dot(d);
        distances[j] = std::sqrt(tangent.dot(tangent));
      }
      auto [lo, hi] = std::minmax(distances[0], distances[2]);
      float median = std::clamp(distances[1], lo, hi);
      float edge = q.flat_flag ? kFlatVoxel : kDetailVoxel;
      q.scale_t = std::clamp(.85f * median, .5f * edge, 2.5f * edge);
    }
  });
}

void OrientFallback(std::vector<SeedPoint>& fallback, const std::vector<Landmark>& tracks,
                    ThreadPool& pool) {
  if (tracks.size() < 12 || fallback.empty()) return;
  std::vector<Point> points;
  points.reserve(tracks.size());
  for (const auto& track : tracks) points.push_back(track.point);
  SpatialIndex tree(points, pool);
  Blocks(pool, fallback.size(), [&](size_t a, size_t b) {
    for (size_t i = a; i < b; ++i) {
      Point& p = fallback[i].point;
      const Nearest<12> near(tree, Vec(p.xyz.data()));
      cv::Vec3d mean{};
      for (int j : near.ids) mean += cv::Vec3d(Vec(points[j].xyz.data()));
      mean /= 12.;
      cv::Matx33d cov = cv::Matx33d::zeros();
      for (int j : near.ids) {
        auto d = cv::Vec3d(Vec(points[j].xyz.data())) - mean;
        cov += d * d.t();
      }
      cv::Vec3d values;
      cv::Matx33d vectors;
      if (!cv::eigen(cov, values, vectors) || values[2] >= .35 * values[1]) continue;
      Vec axis(vectors(2, 0), vectors(2, 1), vectors(2, 2));
      const float alignment = axis.dot(Vec(p.normal.data()));
      if (std::abs(alignment) >= .25f) p.normal = Coords(Unit(alignment < 0 ? -axis : axis));
    }
  });
}

void FillAndSize(SeedCloud& cloud, const std::vector<Landmark>& landmarks,
                 const std::vector<Projection>& views, int minimum, ThreadPool& pool) {
  std::vector<Point> all;
  all.reserve(cloud.seeds.size());
  for (const auto& p : cloud.seeds) all.push_back(p.point);
  {
    SpatialIndex tree(all, pool);
    Radii(cloud.seeds, tree, all, pool);
    for (const auto& landmark : landmarks) {
      if (landmark.views < minimum) continue;
      const auto& p = landmark.point;
      Vec x(p.xyz.data());
      const int nearest = Nearest<1>(tree, x).ids[0];
      const auto delta = cv::Vec3d(x) - cv::Vec3d(Vec(all[nearest].xyz.data()));
      if (cv::norm(delta) <= kFallbackGap) continue;
      auto votes = Measure(views, p);
      if (votes.covered || votes.conflicts > 2) continue;
      cloud.fallback.push_back(
          {p, 0, 0, landmark.views, std::min(.78f, .35f + .05f * landmark.views)});
    }
  }
  if (cloud.fallback.empty()) return;
  OrientFallback(cloud.fallback, landmarks, pool);
  // Radii() excludes the query by index. Put the sparse rows first.
  all.clear();
  for (const auto& p : cloud.fallback) all.push_back(p.point);
  for (const auto& p : cloud.seeds) all.push_back(p.point);
  SpatialIndex combined(all, pool);
  Radii(cloud.fallback, combined, all, pool);
}

void Stratify(std::vector<Point>& points, const std::vector<Projection>& views, int minimum,
              SeedCloud& cloud, ThreadPool& pool) {
  Blocks(pool, points.size(), [&](size_t a, size_t b) {
    for (size_t i = a; i < b; ++i) {
      auto& p = points[i];
      Vec n = Unit(Vec(p.normal.data()));
      p.normal = Coords(n);
      if (n.dot(n) < .5f || !std::isfinite(cv::norm(Vec(p.xyz.data()))) ||
          !Measure(views, p).Reliable(minimum))
        p.normal = {};
    }
  });
  points.erase(std::remove_if(points.begin(), points.end(),
                              [](const auto& p) { return p.normal == std::array<float, 3>{}; }),
               points.end());
  if (points.size() < 10000) throw std::invalid_argument("fewer than 10000 supported samples");
  auto local = Curvature(points, pool);
  double mean = 0, variance = 0;
  for (const auto& m : local) mean += m.mean;
  mean /= double(local.size());
  for (const auto& m : local) variance += (m.mean - mean) * (m.mean - mean);
  double cut = mean + 1.5 * std::sqrt(variance / local.size());
  auto flat = Merge(points, local, true, cut);
  auto detail = Merge(points, local, false, cut);
  Limit(flat, kTargetSeeds * 105 / 100);
  Limit(detail, kTargetSeeds * 82 / 100);
  Verify(flat, views, minimum, pool);
  Verify(detail, views, minimum, pool);
  const size_t want = std::max(kTargetSeeds - detail.size(), kTargetSeeds * 62 / 100);
  Limit(flat, want);
  Limit(detail, kTargetSeeds - flat.size());
  if (flat.size() + detail.size() < 10000)
    throw std::invalid_argument("fewer than 10000 distinct seed centroids");
  cloud.seeds.reserve(flat.size() + detail.size());
  AddSeeds(cloud.seeds, flat, true, minimum);
  AddSeeds(cloud.seeds, detail, false, minimum);
}
}  // namespace

std::array<uint8_t, 3> MedianRgb(std::vector<cv::Vec3b>& bgr) {
  if (bgr.empty()) throw std::invalid_argument("no color observations");
  std::array<uint8_t, 3> rgb;
  for (int c = 0; c < 3; ++c) {
    std::sort(bgr.begin(), bgr.end(), [&](const auto& a, const auto& b) { return a[c] < b[c]; });
    int sum = bgr[(bgr.size() - 1) / 2][c] + bgr[bgr.size() / 2][c];
    int half = sum / 2;
    rgb[2 - c] = uint8_t(half + (sum & half & 1));  // nearest integer, ties to even
  }
  return rgb;
}

SeedCloud BuildSeedCloud(std::vector<Point> fused, const std::vector<SeedMap>& maps,
                         const std::vector<Landmark>& landmarks, int minimum, ThreadPool& pool) {
  if (minimum < 2 || maps.size() < size_t(minimum) || maps.size() > UINT16_MAX ||
      fused.size() > INT32_MAX || landmarks.size() > INT32_MAX - kTargetSeeds)
    throw std::invalid_argument("invalid seed input size");
  std::vector<Projection> views;
  views.reserve(maps.size());
  for (const auto& m : maps) views.emplace_back(m);
  SeedCloud cloud;
  cloud.raw = fused.size();
  Stratify(fused, views, minimum, cloud, pool);
  std::vector<Point>().swap(fused);
  ColorAndSupport(cloud, views, pool);
  FillAndSize(cloud, landmarks, views, minimum, pool);
  return cloud;
}
}  // namespace acmmp::seed
