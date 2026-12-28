#include <cmath>
#include <map>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "io/seed_bundle.h"

namespace acmmp::seed {
namespace {
using Vec = cv::Vec3d;
struct Sample {
  size_t point;
  cv::Vec3b bgr{};
  bool valid = false;
};

// Decode each training image independently. Only keyframe colors and the
// projected track samples survive this pass, even for high-resolution inputs.
std::vector<Landmark> ReadColors(const TrainingSet& data, std::vector<SeedMap>& maps,
                                 detail::ThreadPool& pool) {
  const auto& s = data.sparse;
  std::map<uint32_t, size_t> rows;
  for (size_t i = 0; i < s.views.size(); ++i) rows.emplace(s.views[i].view_id, i);
  std::vector<SeedMap*> by_view(s.views.size());
  for (size_t i = 0; i < maps.size(); ++i)
    by_view[rows.at(data.selected.views[i].view_id)] = &maps[i];

  std::vector<std::vector<Sample>> samples(s.views.size());
  std::vector<Landmark> points(s.points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    std::copy_n(s.points[i].xyz.begin(), 3, points[i].point.xyz.begin());
    for (auto j = data.offsets[i]; j < data.offsets[i + 1]; ++j) {
      auto& group = samples[rows.at(s.observations[j].view_id)];
      if (group.empty() || group.back().point != i) group.push_back({i});
    }
  }

  std::vector<Vec> centers(s.views.size());
  pool.For(int(s.views.size()), [&](int i) {
    const auto& c = s.views[i].camera;
    const auto& t = c.T_cw;
    const auto& k = c.intrinsic;
    cv::Matx33d r(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]);
    Vec translation(t[3], t[7], t[11]);
    centers[i] = -r.t() * translation;
    const auto& file = data.images[i];
    if (FileDigest(file) != data.hashes[i])
      throw std::runtime_error("training RGB changed during reconstruction");
    auto image = cv::imread(file.string(), cv::IMREAD_UNCHANGED);
    if (image.type() != CV_8UC3 || image.size() != cv::Size(c.width, c.height))
      throw std::runtime_error("invalid training RGB dimensions");
    if (auto* m = by_view[i]) {
      auto size = cv::Size(m->camera.width, m->camera.height);
      if (image.size() == size)
        m->bgr = image;
      else
        cv::resize(image, m->bgr, size, 0, 0, cv::INTER_AREA);
    }
    for (auto& sample : samples[i]) {
      const auto x = Vec(cv::Vec3f(points[sample.point].point.xyz.data()));
      const auto q = r * x + translation;
      if (!(q[2] > 0)) continue;
      const double u = q[0] * k[0] / q[2] + k[2] + .5, v = q[1] * k[4] / q[2] + k[5] + .5;
      if (!(u >= 0 && v >= 0 && u < c.width && v < c.height)) continue;
      sample.bgr = image.at<cv::Vec3b>(int(v), int(u));
      sample.valid = true;
    }
  });
  std::vector<std::vector<cv::Vec3b>> colors(points.size());
  std::vector<Vec> directions(points.size());
  for (size_t i = 0; i < samples.size(); ++i) {
    for (const auto& sample : samples[i]) {
      if (!sample.valid) continue;
      size_t j = sample.point;
      Vec d = centers[i] - Vec(cv::Vec3f(points[j].point.xyz.data()));
      directions[j] += d / cv::norm(d);
      colors[j].push_back(sample.bgr);
    }
  }
  for (size_t j = 0; j < points.size(); ++j) {
    const auto length = cv::norm(directions[j]);
    if (!(length > .01)) continue;
    auto n = directions[j] / length;
    auto& p = points[j];
    p.views = uint16_t(colors[j].size());
    p.point.rgb = MedianRgb(colors[j]);
    std::copy_n(n.val, 3, p.point.normal.begin());
  }
  return points;
}
}  // namespace

SeedCloud ProcessFused(const TrainingSet& data, std::vector<Point> points,
                       std::vector<SeedMap> maps, detail::ThreadPool& pool) {
  if (data.selected.views.size() != maps.size())
    throw std::invalid_argument("seed keyframe count differs from depth map count");
  auto landmarks = ReadColors(data, maps, pool);
  int minimum = data.sparse.views.size() > 32 ? 3 : 2;
  return BuildSeedCloud(std::move(points), maps, landmarks, minimum, pool);
}

Status SeedSink::OnPoints(const Point* points, size_t count) {
  if (count > INT32_MAX - points_.size())
    return {Error::kResource, "too many seed candidates", "fusion"};
  points_.insert(points_.end(), points, points + count);
  return {};
}

void SeedSink::OnFused(const std::vector<detail::Frame>& frames,
                       const std::vector<detail::Maps>& maps, detail::ThreadPool& pool) {
  std::vector<SeedMap> input;
  for (size_t i = 0; i < frames.size(); ++i)
    input.push_back({frames[i].camera, maps[i].depth, maps[i].packed, {}});
  cloud = ProcessFused(data_, std::move(points_), std::move(input), pool);
}
}  // namespace acmmp::seed
