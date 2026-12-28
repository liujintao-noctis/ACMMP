// Read a train-only rectified COLMAP text model. Both directions of each
// sparse association are checked before a single image can enter matching.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <set>
#include <sstream>
#include <unordered_map>

#include "io/scene_io.h"
#include "io/seed_bundle.h"

namespace acmmp::seed {
namespace {
using Json = nlohmann::json;

void Require(bool ok, const std::string& message) {
  if (!ok) throw std::invalid_argument(message);
}

std::ifstream Open(const fs::path& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("cannot open " + path.string());
  stream.exceptions(std::ios::badbit);
  return stream;
}

bool NextRecord(std::istream& file, std::istringstream& row) {
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue;
    row.clear();
    row.str(line);
    row >> std::ws;
    if (!row.eof()) return true;
  }
  return false;
}

std::map<int, Camera> Calibrations(const fs::path& folder) {
  auto file = Open(folder / "cameras.txt");
  std::map<int, Camera> cameras;
  std::istringstream row;
  while (NextRecord(file, row)) {
    Camera c;
    int id;
    std::string model;
    double fx, fy, cx, cy;
    if (!(row >> id >> model >> c.width >> c.height >> fx) || id < 0 ||
        (model != "PINHOLE" && model != "SIMPLE_PINHOLE"))
      throw std::invalid_argument("expected a rectified COLMAP pinhole model");
    fy = fx;
    if (model == "PINHOLE") row >> fy;
    if (!(row >> cx >> cy) || !(row >> std::ws).eof()) throw std::invalid_argument("bad camera");
    c.intrinsic = {fx, 0, cx - .5, 0, fy, cy - .5, 0, 0, 1};
    Require(cameras.emplace(id, c).second, "duplicate COLMAP camera");
  }
  return cameras;
}

struct Feature {
  double x, y;
  int64_t point;
};
struct Image {
  size_t index;
  std::vector<Feature> features;
};

std::array<double, 16> Pose(double w, double x, double y, double z, double a, double b, double c) {
  Require(std::abs(w * w + x * x + y * y + z * z - 1.) < 1.e-6, "invalid COLMAP rotation");
  return {1 - 2 * (y * y + z * z),
          2 * (x * y - z * w),
          2 * (x * z + y * w),
          a,
          2 * (x * y + z * w),
          1 - 2 * (x * x + z * z),
          2 * (y * z - x * w),
          b,
          2 * (x * z - y * w),
          2 * (y * z + x * w),
          1 - 2 * (x * x + y * y),
          c,
          0,
          0,
          0,
          1};
}

template <size_t N>
bool Same(const std::array<double, N>& a, const std::array<double, N>& b, double tolerance) {
  for (size_t j = 0; j < N; ++j)
    if (!(std::abs(a[j] - b[j]) < tolerance)) return false;
  return true;
}

void ReadSparse(const fs::path& folder, const std::map<std::string, size_t>& names,
                TrainingSet& data) {
  const auto cameras = Calibrations(folder);
  auto images = Open(folder / "images.txt");
  std::unordered_map<int, Image> records;
  std::set<size_t> seen;
  std::istringstream row;
  size_t associations = 0;
  while (NextRecord(images, row)) {
    int id, camera;
    double w, x, y, z, a, b, c;
    std::string name, line;
    if (!(row >> id >> w >> x >> y >> z >> a >> b >> c >> camera >> std::ws) ||
        !std::getline(row, name) || !std::getline(images, line) || id < 0)
      throw std::invalid_argument("incomplete COLMAP image");
    if (!name.empty() && name.back() == '\r') name.pop_back();
    auto found = names.find(name);
    Require(found != names.end() && seen.insert(found->second).second,
            "non-training or repeated COLMAP image");
    const auto& view = data.sparse.views[found->second];
    const auto& intrinsics = cameras.at(camera);
    Require(intrinsics.width == view.camera.width && intrinsics.height == view.camera.height &&
                Same(intrinsics.intrinsic, view.camera.intrinsic, 1.e-8) &&
                Same(Pose(w, x, y, z, a, b, c), view.camera.T_cw, 1.e-7),
            "COLMAP calibration mismatch");
    auto [entry, inserted] = records.emplace(id, Image{found->second, {}});
    Require(inserted, "duplicate COLMAP image ID");
    std::istringstream samples(line);
    while (!(samples >> std::ws).eof()) {
      Feature f;
      if (!(samples >> f.x >> f.y >> f.point) || f.point < -1 || !std::isfinite(f.x) ||
          !std::isfinite(f.y))
        throw std::invalid_argument("invalid COLMAP feature");
      associations += f.point >= 0;
      entry->second.features.push_back(f);
    }
  }
  Require(seen.size() == data.sparse.views.size(), "training image missing in COLMAP model");
  auto points = Open(folder / "points3D.txt");
  std::vector<double> residuals;
  while (NextRecord(points, row)) {
    SparsePoint p;
    int r, g, b;
    float error;
    if (!(row >> p.point_id >> p.xyz[0] >> p.xyz[1] >> p.xyz[2] >> r >> g >> b >> error) ||
        p.point_id > INT64_MAX || std::min({r, g, b}) < 0 || std::max({r, g, b}) > 255 ||
        !(error >= 0 && std::isfinite(error)))
      throw std::invalid_argument("invalid COLMAP point");
    data.sparse.points.push_back(p);
    data.colors.push_back({uint8_t(r), uint8_t(g), uint8_t(b)});
    data.errors.push_back(error);
    while (!(row >> std::ws).eof()) {
      int image, index;
      if (!(row >> image >> index) || index < 0 || !records.count(image))
        throw std::invalid_argument("invalid or non-training track observation");
      auto& record = records.at(image);
      auto& f = record.features.at(index);
      Require(f.point == int64_t(p.point_id), "inconsistent or reused COLMAP feature");
      f.point = -1;
      auto& view = data.sparse.views[record.index];
      const auto& t = view.camera.T_cw;
      const auto& k = view.camera.intrinsic;
      auto axis = [&](int j) { return cv::Vec3d(&t[j]).dot(cv::Vec3d(p.xyz.data())) + t[j + 3]; };
      const auto z = axis(8);
      Require(z > 0 && std::isfinite(z), "non-positive track depth");
      residuals.push_back(
          std::hypot(axis(0) * k[0] / z + k[2] + .5 - f.x, axis(4) * k[4] / z + k[5] + .5 - f.y));
      data.sparse.observations.push_back({view.view_id, p.point_id, f.x - .5, f.y - .5});
      data.keypoints.push_back(index);
    }
    data.offsets.push_back(int64_t(data.keypoints.size()));
  }
  Require(!residuals.empty() && residuals.size() == associations, "incomplete sparse tracks");
  std::sort(residuals.begin(), residuals.end());
  Require(.5 * (residuals[(residuals.size() - 1) / 2] + residuals[residuals.size() / 2]) < 3.,
          "sparse reprojection error exceeds tolerance");
}

int ImageId(const Json& value) {
  Require(value.is_number_integer() && value >= 0 && value <= INT32_MAX, "invalid split ID");
  return value.get<int>();
}

Json ReadSplit(const fs::path& path, const Scene& views, TrainingSet& data) {
  auto split = Json::parse(Open(path));
  data.split_hash = FileDigest(path);
  data.name = split.at("scene").get<std::string>();
  Require(data.name.find_first_not_of(" \t\r\n") != std::string::npos, "empty scene name");
  const auto& train = split.at("train");
  Require(train.is_array() && train.size() == views.views.size() && split.at("test").is_array(),
          "invalid split counts");
  std::set<int> ids;
  for (size_t i = 0; i < train.size(); ++i) {
    const int id = ImageId(train[i]);
    Require(id == int64_t(views.views[i].view_id) && ids.insert(id).second, "train ID mismatch");
  }
  for (const auto& value : split.at("test")) {
    const auto id = ImageId(value);
    Require(ids.insert(id).second, "duplicate or overlapping validation ID");
    data.validation.push_back(std::to_string(id));
  }
  if (!split.contains("images")) return {};
  const auto& images = split.at("images");
  Require(images.is_object() && images.size() == ids.size(), "incomplete image reference");
  std::set<std::string> unique;
  for (auto id : ids) {
    const auto& image = images.at(std::to_string(id));
    const auto hash = image.at("sha256").get<std::string>();
    Require(hash.size() == 64 && hash.find_first_not_of("0123456789abcdef") == std::string::npos &&
                unique.insert(hash).second,
            "invalid or repeated image digest");
  }
  return images;
}

template <size_t Side>
std::array<double, Side * Side> Matrix(const Json& matrix) {
  std::array<double, Side * Side> result;
  Require(matrix.is_array() && matrix.size() == Side, "invalid reference matrix");
  for (size_t i = 0; i < Side; ++i) {
    Require(matrix[i].is_array() && matrix[i].size() == Side, "invalid reference row");
    for (size_t j = 0; j < Side; ++j) result[i * Side + j] = matrix[i][j].get<double>();
  }
  return result;
}
}  // namespace

TrainingSet ReadTrainingSet(const fs::path& input, const Settings& settings, int threads) {
  TrainingSet data;
  auto pairs = io::ReadViewPairs(input / "pair.txt");
  const auto n = pairs.views.size();
  Require(n >= 3 && n <= 65535 && threads > 0, "invalid training set size or thread count");
  auto split = settings.split.empty() ? input / "split.json" : settings.split;
  Json reference;
  if (!settings.split.empty() || fs::exists(fs::symlink_status(split)))
    reference = ReadSplit(split, pairs, data);
  else
    data.name = "scene";

  std::set<uint32_t> ids;
  std::map<uint32_t, std::string> aliases;
  if (fs::exists(input / "scene.json")) {
    const auto scene = Json::parse(Open(input / "scene.json"));
    Require(scene.is_array() && scene.size() == n, "scene.json view count mismatch");
    for (const auto& row : scene)
      Require(aliases.emplace(ImageId(row.at("id")), row.at("name").get<std::string>()).second,
              "duplicate image in scene.json");
  }
  std::map<std::string, size_t> names;
  for (const auto& view : pairs.views) {
    const auto id = view.view_id;
    Require(id <= INT32_MAX && ids.insert(id).second, "duplicate or out of range training ID");
    auto file = io::ImagePath(input, id);
    std::string name = aliases.empty() ? file.filename().string() : aliases.at(id);
    Require(!name.empty() && names.emplace(name, data.images.size()).second,
            "ambiguous image name");
    data.images.push_back(file);
  }
  for (const auto& view : pairs.views) {
    std::set<uint32_t> sources;
    for (auto id : view.source_view_ids)
      Require(ids.count(id) && id != view.view_id && sources.insert(id).second,
              "invalid or non-training source view");
  }
  data.sparse.views.resize(n);
  data.hashes.resize(n);
  detail::ThreadPool pool(std::min(int(n), threads));
  pool.For(int(n), [&](int i) {
    auto& view = data.sparse.views[i];
    view.view_id = pairs.views[i].view_id;
    auto& c = view.camera;
    c = io::ReadCameraFile(input, view.view_id);
    const auto& file = data.images[i];
    const auto pixels = cv::imread(file.string(), cv::IMREAD_UNCHANGED);
    Require(!pixels.empty() && pixels.type() == CV_8UC3, "expected a full-resolution RGB image");
    c.width = pixels.cols;
    c.height = pixels.rows;
    data.hashes[i] = FileDigest(file);
    if (!reference.is_null()) {
      const auto& ref = reference.at(std::to_string(view.view_id));
      Require(ref.at("image") == file.filename().string() && ref.at("role") == "train" &&
                  ref.at("width") == c.width && ref.at("height") == c.height &&
                  ref.at("sha256") == data.hashes[i] &&
                  Same(Matrix<3>(ref.at("K")), c.intrinsic, 1.e-8) &&
                  Same(Matrix<4>(ref.at("T_cw")), c.T_cw, 1.e-7),
              "training reference mismatch");
    }
  });
  Require(std::set<std::string>(data.hashes.begin(), data.hashes.end()).size() == n,
          "duplicate training RGB");
  ReadSparse(settings.sfm.empty() ? input / "sparse/0" : settings.sfm, names, data);
  detail::Check(SelectSeedKeyframes(data.sparse, settings.keyframes, data.selected));
  return data;
}

void WritePriorScene(const fs::path& input, const fs::path& output, const TrainingSet& data) {
  if (!fs::create_directories(output)) throw std::invalid_argument("output already exists");
  fs::create_directory(output / "images");
  fs::create_directory(output / "cams");
  std::map<uint32_t, const Camera*> selected;
  std::ofstream pairs, csv;
  pairs.exceptions(std::ios::failbit | std::ios::badbit);
  csv.exceptions(std::ios::failbit | std::ios::badbit);
  pairs.open(output / "pair.txt");
  csv.open(output / "sparse.csv");
  pairs << data.selected.views.size() << '\n';
  for (const auto& v : data.selected.views) {
    selected.emplace(v.view_id, &v.camera);
    const auto image = io::ImagePath(input, v.view_id);
    const auto camera = input / "cams" / (image.stem().string() + "_cam.txt");
    for (const auto& file : {image, camera}) {
      auto target = output / file.parent_path().filename();
      fs::create_symlink(fs::relative(file, target), target / file.filename());
    }
    pairs << v.view_id << '\n' << v.source_view_ids.size();
    for (auto id : v.source_view_ids) pairs << ' ' << id << " 1";
    pairs << '\n';
  }
  // Match the prior generator's COLMAP quality filter on the selected graph.
  csv << "view_id,u,v,z\n" << std::setprecision(17);
  for (size_t i = 0; i < data.sparse.points.size(); ++i) {
    if (data.errors[i] > 2) continue;
    std::set<uint32_t> seen;
    size_t observations = 0;
    for (auto j = data.offsets[i]; j < data.offsets[i + 1]; ++j) {
      auto id = data.sparse.observations[j].view_id;
      if (selected.count(id)) {
        seen.insert(id);
        ++observations;
      }
    }
    // Count features for alignment, but require distinct views for triangulation.
    // A repeated feature from one camera never increments seed support.
    if (observations < 3 || seen.size() < 2) continue;
    for (auto j = data.offsets[i]; j < data.offsets[i + 1]; ++j) {
      const auto& obs = data.sparse.observations[j];
      if (!seen.count(obs.view_id)) continue;
      const auto& t = selected.at(obs.view_id)->T_cw;
      double z = cv::Vec3d(t.data() + 8).dot(cv::Vec3d(data.sparse.points[i].xyz.data())) + t[11];
      csv << obs.view_id << ',' << obs.u << ',' << obs.v << ',' << z << '\n';
    }
  }
  csv.close();
  pairs.close();
}
}  // namespace acmmp::seed
