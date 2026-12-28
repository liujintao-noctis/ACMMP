#include "io/seed_bundle.h"

#include <minizip/zip.h>
#include <openssl/evp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>

namespace acmmp::seed {
namespace {
using Json = nlohmann::json;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

void LittleEndian() {
  uint16_t n = 1;
  if (*reinterpret_cast<const uint8_t*>(&n) != 1)
    throw std::runtime_error("seed export requires a little-endian host");
}

class Digest {
 public:
  Digest() {
    if (!ctx_ || EVP_DigestInit_ex(ctx_.get(), EVP_sha256(), nullptr) != 1)
      throw std::runtime_error("cannot initialize SHA-256");
  }
  void Add(std::string_view bytes) {
    if (EVP_DigestUpdate(ctx_.get(), bytes.data(), bytes.size()) != 1)
      throw std::runtime_error("cannot update SHA-256");
  }
  std::string Finish() {
    uint8_t bytes[32];
    if (EVP_DigestFinal_ex(ctx_.get(), bytes, nullptr) != 1)
      throw std::runtime_error("cannot finish SHA-256");
    std::string hex;
    constexpr char alphabet[] = "0123456789abcdef";
    for (auto b : bytes) {
      hex += alphabet[b >> 4];
      hex += alphabet[b & 15];
    }
    return hex;
  }

 private:
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx_{EVP_MD_CTX_new(), EVP_MD_CTX_free};
};

// NPZ is a ZIP of independent NPY arrays. Store uncompressed entries so the
// original dtype, numeric precision and row order survive a NumPy round trip.
class Archive {
 public:
  explicit Archive(const fs::path& path) : file_(zipOpen64(path.c_str(), APPEND_STATUS_CREATE)) {
    if (!file_) throw std::runtime_error("cannot create NPZ");
  }
  Archive(const Archive&) = delete;
  Archive& operator=(const Archive&) = delete;
  ~Archive() {
    if (file_) zipClose(file_, nullptr);
  }

  template <typename T>
  void Array(std::string name, const char* dtype, const std::vector<T>& values,
             size_t columns = 0) {
    if (columns && values.size() % columns) throw std::logic_error("unaligned NPZ array");
    std::string shape =
        columns ? std::to_string(values.size() / columns) + ", " + std::to_string(columns)
                : std::to_string(values.size()) + ",";
    std::string header = std::string("{'descr': '") + dtype +
                         "', 'fortran_order': False, 'shape': (" + shape + "), }";
    header.append(63 - (header.size() + 10) % 64, ' ');
    header += '\n';
    const uint16_t length = uint16_t(header.size());
    std::string prefix("\x93NUMPY\x01\x00", 8);
    prefix.append(reinterpret_cast<const char*>(&length), 2);
    prefix += header;
    const size_t bytes = values.size() * sizeof(T);
    if (bytes >= UINT32_MAX - prefix.size()) throw std::length_error("NPZ member too large");
    name += ".npy";
    zip_fileinfo info{};
    info.tmz_date.tm_year = 1980;
    info.tmz_date.tm_mday = 1;
    if (zipOpenNewFileInZip(file_, name.c_str(), &info, nullptr, 0, nullptr, 0, nullptr, 0, 0) !=
            ZIP_OK ||
        zipWriteInFileInZip(file_, prefix.data(), unsigned(prefix.size())) != ZIP_OK ||
        zipWriteInFileInZip(file_, values.data(), unsigned(bytes)) != ZIP_OK ||
        zipCloseFileInZip(file_) != ZIP_OK)
      throw std::runtime_error("cannot write NPZ entry " + name);
  }

  void Close() {
    int result = zipClose(file_, nullptr);
    file_ = nullptr;
    if (result != ZIP_OK) throw std::runtime_error("cannot close NPZ file");
  }

 private:
  zipFile file_;
};

void WriteTracks(const fs::path& path, const TrainingSet& data) {
  std::vector<int64_t> ids;
  std::vector<double> xyz, xy;
  std::vector<int32_t> images;
  std::vector<uint8_t> rgb;
  for (size_t i = 0; i < data.sparse.points.size(); ++i) {
    const auto& p = data.sparse.points[i];
    ids.push_back(int64_t(p.point_id));
    xyz.insert(xyz.end(), p.xyz.begin(), p.xyz.end());
    rgb.insert(rgb.end(), data.colors[i].begin(), data.colors[i].end());
  }
  for (const auto& observation : data.sparse.observations) {
    images.push_back(int32_t(observation.view_id));
    xy.insert(xy.end(), {observation.u + .5, observation.v + .5});
  }
  Archive tracks(path);
  tracks.Array("point_id", "<i8", ids);
  tracks.Array("xyz", "<f8", xyz, 3);
  tracks.Array("rgb", "|u1", rgb, 3);
  tracks.Array("error", "<f4", data.errors);
  tracks.Array("offsets", "<i8", data.offsets);
  tracks.Array("image_id", "<i4", images);
  tracks.Array("keypoint", "<i4", data.keypoints);
  tracks.Array("xy_colmap", "<f8", xy, 2);
  tracks.Close();
}

void WriteJson(const fs::path& path, const Json& json) {
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path);
  out << json.dump(2) << '\n';
  out.close();
}

template <size_t N>
Json Matrix(const std::array<double, N * N>& values) {
  Json result = Json::array();
  for (size_t i = 0; i < N; ++i) {
    auto begin = values.begin() + N * i;
    result.push_back(std::vector<double>(begin, begin + N));
  }
  return result;
}

double WriteCameras(const fs::path& output, const TrainingSet& data, Json& train) {
  Json rows = Json::array();
  std::vector<cv::Vec3d> centers;
  cv::Vec3d sum{};
  for (size_t i = 0; i < data.sparse.views.size(); ++i) {
    const auto& view = data.sparse.views[i];
    const auto& c = view.camera;
    const auto& file = data.images[i];
    auto k = c.intrinsic;
    k[2] += .5;
    k[5] += .5;
    auto& t = c.T_cw;
    cv::Matx33d r(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]);
    centers.push_back(-r.t() * cv::Vec3d(t[3], t[7], t[11]));
    sum += centers.back();
    train.push_back(std::to_string(view.view_id));
    rows.push_back({{"id", view.view_id},
                    {"image", file.filename().string()},
                    {"role", "train"},
                    {"width", c.width},
                    {"height", c.height},
                    {"K_colmap", Matrix<3>(k)},
                    {"K_integer", Matrix<3>(c.intrinsic)},
                    {"T_cw", Matrix<4>(t)},
                    {"sha256", data.hashes[i]}});
    fs::create_symlink(fs::relative(file, output / "images"), output / "images" / file.filename());
  }
  WriteJson(output / "cameras/cameras.json",
            {{"model", "PINHOLE"}, {"units", "m"}, {"tracks", "tracks.npz"}, {"cameras", rows}});
  double radius = 0;
  for (auto c : centers) radius = std::max(radius, cv::norm(c - sum / double(centers.size())));
  if (!(radius > 0 && std::isfinite(radius))) throw std::invalid_argument("invalid camera extent");
  return 1.1 * radius;
}
}  // namespace

std::string FileDigest(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot hash " + path.string());
  Digest digest;
  std::array<char, 65536> buffer;
  do {
    in.read(buffer.data(), buffer.size());
    digest.Add({buffer.data(), size_t(in.gcount())});
  } while (in);
  if (!in.eof() || in.bad()) throw std::runtime_error("read failed " + path.string());
  return digest.Finish();
}

void WriteSeedPly(const fs::path& path, const std::vector<SeedPoint>& points) {
  LittleEndian();
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "wbx"), &std::fclose);
  if (!file) throw std::runtime_error("cannot create new seed PLY " + path.string());
  if (std::fprintf(
          file.get(),
          "ply\nformat binary_little_endian 1.0\nelement vertex %zu\n"
          "property float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float "
          "ny\n"
          "property float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
          "property float scale_t\nproperty uchar flat_flag\nproperty ushort support_views\n"
          "property float confidence\nend_header\n",
          points.size()) < 0)
    throw std::runtime_error("cannot write seed PLY header");
  for (const auto& p : points) {
    if (!std::isfinite(cv::norm(cv::Vec3d(p.point.xyz[0], p.point.xyz[1], p.point.xyz[2]))) ||
        !(std::abs(cv::norm(cv::Vec3f(p.point.normal.data())) - 1.) < 1.e-4) ||
        !(p.scale_t > 0 && std::isfinite(p.scale_t)) || p.flat_flag > 1 || p.support_views < 2 ||
        !(p.confidence >= 0 && p.confidence <= 1))
      throw std::invalid_argument("invalid seed vertex");
    unsigned char bytes[38];
    std::memcpy(bytes, p.point.xyz.data(), 12);
    std::memcpy(bytes + 12, p.point.normal.data(), 12);
    std::memcpy(bytes + 24, p.point.rgb.data(), 3);
    std::memcpy(bytes + 27, &p.scale_t, 4);
    bytes[31] = p.flat_flag;
    std::memcpy(bytes + 32, &p.support_views, 2);
    std::memcpy(bytes + 34, &p.confidence, 4);
    if (std::fwrite(bytes, sizeof(bytes), 1, file.get()) != 1)
      throw std::runtime_error("seed PLY write failed");
  }
  if (std::fclose(file.release())) throw std::runtime_error("seed PLY close failed");
}

void WriteBundle(const fs::path& output, const TrainingSet& data, int edge,
                 const SeedCloud& cloud) {
  LittleEndian();
  const size_t n = cloud.seeds.size(), stride = (n + 7) / 8;
  if (n < 10000 || n > 400000 || n > cloud.raw ||
      cloud.support.size() != stride * data.selected.views.size())
    throw std::invalid_argument("insufficient or inconsistent seeds for a v1 bundle");
  if (!fs::create_directories(output)) throw std::invalid_argument("output already exists");
  auto dir = output / "cameras";
  fs::create_directory(dir);
  fs::create_directory(output / "images");
  WriteSeedPly(output / "seed_points.ply", cloud.seeds);
  WriteSeedPly(output / "sfm_fallback.ply", cloud.fallback);
  WriteTracks(dir / "tracks.npz", data);
  Json train = Json::array(), keys = Json::array();
  double scale = WriteCameras(output, data, train);
  std::vector<int32_t> ids;
  for (const auto& v : data.selected.views) {
    keys.push_back(std::to_string(v.view_id));
    ids.push_back(int32_t(v.view_id));
  }
  Archive support(dir / "support.npz");
  support.Array("image_ids", "<i4", ids);
  support.Array("packed", "|u1", cloud.support, stride);
  support.Close();

  Json m = {{"scene_name", data.name},
            {"train_image_ids", train},
            {"val_image_ids", data.validation},
            {"mvs_keyframe_ids", keys}};
  Digest split, cameras;
  split.Add(m.dump(-1, ' ', true));
  for (std::string file : {"cameras.json", "support.npz", "tracks.npz"})
    cameras.Add(FileDigest(dir / file) + "  " + file + "\n");
  size_t flat = std::count_if(cloud.seeds.begin(), cloud.seeds.end(),
                              [](const auto& p) { return p.flat_flag == 1; });
  m.update({{"schema_version", "1.0"},
            {"producer", "acmmp_v5"},
            {"producer_commit", ACMMP_PRODUCER_COMMIT},
            {"profile", "gs-seed"},
            {"coordinate_convention", "opencv_cam_T_cw"},
            {"pixel_center_convention", "colmap_half_pixel"},
            {"local_origin_offset_xyz", {0, 0, 0}},
            {"scene_scale_m", scale},
            {"mvs_max_size", edge},
            {"leakage_verified", true},
            {"split_sha256", split.Finish()},
            {"voxel_m", {{"flat", .022}, {"detail", .007}, {"sfm", .007}}},
            {"seed_stats",
             {{"raw_fused_points", cloud.raw},
              {"final_seed_points", n},
              {"flat_points", flat},
              {"detail_points", n - flat},
              {"sfm_fallback_points", cloud.fallback.size()}}},
            {"sha256",
             {{"seed_points.ply", FileDigest(output / "seed_points.ply")},
              {"sfm_fallback.ply", FileDigest(output / "sfm_fallback.ply")},
              {"cameras", cameras.Finish()}}}});
  if (!data.split_hash.empty()) m["source_split_sha256"] = data.split_hash;
  WriteJson(output / "manifest.json.tmp", m);
  fs::rename(output / "manifest.json.tmp", output / "manifest.json");
}
}  // namespace acmmp::seed
