#pragma once

#include "core/reconstruction_internal.h"

namespace acmmp::seed {
inline constexpr float kFlatVoxel = .022f, kDetailVoxel = .007f;
inline constexpr double kFallbackGap = .012;
inline constexpr size_t kTargetSeeds = 254000;

// Borrowed final maps, in keyframe order. Normals are world-space XYZ
// either packed with depth (live fusion) or separate (dense replay).
struct SeedMap {
  Camera camera;
  cv::Mat depth, normals, bgr;
};

struct SeedCloud {
  size_t raw = 0;
  std::vector<SeedPoint> seeds, fallback;
  // Keyframe-major, high bit first, padded to whole bytes per row.
  std::vector<uint8_t> support;
};

// A training landmark already colored from its observing native RGB images.
// The normal is the mean viewing direction until the local PCA fit.
struct Landmark {
  Point point{};
  uint16_t views = 0;
};

std::array<uint8_t, 3> MedianRgb(std::vector<cv::Vec3b>& bgr);
SeedCloud BuildSeedCloud(std::vector<Point> fused, const std::vector<SeedMap>& maps,
                         const std::vector<Landmark>& landmarks, int minimum,
                         detail::ThreadPool& pool);
}  // namespace acmmp::seed
