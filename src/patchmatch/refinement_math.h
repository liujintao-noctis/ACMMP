#pragma once

#include <cmath>

#ifdef __CUDACC__
#define ACMMP_GEOM_INLINE __host__ __device__ __forceinline__
#else
#define ACMMP_GEOM_INLINE inline
#endif

namespace acmmp::detail {
// For the projection K_s (Z R_sr r + t_sr), return squared pixel motion
// per unit change of reference camera Z. The ray r has unit camera Z.
ACMMP_GEOM_INLINE float ProjectionSensitivitySquared(float x, float y, float z, const float* t,
                                                     float fx, float fy, float depth) {
  const float d = z * depth + t[2];
  if (!(d > 0.f)) return 0.f;
  const float du = fx * (x * t[2] - z * t[0]);
  const float dv = fy * (y * t[2] - z * t[1]);
  const float inv = 1.f / (d * d);
  return (du * du + dv * dv) * inv * inv;
}

// Orthonormal tangent frame with no singularity at either camera pole.
template <class Normal>
ACMMP_GEOM_INLINE Normal SphericalStep(Normal n, float angle, float azimuth) {
  const float sign = copysignf(1.f, n.z);
  const float a = -1.f / (sign + n.z);
  const float b = a * n.x * n.y;
  const float u = sinf(angle) * cosf(azimuth), v = sinf(angle) * sinf(azimuth);
  const float c = cosf(angle);
  Normal result = n;
  result.x = c * n.x + u * (1.f + sign * a * n.x * n.x) + v * b;
  result.y = c * n.y + u * sign * b + v * (sign + a * n.y * n.y);
  result.z = c * n.z - u * sign * n.x - v * n.y;
  return result;
}
}  // namespace acmmp::detail

#undef ACMMP_GEOM_INLINE
