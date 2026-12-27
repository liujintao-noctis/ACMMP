#pragma once
#include <charconv>
#include <cmath>
#include <limits>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
namespace acmmp::io {
// std::stoi also accepts prefixes such as "2.5" or "4foo".
template <typename T = int>
T ParseInteger(const std::string& text) {
  T value{};
  const auto end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end)
    throw std::invalid_argument("invalid integer: " + text);
  return value;
}
inline bool ParseFlag(const std::string& text) {
  if (text == "1") return true;
  if (text == "0") return false;
  throw std::invalid_argument("flag must be 0 or 1: " + text);
}
inline float ParseFloat(const std::string& text) {
  size_t end = 0;
  float value;
  try {
    value = std::stof(text, &end);
  } catch (const std::logic_error&) {
    throw std::invalid_argument("invalid float: " + text);
  }
  if (end != text.size() || !std::isfinite(value))
    throw std::invalid_argument("invalid float: " + text);
  return value;
}

template <typename Field>
void ReadConfigValue(cv::FileNode root, const char* key, Field& field) {
  if (root[key].empty()) return;
  using T = std::decay_t<decltype(field)>;
  if constexpr (std::is_same_v<T, std::string>)
    field = std::string(root[key]);
  else if constexpr (std::is_same_v<T, bool>) {
    auto v = root[key];
    if (v.isInt() && (int(v) == 0 || int(v) == 1))
      field = int(v) != 0;
    else if (v.string() == "true" || v.string() == "false")
      field = v.string() == "true";
    else
      throw std::invalid_argument(key);
  } else {
    if (!root[key].isReal() && !root[key].isInt()) throw std::invalid_argument(key);
    const double value = double(root[key]);
    if (!std::isfinite(value) || value < std::numeric_limits<T>::lowest() ||
        value > std::numeric_limits<T>::max() ||
        (std::is_integral_v<T> && value != std::trunc(value)))
      throw std::invalid_argument(key);
    field = T(value);
  }
}
}  // namespace acmmp::io
