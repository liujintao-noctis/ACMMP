#include "io/config_reader.h"

#include <gtest/gtest.h>

#include <opencv2/core.hpp>

namespace {
TEST(Config, CommandLineDoesNotSilentlyTruncateValues) {
  EXPECT_EQ(acmmp::io::ParseInteger("7"), 7);
  EXPECT_EQ(acmmp::io::ParseInteger<int64_t>("1341847980822978"), 1341847980822978LL);
  EXPECT_THROW(acmmp::io::ParseInteger("3.9"), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ParseInteger("64px"), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ParseInteger(""), std::invalid_argument);
  EXPECT_FLOAT_EQ(acmmp::io::ParseFloat("1e-2"), .01f);
  for (const char* bad : {"", "1.5deg", "0.2%", "inf", "nan", "1e100"})
    EXPECT_THROW(acmmp::io::ParseFloat(bad), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ParseFlag("2"), std::invalid_argument);
  EXPECT_FALSE(acmmp::io::ParseFlag("0"));
  EXPECT_TRUE(acmmp::io::ParseFlag("1"));
}
TEST(Config, NumericAndBool) {
  cv::FileStorage file(
      "%YAML:1.0\n---\nthreads: 4\ndisabled: false\nauto_k: 0\nfrac: 0.9\nnegative: -2\n",
      cv::FileStorage::READ | cv::FileStorage::MEMORY);
  int threads = 1, k = 6;
  bool enabled = true;
  acmmp::io::ReadConfigValue(file.root(), "threads", threads);
  acmmp::io::ReadConfigValue(file.root(), "disabled", enabled);
  acmmp::io::ReadConfigValue(file.root(), "auto_k", k);
  EXPECT_EQ(threads, 4);
  EXPECT_FALSE(enabled);
  EXPECT_EQ(k, 0);
  unsigned seed = 0;
  EXPECT_THROW(acmmp::io::ReadConfigValue(file.root(), "negative", seed), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ReadConfigValue(file.root(), "frac", k), std::invalid_argument);
  EXPECT_THROW(acmmp::io::ReadConfigValue(file.root(), "threads", enabled), std::invalid_argument);
}
}  // namespace
