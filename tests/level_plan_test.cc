#include "runtime/level_plan.h"

#include <gtest/gtest.h>

#include <cstddef>

#include "acmmp/acmmp_types.h"

namespace acmmp::detail {
namespace {
constexpr size_t MiB = 1024 * 1024;
constexpr size_t kBytesPerPixel = 132;
constexpr size_t kFree = 11 * 1024 * MiB;
constexpr size_t kSafety = 32 * MiB;
constexpr size_t kPixels = 1000 * 703;
constexpr size_t kWorkspace = kPixels * kBytesPerPixel + 2 * MiB;
// 1000 x 703 rounds up to 1024 x 704 for the conservative texture estimate.
constexpr size_t kTexture = 1024 * 704 * sizeof(float) + 65536;
constexpr size_t kOneStream = kWorkspace + 18 * kTexture;

TEST(ReferenceCache, PreservesTextureAndWorkspaceBudgets) {
  EXPECT_EQ(ReferenceCacheCount(100, 50, 10, 20, 6), 2u);
  EXPECT_EQ(ReferenceCacheCount(99, 50, 10, 20, 6), 1u);
  EXPECT_EQ(ReferenceCacheCount(1000, 50, 10, 20, 6), 6u);
  EXPECT_EQ(ReferenceCacheCount(50, 50, 10, 20, 6), 0u);
  EXPECT_EQ(ReferenceCacheCount(60, 55, 10, 20, 6), 0u);
  EXPECT_EQ(ReferenceCacheCount(100, 50, 10, 0, 6), 0u);
}

TEST(CudaLaunchLimits, ChecksOddSizesAndSharedMemorySeparately) {
  const CudaLaunchLimits limits{256, 32, 16, 32, 44, 49152};
  const CudaTile tile{32, 8};
  EXPECT_EQ(tile.GridWidth(999), 32);
  EXPECT_EQ(tile.GridHeight(703, 2), 44);
  EXPECT_TRUE(FitsCudaLaunch(limits, tile, 999, 703, 2, 6024));
  EXPECT_FALSE(FitsCudaLaunch(limits, tile, 999, 705, 2, 6024));
  EXPECT_FALSE(FitsCudaLaunch(limits, tile, 999, 703, 2, 65536));
  EXPECT_FALSE(FitsCudaLaunch(limits, {64, 4}, 999, 703, 2, 0));
  EXPECT_FALSE(FitsCudaLaunch(limits, {32, 16}, 999, 703, 2, 0));
  EXPECT_FALSE(FitsCudaLaunch(limits, {0, 8}, 999, 703, 2, 0));
  EXPECT_FALSE(FitsCudaLaunch(limits, {16, 0}, 999, 703, 2, 0));
  EXPECT_FALSE(FitsCudaLaunch(limits, tile, 0, 703, 2, 0));
  EXPECT_FALSE(FitsCudaLaunch(limits, tile, 999, 0, 2, 0));
  EXPECT_FALSE(FitsCudaLaunch(limits, tile, 999, 703, 0, 0));
}

class LevelPlanner : public testing::Test {
 protected:
  Options o;
  LevelPlan Plan(size_t free_bytes = kFree, int hardware = 12, int count = 64) const {
    return PlanLevel(o, free_bytes, kBytesPerPixel, 1000, 703, 8, count, count * kPixels, kPixels,
                     hardware);
  }

  template <class F>
  void ExpectResourceError(F compute) const {
    try {
      compute();
      FAIL() << "insufficient resources accepted";
    } catch (const Status& s) {
      EXPECT_EQ(s.code, Error::kResource) << s.message;
    }
  }
};

TEST_F(LevelPlanner, AutomaticUsesHardwareAndAccountsForTextureCapacity) {
  const auto p = Plan();
  EXPECT_GT(p.threads, 1);
  EXPECT_LE(p.threads, 12);
  EXPECT_GT(p.streams, 1);
  EXPECT_LE(p.streams, 6);
  EXPECT_EQ(p.workspace, kWorkspace);
  EXPECT_EQ(p.texture, kTexture);
  EXPECT_GE(p.texture_limit, 18u * p.streams);
  EXPECT_LE(p.texture_limit, 64u * 3);
  EXPECT_LE(kSafety + p.streams * p.workspace + p.texture_limit * p.texture, p.available);
  EXPECT_FALSE(p.spill);
}

TEST_F(LevelPlanner, HardwareLimitAndSmallScenes) {
  const auto single = Plan(kFree, 1);
  EXPECT_EQ(single.threads, 1);
  EXPECT_EQ(single.streams, 1);
  const auto odd = Plan(kFree, 5);
  EXPECT_LE(odd.threads, 5);
  EXPECT_GE(odd.streams, 1);
  EXPECT_LE(odd.streams, 2);
  auto tiny = PlanLevel(o, kFree, kBytesPerPixel, 320, 240, 2, 3, 3 * 320 * 240, 320 * 240, 64);
  EXPECT_LE(tiny.streams, 3);
  EXPECT_LE(tiny.texture_limit, 9u);
}

TEST_F(LevelPlanner, ManualCountsAreHonoredWithinBudget) {
  o.cpu_threads = 4;
  o.gpu_streams = 3;
  const auto manual = Plan();
  EXPECT_EQ(manual.threads, 4);
  EXPECT_EQ(manual.streams, 3);
  o.cpu_threads = 100;
  o.gpu_streams = 100;
  const auto limited = Plan(kFree, 12, 9);
  EXPECT_LE(limited.threads, 12);
  EXPECT_LE(limited.streams, 9);
}

TEST_F(LevelPlanner, DeviceBudgetAndReserveAreIndependentCaps) {
  o.gpu_memory_reserve_mb = 1024;
  o.gpu_memory_budget_mb = 0;
  EXPECT_EQ(Plan().available, kFree - 1024 * MiB);
  o.gpu_memory_budget_mb = 2048;
  EXPECT_EQ(Plan().available, 2048 * MiB);
  EXPECT_EQ(Plan(1536 * MiB).available, 512 * MiB);
  ExpectResourceError([&] { Plan(1024 * MiB); });
  ExpectResourceError([&] { Plan(512 * MiB); });
  o.gpu_memory_budget_mb = 32;
  ExpectResourceError([&] { Plan(); });
}

TEST_F(LevelPlanner, ExactCapacityForOneStreamIncludesAllSourceDepths) {
  o.gpu_memory_budget_mb = 0;
  o.gpu_memory_reserve_mb = 128;
  o.gpu_streams = 4;
  constexpr size_t minimum = 128 * MiB + kSafety + kOneStream;
  ExpectResourceError([&] { Plan(minimum - 1); });
  auto p = Plan(minimum);
  EXPECT_EQ(p.streams, 1);
  EXPECT_EQ(p.texture_limit, 18u);
  EXPECT_EQ(Plan(minimum + kOneStream - 1).streams, 1);
  EXPECT_EQ(Plan(minimum + kOneStream).streams, 2);
}

TEST_F(LevelPlanner, SourceCountChangesDeviceCapacity) {
  o.gpu_memory_budget_mb = 280;
  o.gpu_streams = 2;
  const auto by_sources = [&](int sources) {
    return PlanLevel(o, kFree, kBytesPerPixel, 1000, 703, sources, 64, 64 * kPixels, kPixels, 12);
  };
  EXPECT_EQ(by_sources(4).streams, 2);
  EXPECT_EQ(by_sources(8).streams, 1);
  ExpectResourceError([&] { by_sources(32); });
}

TEST_F(LevelPlanner, AllApdLayoutsReserveAnchorsBeforeSelectingStreams) {
  o.use_external_prior = o.external_prior_apd = true;
  o.apd_num_anchors = 6;
  o.gpu_memory_budget_mb = o.gpu_memory_reserve_mb = 0;
  o.gpu_streams = 2;
  for (int taps : {9, 13, 25}) {
    o.apd_taps = taps;
    const size_t extra = kPixels * (taps == 25 ? 6 : 7) * 4;
    const size_t one = kOneStream + extra;
    ExpectResourceError([&] { Plan(kSafety + one - 1); });
    auto plan = Plan(kSafety + 2 * one - 1);
    EXPECT_EQ(plan.workspace, kWorkspace + extra);
    EXPECT_EQ(plan.streams, 1);
    EXPECT_EQ(Plan(kSafety + 2 * one).streams, 2);
  }
  o.use_external_prior = false;
  EXPECT_EQ(Plan().workspace, kWorkspace);
}

TEST_F(LevelPlanner, CoarserLevelCanIncreaseConcurrencyWithSameBudget) {
  o.gpu_memory_budget_mb = 200;
  const auto fine = Plan();
  const auto coarse =
      PlanLevel(o, kFree, kBytesPerPixel, 250, 176, 8, 64, 64 * 250 * 176, kPixels, 12);
  EXPECT_EQ(fine.streams, 1);
  EXPECT_GT(coarse.streams, fine.streams);
  EXPECT_EQ(Plan().streams, 1);
}

TEST_F(LevelPlanner, AvoidsSpillByReducingAutomaticParallelism) {
  o.host_memory_budget_mb = 2700;
  o.scratch_directory = "unused";
  const auto p = Plan();
  EXPECT_FALSE(p.spill);
  EXPECT_LE(p.host_bytes, 2700 * MiB);
  EXPECT_GE(p.streams, 1);
  EXPECT_GE(p.threads, 1);
}

TEST_F(LevelPlanner, ScratchHelpsDepthStorageOnly) {
  o.host_memory_budget_mb = 1024;
  ExpectResourceError([&] { Plan(); });
  o.scratch_directory = "unused";
  const auto p = Plan();
  EXPECT_TRUE(p.spill);
  EXPECT_LE(p.host_bytes, 1024 * MiB);
  o.host_memory_budget_mb = 128;
  ExpectResourceError([&] { Plan(); });
}

TEST_F(LevelPlanner, SpillIncludesResidentCoarseDepth) {
  o.cpu_threads = 1;
  o.gpu_streams = 3;
  o.host_memory_budget_mb = 1450;
  o.scratch_directory = "unused";
  const auto fine = [&](size_t resident) {
    return PlanLevel(o, kFree, kBytesPerPixel, 1000, 1000, 8, 100, 100000000, 1000000, 8, resident);
  };
  const size_t coarse = 100ull * 500 * 500 * 24;
  EXPECT_TRUE(fine(0).spill);
  ExpectResourceError([&] { fine(coarse); });
  o.host_memory_budget_mb = 1650;
  const auto plan = fine(coarse);
  EXPECT_TRUE(plan.spill);
  EXPECT_EQ(plan.streams, 2);
  EXPECT_LE(plan.host_bytes, 1650 * MiB);
}

TEST_F(LevelPlanner, OriginalImageScratchMattersAtSmallLevels) {
  o.host_memory_budget_mb = 128;
  o.scratch_directory = "unused";
  const auto plan = [&](size_t src_pixels) {
    return PlanLevel(o, kFree, kBytesPerPixel, 125, 88, 8, 64, 64 * 125 * 88, src_pixels, 12);
  };
  EXPECT_FALSE(plan(125 * 88).spill);
  ExpectResourceError([&] { plan(8192 * 8192); });
}
}  // namespace
}  // namespace acmmp::detail
