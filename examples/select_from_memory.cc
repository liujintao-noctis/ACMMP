#include <acmmp/view_selection.h>

#include <iostream>

// CPU-only example. Keep storage alive through selection and subsequent reconstruction.
int main() {
  constexpr int w = 320, h = 240;
  std::vector<std::vector<uint8_t>> images(10, std::vector<uint8_t>(w * h));
  acmmp::SparseScene input;
  for (int j = 0; j < 10; ++j) {
    acmmp::RegisteredView v;
    v.view_id = 100 + 2 * j;
    v.timestamp_us = 33333LL * j;
    v.image = {images[j].data(), w, h, w, acmmp::PixelFormat::kGray8};
    const double center = .04 * (j - 4.5);
    v.camera = {w,
                h,
                {250, 0, 159.5, 0, 250, 119.5, 0, 0, 1},
                {1, 0, 0, -center, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
    input.views.push_back(v);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) images[j][y * w + x] = uint8_t((x + 5 * j) * (y + 17) + 7 * y);
    for (uint64_t id = 0; id < 192; ++id) {
      const double x = (double(id % 16) - 7.5) * .12;
      const double y = (double(id / 16) - 5.5) * .12;
      if (!j) input.points.push_back({id, {x, y, 2.}});
      input.observations.push_back({v.view_id, id, 159.5 + 125 * (x - center), 119.5 + 125 * y});
    }
  }
  acmmp::SelectionOptions options;
  options.mode = acmmp::SelectionMode::kAll;
  acmmp::SelectionReport report;
  acmmp::Scene scene;
  const auto status = acmmp::PrepareScene(input, options, scene, report);
  if (!status) {
    std::cerr << status.stage << " view=" << status.view_id << " " << status.message << '\n';
    return 1;
  }
  for (auto& v : scene.views) {
    std::cout << v.view_id << " <-";
    for (auto id : v.source_view_ids) std::cout << " " << id;
    std::cout << "\n";
  }
  std::cout << report.supported_tracks << " tracks supported by two or more source views\n";
  return scene.views.size() != images.size() ||
         static_cast<std::size_t>(report.supported_tracks) != input.points.size();
}
