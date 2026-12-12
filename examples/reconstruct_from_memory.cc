#include <acmmp/acmmp.h>

#include <iostream>
int main() {
  constexpr int w = 160, h = 120;
  std::vector<std::vector<uint8_t>> images(4, std::vector<uint8_t>(w * h));
  acmmp::Scene scene;
  for (unsigned i = 0; i < images.size(); ++i) {
    for (int j = 0; j < w * h; ++j) {
      int x = j % w + int(i) * 3, y = j / w;
      images[i][j] = uint8_t((x * x + 13 * y + x * y) % 256);
    }
    acmmp::View v;
    v.view_id = i;
    v.image = {images[i].data(), w, h, w, acmmp::PixelFormat::kGray8};
    v.camera = {w,
                h,
                {120, 0, 79.5, 0, 120, 59.5, 0, 0, 1},
                {1, 0, 0, -.025 * i, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
                .4,
                2.};
    for (unsigned j = 0; j < images.size(); ++j)
      if (j != i) v.source_view_ids.push_back(j);
    scene.views.push_back(v);
  }
  acmmp::Reconstructor engine;
  auto s = engine.Initialize({});
  acmmp::Result result;
  if (s) s = engine.Reconstruct(scene, result);
  if (!s) {
    std::cerr << s.message << '\n';
    return 1;
  }
  std::cout << result.maps.size() << " maps, " << result.points.size() << " points\n";
  return result.maps.size() != 4 || result.points.empty();
}
