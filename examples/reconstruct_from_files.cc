#include <iostream>

#include "io/scene_io.h"
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  auto input = acmmp::io::LoadScene(argv[1], 4);
  acmmp::io::ReconstructionWriter sink(argv[2], {});
  acmmp::Statistics stats;
  acmmp::Reconstructor engine;
  auto s = engine.Initialize({});
  if (s) s = engine.Reconstruct(input.scene, sink, stats);
  if (!s) {
    std::cerr << s.message << '\n';
    return 1;
  }
  sink.Finish(stats);
}
