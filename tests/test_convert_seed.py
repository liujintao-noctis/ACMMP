"""Check that the binary COLMAP adapter links original train RGB without re-encoding."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from colmap_reader import read_model
from convert_colmap import convert


def binary_model(root):
    files = [root / name for name in ("cameras.bin", "images.bin", "points3D.bin")]
    files[0].write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 64, 64, 40., 40., 32., 32.))
    with files[1].open("wb") as out:
        out.write(struct.pack("<Q", 3))
        for i in range(3):
            dx = (i - 1) * .12
            name = f"image_{i}.png"
            Image.new("RGB", (64, 64), (23, 43, i)).save(root / name)
            out.write(struct.pack("<i7di", i + 4, 1., 0., 0., 0., dx, 0., 0., 1))
            out.write(name.encode() + b"\0")
            out.write(struct.pack("<Q2dq", 1, 32. + 40. * dx / 3., 32., 2**54 + 3))
    files[2].write_bytes(struct.pack("<QQ3d3BdQ6i", 1, 2**54 + 3, 0., 0., 3., 23, 43, 1,
                                     0., 3, 4, 0, 5, 0, 6, 0))
    return files


class SeedInputTest(unittest.TestCase):
    def test_preserves_training_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "scene"
            convert(root, binary_model(root), target, profile="gs-seed")
            folder = target / "sparse/0"
            _, images, points = read_model(folder / "cameras.txt", folder / "images.txt",
                                            folder / "points3D.txt", ".txt")
            self.assertEqual(set(points), {2**54 + 3})
            for i in range(3):
                row = images[4 + i]
                link = target / "images" / row.name
                self.assertTrue(link.is_symlink())
                self.assertTrue(link.samefile(root / f"image_{i}.png"))
                self.assertEqual(row.point3D_ids.tolist(), [2**54 + 3])
            self.assertEqual((target / "pair.txt").read_text().split(), ["3", "0", "0", "1", "0", "2", "0"])

    def test_cannot_filter_a_joint_solve_or_resize_the_originals(self):
        for kwargs in (dict(edge=32), dict(split="split.json"), dict(limit=2), dict(config="a")):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "train-only"):
                    convert(None, None, None, profile="gs-seed", **kwargs)


if __name__ == "__main__":
    unittest.main()
