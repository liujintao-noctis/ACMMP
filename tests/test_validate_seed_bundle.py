"""A complete synthetic v1 bundle. Re-sign mutations to exercise semantic checks."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import validate_seed_bundle as contract


def write_cloud(path, vertices):
    fields = ("float x", "float y", "float z", "float nx", "float ny", "float nz",
              "uchar red", "uchar green", "uchar blue", "float scale_t", "uchar flat_flag",
              "ushort support_views", "float confidence")
    with path.open("wb") as stream:
        stream.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n".encode())
        stream.writelines(f"property {p}\n".encode() for p in fields)
        stream.write(b"end_header\n")
        vertices.tofile(stream)


class BundleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.folder = root / "bundle"
        self.cams = self.folder / "cameras"
        self.images = self.folder / "images"
        self.cams.mkdir(parents=True)
        self.images.mkdir()
        self.main = self.folder / "seed_points.ply"
        self.extra = self.folder / "sfm_fallback.ply"
        self.reference = root / "split.json"
        self.reference.write_text(json.dumps(dict(scene="box", train=[2, 5], test=[7])))
        self.rows = []
        for i in (2, 5):
            image = root / f"{i}.png"
            Image.new("RGB", (64, 64), (i, 2, 3)).save(image)
            (self.images / image.name).symlink_to(image)
            t = np.eye(4)
            t[0, 3] = (i - 2) / 10.
            self.rows.append(dict(role="train", id=i, width=64, height=64, image=image.name,
                                  sha256=contract.sha256(image), T_cw=t.tolist(),
                                  K_integer=[[40, 0, 31.5], [0, 40, 31.5], [0, 0, 1]],
                                  K_colmap=[[40, 0, 32], [0, 40, 32], [0, 0, 1]]))
        self.tracks = dict(point_id=np.array([2**54 + 1], "<i8"),
                           xyz=np.array([[0., 0., 3.]]), rgb=np.zeros((1, 3), "u1"),
                           error=np.zeros(1, "<f4"), offsets=np.array([0, 2], "<i8"),
                           image_id=np.array([2, 5], "<i4"), keypoint=np.zeros(2, "<i4"),
                           xy_colmap=np.array([[32., 32.], [36., 32.]]))
        n = 10001
        self.support = dict(image_ids=np.array([2, 5], "<i4"),
                            packed=np.packbits(np.ones((2, n), "u1"), axis=1))
        self.points = np.zeros(n, contract.VERTEX)
        self.points["x"] = np.linspace(-.5, .5, n)
        self.points["z"] = 2.
        self.points["nz"] = -1.
        self.points["scale_t"] = .01
        self.points["support_views"] = 2
        self.points["confidence"] = .9
        self.fallback = self.points[:1].copy()
        self.fallback["x"] = 0.
        self.fallback["z"] = 3.
        self.manifest = dict(schema_version="1.0", producer="acmmp_v5", producer_commit="abcd123",
                             profile="gs-seed", scene_name="box", coordinate_convention="opencv_cam_T_cw",
                             pixel_center_convention="colmap_half_pixel", local_origin_offset_xyz=[0, 0, 0],
                             scene_scale_m=2., train_image_ids=["2", "5"], val_image_ids=["7"],
                             mvs_keyframe_ids=["2", "5"], mvs_max_size=64, leakage_verified=True,
                             source_split_sha256=contract.sha256(self.reference),
                             seed_stats=dict(final_seed_points=n, raw_fused_points=2*n,
                                             flat_points=0, detail_points=n, sfm_fallback_points=1))
        self.save()

    def save(self):
        write_cloud(self.main, self.points)
        write_cloud(self.extra, self.fallback)
        data = dict(model="PINHOLE", units="m", tracks="tracks.npz", cameras=self.rows)
        (self.cams / "cameras.json").write_text(json.dumps(data))
        np.savez(self.cams / "tracks.npz", **self.tracks)
        np.savez(self.cams / "support.npz", **self.support)
        self.sign()

    def sign(self):
        m = self.manifest
        m["sha256"] = {p.name: contract.sha256(p) for p in (self.main, self.extra) if p.exists()}
        m["sha256"]["cameras"] = contract.camera_digest(self.cams)
        m["split_sha256"] = contract.split_digest(m)
        self.write_manifest(m)

    def write_manifest(self, manifest):
        (self.folder / "manifest.json").write_text(json.dumps(manifest))

    def invalid(self, pattern, reference=None):
        with self.assertRaisesRegex(ValueError, pattern):
            contract.validate(self.folder, reference)

    def test_complete_bundle(self):
        result = contract.validate(self.folder, self.reference, sample=1)
        self.assertEqual(result["sampled"], 32)
        self.assertEqual(result["min_depth"], 2.)
        self.assertEqual(result["fallback"]["min_gap_m"], 1.)
        self.assertEqual(result["test_observations"], 0)
        self.assertEqual(contract.VERTEX.itemsize, 38)

    def test_optional_fallback(self):
        self.extra.unlink()
        self.manifest["seed_stats"]["sfm_fallback_points"] = 0
        self.sign()
        self.assertIsNone(contract.validate(self.folder)["fallback"])

    def test_manifest(self):
        for key, value, reason in [
                ("schema_version", 1, "version"), ("producer_commit", "", "commit"),
                ("profile", "dense", "profile"), ("scene_scale_m", 0, "scale"),
                ("leakage_verified", 1, "unverified"), ("mvs_max_size", True, "edge"),
                ("local_origin_offset_xyz", [0, 0, np.inf], "constant"),
                ("coordinate_convention", "world", "convention"),
                ("pixel_center_convention", "integer", "convention"),
                ("train_image_ids", ["02", "5"], "IDs"),
                ("val_image_ids", ["2"], "validation"), ("mvs_keyframe_ids", ["2", "7"], "subset"),
                ("mvs_keyframe_ids", ["5", "5"], "duplicate"), ("split_sha256", "", "digest")]:
            with self.subTest(key=key, value=value):
                self.write_manifest(dict(self.manifest, **{key: value}))
                self.invalid(reason)

    def test_reference_and_counts(self):
        self.reference.write_text("{}")
        self.invalid("source split", self.reference)
        for key, value in [("flat_points", 1), ("final_seed_points", 9999),
                           ("final_seed_points", 400001), ("sfm_fallback_points", 3),
                           ("detail_points", True), ("raw_fused_points", 10)]:
            with self.subTest(key=key, value=value):
                m = copy.deepcopy(self.manifest)
                m["seed_stats"][key] = value
                self.write_manifest(m)
                self.invalid("count|stat|invalid")

    def test_duplicate_json_key(self):
        path = self.folder / "manifest.json"
        path.write_text('{"profile":"dense",' + path.read_text()[1:])
        self.invalid("duplicate JSON")

    def test_corrupted_digests(self):
        for path in (self.main, self.extra, self.cams / "tracks.npz"):
            with self.subTest(path=path):
                data = path.read_bytes()
                path.write_bytes(data[:-1])
                self.invalid("digest")
                path.write_bytes(data)

    def test_bad_layout(self):
        link = self.images / "2.png"
        target = link.resolve()
        link.unlink()
        link.write_bytes(target.read_bytes())
        self.invalid("symlink")
        link.unlink()
        link.symlink_to(self.images / "5.png")
        self.invalid("RGB")
        link.unlink()
        link.symlink_to(target)
        (self.images / "7.png").symlink_to(target)
        self.invalid("image set")
        (self.images / "7.png").unlink()
        (self.cams / "test.npy").touch()
        self.invalid("unexpected camera")

    def test_cameras(self):
        row = self.rows[0]
        for change, reason in [({"role": "test"}, "non-training"), ({"id": 7}, "IDs"),
                               ({"K_integer": row["K_colmap"]}, "half-pixel"),
                               ({"T_cw": np.zeros((4, 4)).tolist()}, "rigid"),
                               ({"width": 1}, "dimensions")]:
            with self.subTest(change=change):
                self.rows[0] = dict(row, **change)
                self.save()
                self.invalid(reason)

    def test_tracks(self):
        original = self.tracks
        for key, values, reason in [
                ("image_id", [2, 7], "non-training"), ("image_id", [5, 5], "only one"),
                ("keypoint", [-1, 0], "track values"), ("offsets", [0, 1], "offset"),
                ("xyz", [[0., 0., -1.]], "behind"), ("xy_colmap", [[1., 1.], [2., 2.]], "error")]:
            with self.subTest(key=key, values=values):
                self.tracks = dict(original, **{key: np.array(values, original[key].dtype)})
                self.save()
                self.invalid(reason)
        self.tracks = dict(original, image_id=np.array([2., 5.]))
        self.save()
        self.invalid("dtype")

    def test_ply_format(self):
        data = self.main.read_bytes()
        for bad in [data.replace(b"little", b"big"), data.replace(b"uchar red", b"float red"),
                    data.replace(b"nx\n", b"ny\n"), data[:-1], data + b"!", data[:10]]:
            with self.subTest(length=len(bad)):
                self.main.write_bytes(bad)
                self.sign()
                self.invalid("PLY")

    def test_ply_semantics(self):
        original = self.points
        for key, value, reason in [
                ("x", np.nan, "finite"), ("ny", np.inf, "finite"), ("nz", 0., "normal"),
                ("scale_t", 0., "scale"), ("scale_t", -1., "scale"), ("flat_flag", 2, "flag"),
                ("support_views", 1, "support"), ("support_views", 3, "support"),
                ("confidence", -.1, "confidence"), ("confidence", 1.1, "confidence"),
                ("z", -1., "behind"), ("x", 100., "outside")]:
            with self.subTest(key=key, value=value):
                self.points = original.copy()
                self.points[key] = value
                self.save()
                self.invalid(reason)

    def test_support_bits(self):
        self.support["packed"][0, 0] = 0
        self.save()
        self.invalid("bit counts")
        self.support["packed"][0, -1] |= 1
        self.save()
        self.invalid("padding")
        self.support["image_ids"][0] = 7
        self.save()
        self.invalid("support table")

    def test_fallback(self):
        self.fallback["z"] = 2.
        self.save()
        self.invalid("12 mm")
        self.fallback["z"] = 4.
        self.save()
        self.invalid("sparse track")

    def test_cli_rejects_under_optimization(self):
        self.points["flat_flag"][0] = 3
        self.save()
        cmd = [sys.executable, "-sOB", contract.__file__, str(self.folder)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("flat flag", json.loads(result.stderr)["reason"])


if __name__ == "__main__":
    unittest.main()
