"""Local CPU tests for the ACMMP -> COLMAP/surfel bridge."""
import csv
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import colmap_reader as colmap
import export_for_3dgs as bridge


def write_dmb(path, data):
    h, w = data.shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<4I", 1, h, w, 1 if data.ndim == 2 else data.shape[2]))
        np.asarray(data, dtype="<f4").tofile(f)


def write_ply(path, xyz, normals, colors):
    with path.open("wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(xyz):20d}\n".encode())
        for name in ("x", "y", "z", "nx", "ny", "nz"):
            f.write(f"property float {name}\n".encode())
        f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, normal, color in zip(xyz, normals, colors):
            f.write(struct.pack("<6f3B", *point, *normal, *color))


class SceneTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = self.root / "scene"
        self.maps = self.root / "dense"
        self.priors = self.root / "priors"
        self.out = self.root / "train"
        for p in (self.scene / "images", self.scene / "cams", self.maps, self.priors):
            p.mkdir(parents=True)
        self.K = np.array([[6.25, 0, 3.125], [0, 5.75, 2.625], [0, 0, 1]])
        self.T = np.array([[0, 0, 1, 0.125], [0, 1, 0, -0.25],
                           [-1, 0, 0, 3.125], [0, 0, 0, 1]], dtype=float)
        self.add_view(7, self.T, ".png")
        self.xyz = np.array([[0.125, 0, 0], [0.1, 0.25, -0.25], [0, 0, 0.5],
                             [-0.15, 0.3, 0]], np.float32)
        self.normals = np.array([[1, 0, 0], [0, 0, -1], [0, -1, 0], [0, 0, 1]], np.float32)
        self.rgb = np.array([[0, 255, 19], [242, 129, 99], [42, 1, 3], [8, 7, 6]], np.uint8)
        self.ply = self.maps / "ACMMP_model.ply"
        write_ply(self.ply, self.xyz, self.normals, self.rgb)
        self.src = self.maps / "2333_00000007"
        self.edge = self.priors / "00000007_edge.png"

    def add_view(self, vid, pose, ext):
        with (self.scene / "cams" / f"{vid:08d}_cam.txt").open("w") as f:
            print("extrinsic", file=f)
            np.savetxt(f, pose)
            print("\nintrinsic", file=f)
            np.savetxt(f, self.K)
            print("\n0.25 0.1 192 19.35", file=f)
        pixels = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
        self.assertTrue(cv2.imwrite(str(self.scene / "images" / f"{vid:08d}{ext}"), pixels))

    def run_export(self, *extra):
        args = ["--scene", self.scene, "--out", self.out, "--ply", self.ply, *extra]
        with redirect_stdout(io.StringIO()):
            bridge.main(list(map(str, args)))
        return json.loads((self.out / "export_manifest.json").read_text())

    def assert_rejected(self, message, *extra):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            self.run_export(*extra)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, err.getvalue())
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.glob(".acmmp-*")), [])

    def write_maps(self, depth, normal, cost):
        write_dmb(self.src / "depths_geom.dmb", depth)
        write_dmb(self.src / "normals.dmb", normal)
        write_dmb(self.src / "costs.dmb", cost)

    def read_map(self, name):
        return np.load(self.out / "supervision" / name / "00000007.npy", allow_pickle=False)

    def test_cli_colmap_binary_round_trip(self):
        second = np.diag([-1., -1., 1., 1.])
        second[:3, 3] = [-0.25, 0.125, 2]
        self.add_view(0, second, ".jpg")
        (self.scene / "pair.txt").write_text("2\n7\n1 0 10\n0\n1 7 20\n")
        subprocess.run([sys.executable, "-B", TOOLS / "export_for_3dgs.py", "--scene", "scene",
                        "--out", "train", "--ply", self.ply, "--init-gaussians"],
                       cwd=self.root, capture_output=True, check=True)
        self.assertTrue((self.out / "images").is_symlink())
        self.assertFalse((self.out / "supervision").exists())
        sparse = self.out / "sparse" / "0"
        self.assertTrue((self.out / "colmap" / "sparse" / "0").samefile(sparse))
        self.assertTrue((self.out / "points3D.ply").samefile(sparse / "points3D.ply"))
        cams = colmap.read_cameras_binary(sparse / "cameras.bin")
        images = colmap.read_images_binary(sparse / "images.bin")
        points = colmap.read_points3d_binary(sparse / "points3D.bin")
        self.assertEqual(set(cams), {1, 2})
        self.assertEqual(set(images), {1, 2})
        self.assertEqual(list(points), [1, 2, 3, 4])
        xyz = np.stack([p.xyz for p in points.values()])
        np.testing.assert_allclose(xyz, self.xyz, rtol=0, atol=1e-10)
        np.testing.assert_array_equal([p.rgb for p in points.values()], self.rgb)
        self.assertTrue(all(p.image_ids.size == 0 for p in points.values()))
        for i, (pose, name) in enumerate(((self.T, "00000007.png"), (second, "00000000.jpg")), 1):
            image = images[i]
            camera = cams[image.camera_id]
            self.assertEqual((camera.model, camera.width, camera.height), ("PINHOLE", 7, 5))
            self.assertEqual(image.name, name)
            self.assertEqual(image.xys.shape, (0, 2))
            self.assertTrue((self.out / "images" / name).samefile(self.scene / "images" / name))
            np.testing.assert_allclose(camera.params, [6.25, 5.75, 3.625, 3.125], rtol=0, atol=1e-12)
            np.testing.assert_allclose(image.qvec2rotmat(), pose[:3, :3], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(image.tvec, pose[:3, 3])
            # Project the read-back points in both conventions. A missing (or
            # double) half-pixel shift, T_wc, or xyzw ordering will all fail.
            expected = (self.xyz @ pose[:3, :3].T + pose[:3, 3]) @ self.K.T
            camera_xyz = xyz @ image.qvec2rotmat().T + image.tvec
            uv = camera_xyz[:, :2] / camera_xyz[:, 2:] * camera.params[:2] + camera.params[2:]
            np.testing.assert_allclose(uv - 0.5, expected[:, :2] / expected[:, 2:], atol=1e-9, rtol=0)
        np.testing.assert_allclose(images[1].qvec, np.array([1, 0, 1, 0]) / np.sqrt(2), atol=1e-12)
        ply = (sparse / "points3D.ply").read_bytes()
        self.assertEqual(ply.split(b"end_header\n")[1], self.ply.read_bytes().split(b"end_header\n")[1])
        with np.load(self.out / "init_gaussians.npz", allow_pickle=False) as init:
            np.testing.assert_array_equal(init["xyz"], xyz)
            np.testing.assert_array_equal(init["rgb"], self.rgb)
            np.testing.assert_array_equal(init["normals"], self.normals)
            np.testing.assert_allclose(init["s_normal"], 0.05 * init["s_tangent"])
            self.assertEqual(init["q_surfel"].shape, (len(xyz), 4))

    def test_copy_byte_identity_and_outdoor_scales(self):
        info = self.run_export("--image-mode", "copy", "--profile", "outdoor", "--init-gaussians")
        name = "00000007.png"
        image = self.out / "images" / name
        self.assertEqual(image.read_bytes(), (self.scene / "images" / name).read_bytes())
        self.assertFalse(image.samefile(self.scene / "images" / name))
        self.assertEqual(info["views"][0]["view_id"], 7)
        self.assertEqual(info["init_gaussians"]["flat_ratio"], 0.1)
        with np.load(self.out / "init_gaussians.npz") as init:
            np.testing.assert_allclose(init["s_normal"], 0.10 * init["s_tangent"])

    def test_scale_override_and_singleton_failure_are_atomic(self):
        self.assert_rejected("distinct points", "--target-points", 1, "--init-gaussians")
        info = self.run_export("--flat-ratio", .075, "--init-gaussians", "--target-points", 3)
        self.assertEqual(info["points"]["exported"], 3)
        with np.load(self.out / "init_gaussians.npz") as init:
            np.testing.assert_allclose(init["s_normal"], .075 * init["s_tangent"])

    def test_world_to_camera_confidence_edges_and_invalid_pixels(self):
        depth = np.full((5, 7), 4., np.float32)
        depth[0, :4] = [0, -1, np.nan, np.inf]
        normal = np.tile([2., 0, 0], (5, 7, 1))
        normal[1, :3] = [[0, 0, 0], [np.nan, 0, 0], [0, np.inf, 1]]
        cost = np.zeros_like(depth)
        cost[2] = [-1, 0, 0.35, 2, 8, np.nan, np.inf]
        self.write_maps(depth, normal, cost)
        edge = np.zeros_like(depth, np.uint8)
        edge[3, 3:5] = [1, 255]
        cv2.imwrite(str(self.edge), edge)
        info = self.run_export("--maps-dir", self.maps, "--priors-dir", self.priors)
        z, normals, conf = (self.read_map(k) for k in ("depths", "normals", "conf"))
        for array in (z, normals, conf):
            self.assertTrue(np.isfinite(array).all())
            self.assertEqual(array.dtype, np.float32)
        np.testing.assert_array_equal(z[0, :4], 0)
        np.testing.assert_array_equal(z[1:], 4)
        np.testing.assert_array_equal(normals[0, :4], 0)
        np.testing.assert_array_equal(normals[1, :3], 0)
        np.testing.assert_array_equal(normals[4, 0], [0, 0, -1])
        expected = np.ones_like(depth)
        expected[0, :4] = expected[1, :3] = expected[3, 3:5] = 0
        expected[2] = [1, 1, np.exp(-1), np.exp(-2 / .35), np.exp(-2 / .35), 0, 0]
        np.testing.assert_allclose(conf, expected, atol=1e-7, rtol=0)
        self.assertEqual(info["supervision"]["source_normal_frame"], "world")
        self.assertEqual(info["supervision"]["normal_frame"], "camera")
        self.assertEqual(info["views"][0]["edge_suppressed"], 2)
        self.assertEqual(info["views"][0]["valid_pixels"], np.count_nonzero(expected))

    def write_index(self, transform):
        fx, fy = self.K[0, 0] * 4 / 7, self.K[1, 1] * 3 / 5
        cx, cy = (self.K[0, 2] + .5) * 4 / 7 - .5, (self.K[1, 2] + .5) * 3 / 5 - .5
        with (self.maps / "views.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["view_id", "width", "height", "fx", "fy", "cx", "cy"]
                            + [f"T_cw_{i}" for i in range(16)])
            writer.writerow([7, 4, 3, fx, fy, cx, cy, *transform.flat])

    def test_resized_maps_native_grid_world_frame_and_pose_check(self):
        z = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
        self.write_maps(z, np.tile([0., 3., 4.], (3, 4, 1)), np.zeros_like(z))
        edge = np.zeros_like(z, dtype=np.uint8)
        edge[1, 2] = 255
        cv2.imwrite(str(self.edge), edge)
        bad = self.T.copy()
        bad[1, 3] += 0.01
        self.write_index(bad)
        self.assert_rejected("Camera mismatch", "--maps-dir", self.maps)
        self.assert_rejected("Camera mismatch")
        self.write_index(self.T)
        info = self.run_export("--maps-dir", self.maps, "--priors-dir", self.priors,
                               "--normal-frame", "world")
        y, x = np.ix_([0, 0, 1, 2, 2], [0, 0, 1, 2, 2, 3, 3])
        np.testing.assert_array_equal(self.read_map("depths"), z[y, x])
        np.testing.assert_array_equal(self.read_map("conf"), edge[y, x] == 0)
        np.testing.assert_allclose(self.read_map("normals"), np.tile([0., .6, .8], (5, 7, 1)))
        self.assertEqual(info["supervision"]["normal_frame"], "world")
        self.assertTrue(info["supervision"]["views_csv_checked"])
        self.assertEqual(info["views"][0]["map_size_wh"], [4, 3])
        self.assertEqual(info["supervision"]["applied_rotation"], "identity")

    def test_aligned_dimensions_and_csv_must_match_dmb(self):
        self.write_maps(np.ones((5, 4)), np.ones((5, 4, 3)), np.zeros((5, 4)))
        self.assert_rejected("Map size", "--maps-dir", self.maps)
        self.write_index(self.T)
        self.write_maps(np.ones((5, 7)), np.ones((5, 7, 3)), np.zeros((5, 7)))
        self.assert_rejected("Depth shape", "--maps-dir", self.maps)

    def test_two_views_optional_native_mask_and_auto_ply(self):
        self.add_view(42, np.eye(4), ".jpg")
        for vid in (7, 42):
            d = self.maps / f"2333_{vid:08d}"
            write_dmb(d / "depths_geom.dmb", np.full((3, 4), vid))
            write_dmb(d / "normals.dmb", np.tile([0., 0., -1.], (3, 4, 1)))
            write_dmb(d / "costs.dmb", np.zeros((3, 4)))
        edge = np.zeros((5, 7), np.uint8)
        edge[1, 3] = 255
        cv2.imwrite(str(self.edge), edge)
        with redirect_stdout(io.StringIO()):
            bridge.main(["--scene", str(self.scene), "--out", str(self.out),
                         "--maps-dir", str(self.maps), "--priors-dir", str(self.priors)])
        info = json.loads((self.out / "export_manifest.json").read_text())
        self.assertEqual([v["edge_mask"] for v in info["views"]], [True, False])
        np.testing.assert_array_equal(self.read_map("conf"), edge == 0)
        np.testing.assert_array_equal(self.read_map("normals")[0, 0], [-1, 0, 0])
        for k, expected in (("depths", 42), ("conf", 1)):
            np.testing.assert_array_equal(np.load(self.out / "supervision" / k / "00000042.npy"), expected)
        self.assertFalse((self.out / "init_gaussians.npz").exists())

    def test_depth_supported_tracks_are_reciprocal_and_reproject(self):
        second = self.T.copy()
        second[0, 3] -= 0.25
        self.add_view(42, second, ".jpg")
        # Points 1 and 2 share a pixel. Point 6 is behind the measured plane,
        # and point 7 is behind both cameras. Only the best visible hits qualify.
        camera = np.array([[0, 0, 2], [.01, 0, 2.015], [-.5, 0, 2], [.5, 0, 2],
                           [0, .5, 2], [0, -.5, 2.06], [0, 0, -2]])
        xyz = (camera - self.T[:3, 3]) @ self.T[:3, :3]
        write_ply(self.ply, xyz, np.tile([1, 0, 0], (7, 1)), np.full((7, 3), 255))
        for vid in (7, 42):
            d = self.maps / f"2333_{vid:08d}"
            write_dmb(d / "depths_geom.dmb", np.full((5, 7), 2.))
            write_dmb(d / "normals.dmb", np.tile([1., 0., 0.], (5, 7, 1)))
            cost = np.zeros((5, 7))
            if vid == 7:
                cost[4, 3] = 1.
            write_dmb(d / "costs.dmb", cost)
        edge = np.zeros((5, 7), np.uint8)
        edge[3, 5] = 255
        cv2.imwrite(str(self.edge), edge)
        info = self.run_export("--maps-dir", self.maps, "--priors-dir", self.priors, "--depth-tracks", 3)
        self.assertIn("Derived projections", info["tracks"])
        sparse = self.out / "sparse" / "0"
        images = colmap.read_images_binary(sparse / "images.bin")
        points = colmap.read_points3d_binary(sparse / "points3D.bin")
        np.testing.assert_array_equal(images[1].point3D_ids, [3, 1])
        np.testing.assert_array_equal(images[2].point3D_ids, [3, 4, 5])
        self.assertEqual(sum(len(p.image_ids) for p in points.values()), 5)
        for image in images.values():
            for idx, pid in enumerate(image.point3D_ids):
                point = points[pid]
                self.assertIn((image.id, idx), list(zip(point.image_ids, point.point2D_idxs)))
                pixel = self.K @ (image.qvec2rotmat() @ point.xyz + image.tvec)
                np.testing.assert_allclose(image.xys[idx], pixel[:2] / pixel[2] + .5, rtol=0, atol=1e-9)

    def test_requested_tracks_require_depth_evidence_for_each_image(self):
        self.assert_rejected("--maps-dir", "--depth-tracks", 5)
        self.write_maps(np.full((5, 7), 10.), np.ones((5, 7, 3)), np.zeros((5, 7)))
        self.assert_rejected("No depth-supported", "--maps-dir", self.maps, "--depth-tracks", 5)

    def test_bad_dmb_lengths_channels_and_shapes_leave_no_output(self):
        depth = np.ones((5, 7))
        self.write_maps(depth, np.ones((5, 7, 3)), depth)
        path = self.src / "costs.dmb"
        original = path.read_bytes()
        for data in (original[:9], original[:-1], original + b"X", b"\x02" + original[1:]):
            path.write_bytes(data)
            self.assert_rejected("DMB", "--maps-dir", self.maps)
        write_dmb(path, np.ones((5, 7, 3)))
        self.assert_rejected("DMB", "--maps-dir", self.maps)
        write_dmb(path, np.ones((5, 6)))
        self.assert_rejected("Mismatched", "--maps-dir", self.maps)
        path.write_bytes(original)
        cv2.imwrite(str(self.edge), np.ones((5, 8), np.uint8))
        self.assert_rejected("edge mask", "--maps-dir", self.maps, "--priors-dir", self.priors)
        path.unlink()
        self.assert_rejected("costs.dmb", "--maps-dir", self.maps)

    def test_bad_ply_no_overwrite_and_bad_options(self):
        original = self.ply.read_bytes()
        self.ply.write_bytes(original[:-1])
        self.assert_rejected("payload length")
        self.ply.write_bytes(original.replace(b"uchar red", b"uchar blue"))
        self.assert_rejected("ACMMP PLY")
        self.ply.write_bytes(original.replace(b"element vertex ", b"element vertex junk "))
        self.assert_rejected("ACMMP PLY")
        self.ply.write_bytes(original)
        self.assert_rejected("target-points", "--target-points", 0)
        self.assert_rejected("flat-ratio", "--flat-ratio", "nan")
        self.assert_rejected("--maps-dir", "--priors-dir", self.priors)
        self.run_export()
        before = (self.out / "export_manifest.json").read_bytes()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_export("--init-gaussians")
        self.assertEqual((self.out / "export_manifest.json").read_bytes(), before)
        self.assertFalse((self.out / "init_gaussians.npz").exists())

    def test_inactive_views_are_excluded_and_pose_must_be_rigid(self):
        reflected = self.T.copy()
        reflected[:3, 0] *= -1
        self.add_view(0, reflected, ".jpg")
        self.assert_rejected("T_cw")
        self.K[0, 1] = 1.
        self.add_view(0, self.T, ".jpg")
        self.assert_rejected("PINHOLE")
        pairs = self.scene / "pair.txt"
        pairs.write_text("2\n7\n0\n7\n0\n")
        self.assert_rejected("duplicate")
        pairs.write_text("1\n7\n0\n")
        self.run_export()
        self.assertEqual([p.name for p in (self.out / "images").iterdir()], ["00000007.png"])


def wall_pipe():
    """100k planar points and a 4,800-point pipe sampled at similar surface pitch."""
    x, y = np.meshgrid(np.arange(500) * .02 - 5, np.arange(200) * .02 - 2)
    wall = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    angle, y = np.meshgrid(np.arange(32) * np.pi / 16, np.linspace(-1.5, 1.5, 150))
    radial = np.column_stack((np.cos(angle.ravel()), np.zeros(y.size), np.sin(angle.ravel())))
    pipe = radial * .08 + [0, 0, .5]
    pipe[:, 1] = y.ravel()
    normals = np.vstack((np.tile([0., 0., 1.], (len(wall), 1)), radial))
    rgb = np.full((len(normals), 3), 255, np.uint8)
    rgb[len(wall):, 1:] = 0
    return bridge.Cloud(np.vstack((wall, pipe)).astype(np.float32), normals.astype(np.float32), rgb)


class GeometryTest(unittest.TestCase):
    def test_pipe_density_vs_uniform_random_and_flat_normals(self):
        cloud, counts = bridge.clean_cloud(wall_pipe())
        self.assertEqual(counts, {"input": 104800, "invalid": 0, "outliers": 0})
        target = 5000
        sampled = bridge.adaptive_downsample(cloud, target)
        self.assertEqual(len(sampled.xyz), target)
        pipe = sampled.xyz[:, 2] > .25
        rng = np.random.default_rng(53)
        label = cloud.xyz[:, 2] > .25
        random_counts = [np.count_nonzero(label[rng.choice(len(label), target, replace=False)])
                         for _ in range(32)]
        self.assertGreater(pipe.sum(), 4 * np.mean(random_counts))
        # Same spatial layout with all normals aligned isolates the curvature term.
        flat = bridge.Cloud(cloud.xyz, np.tile([0., 0., 1.], (len(cloud.xyz), 1)), cloud.rgb)
        uniform = bridge.adaptive_downsample(flat, target)
        self.assertGreater(pipe.sum(), 3 * np.count_nonzero(uniform.xyz[:, 2] > .25))
        np.testing.assert_array_equal(sampled.rgb[:, 1] == 0, pipe)
        np.testing.assert_allclose(np.linalg.norm(sampled.normals, axis=1), 1., atol=1e-6)
        radii = np.hypot(sampled.xyz[pipe, 0], sampled.xyz[pipe, 2] - .5)
        np.testing.assert_allclose(radii, .08, atol=.002)
        occupancy, _, _ = np.histogram2d(*sampled.xyz[~pipe, :2].T, bins=(25, 10))
        self.assertTrue((occupancy > 0).all())
        np.testing.assert_array_equal(bridge.adaptive_downsample(cloud, target).xyz, sampled.xyz)

    def test_noisy_flat_wall_does_not_exhaust_detail_budget(self):
        raw = wall_pipe()
        raw.normals += np.random.default_rng(42).normal(0, .15, size=raw.normals.shape)
        cloud, _ = bridge.clean_cloud(raw)
        sampled = bridge.adaptive_downsample(cloud, 5000)
        self.assertEqual(len(sampled.xyz), 5000)
        self.assertGreater(np.count_nonzero(sampled.xyz[:, 2] > .25), 4 * 5000 * 4800 / 104800)

    def test_nonfinite_zero_normal_and_isolated_points(self):
        x, y = np.mgrid[-5:6, -5:6]
        xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        xyz = np.vstack((xyz, [[100, 200, 300], [0, 0, 3], [np.nan, 0, 0], [0, 0, 0], [1, 0, 0]]))
        normals = np.tile([0., 0., 2.], (len(xyz), 1))
        normals[-4] *= -1
        normals[-2] = 0
        normals[-1, 1] = np.inf
        raw = bridge.Cloud(xyz.astype(np.float32), normals.astype(np.float32),
                           np.zeros(xyz.shape, np.uint8))
        cloud, stats = bridge.clean_cloud(raw)
        self.assertEqual((stats["invalid"], stats["outliers"]), (3, 2))
        np.testing.assert_array_equal(cloud.xyz, xyz[:-5])
        np.testing.assert_array_equal(cloud.normals[:, 2], 1)
        cloud.normals.fill(0)
        with self.assertRaisesRegex(ValueError, "nonzero normals"):
            bridge.clean_cloud(cloud)

    def test_extreme_budgets_centroid_rgb_and_normal_cancellation(self):
        cloud = bridge.Cloud(np.array([[1., 0, 0], [3., 2, 0]], np.float32),
                             np.array([[1., 0, 0], [0., 0, 1]], np.float32),
                             np.array([[6, 14, 100], [30, 214, 240]], np.uint8))
        self.assertIs(bridge.adaptive_downsample(cloud, 100), cloud)
        single = bridge.adaptive_downsample(cloud, 1)
        np.testing.assert_allclose(single.xyz[0], [2, 1, 0])
        np.testing.assert_allclose(single.normals[0], np.array([1, 0, 1]) / np.sqrt(2), atol=1e-6)
        np.testing.assert_array_equal(single.rgb[0], [18, 114, 170])
        cloud.normals[1] = -cloud.normals[0]
        self.assertAlmostEqual(np.linalg.norm(bridge.adaptive_downsample(cloud, 1).normals), 1.)

    def test_surfel_frames_poles_and_scaled_nearest_neighbors(self):
        rng = np.random.default_rng(4)
        normals = np.vstack((np.eye(3), -np.eye(3), [1e-10, -1e-8, -1], rng.normal(size=(1024, 3))))
        q = bridge.surfel_quaternions(normals)
        rotations = np.stack([colmap.qvec2rotmat(row) for row in q.astype(float)])
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1., rtol=0, atol=1e-6)
        np.testing.assert_allclose(rotations[:, :, 2], normals / np.linalg.norm(normals, axis=1)[:, None],
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(rotations.transpose(0, 2, 1) @ rotations,
                                   np.broadcast_to(np.eye(3), rotations.shape), rtol=0, atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(rotations), 1., rtol=0, atol=1e-6)
        xyz = rng.normal(size=(80, 3)).astype(np.float32)
        dist = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
        expected = .5 * np.median(np.sort(dist, axis=1)[:, 1:5], axis=1)
        np.testing.assert_allclose(bridge.tangent_radii(xyz), expected, atol=1e-6)
        np.testing.assert_allclose(bridge.tangent_radii(3 * xyz), 3 * expected, atol=1e-6)

    def test_coincident_neighbors_always_exclude_the_query_index(self):
        xyz = np.zeros((12, 3), np.float32)
        for _, ids, d2 in bridge.neighbors(xyz, 6):
            self.assertFalse((ids == np.arange(len(xyz))[:, None]).any())
            self.assertTrue(all(len(set(row)) == 6 for row in ids))
            np.testing.assert_array_equal(d2, 0)

    def test_repeated_centers_use_distinct_neighbors_without_reordering(self):
        xyz = np.array([[0., 0, 0], [2., 0, 0], [0., 0, 5]], np.float32)
        ids = [2, 2, 0, 1, 2, 0, 2, 0, 0, 1, 2, 0, 2, 1, 1, 1]
        radii = bridge.tangent_radii(xyz[ids])
        np.testing.assert_allclose(radii, bridge.tangent_radii(xyz)[ids])
        with self.assertRaisesRegex(ValueError, "distinct points"):
            bridge.tangent_radii(xyz[[0] * 8])

    def test_pose_conversion_arbitrary_axes_and_half_turns(self):
        rng = np.random.default_rng(18)
        q = rng.normal(size=(256, 4))
        q[:32, 0] = 0
        for row in q / np.linalg.norm(q, axis=1, keepdims=True):
            R = colmap.qvec2rotmat(row)
            result = bridge.rotation_to_qvec(R)
            self.assertGreaterEqual(result[0], 0)
            np.testing.assert_allclose(colmap.qvec2rotmat(result), R, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
