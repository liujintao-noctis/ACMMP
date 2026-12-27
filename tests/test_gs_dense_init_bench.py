# SPDX-License-Identifier: MIT
"""Local regression tests. Run with python3 -B tests/test_gs_dense_init_bench.py."""
import contextlib
import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import gs_dense_init_bench as gs


def camera(h=7, w=5):
    K = np.array([[5., 0, w/2], [0, 5., h/2], [0, 0, 1.]])
    depth = np.full((h, w), 2.)
    rgb = np.zeros((h, w, 3))
    return gs.View("test", K, np.eye(4), rgb, depth, rgb + [0., 0., -1.],
                   np.ones_like(depth), np.zeros_like(depth, bool))


def splats():
    return [np.array([[.10, .20, 2.05], [-.17, .10, 2.45]]),
            np.array([[.92, .10, .10, .02], [.90, .17, .30, .23]]),
            np.array([[.52, .43, .21], [.45, .61, .20]]),
            np.array([.8, .7]), np.array([[.7, .5, .2], [.8, .4, .07]])]


def scalar_render(args, primitive, mode):
    r = gs.render_ref(*args, camera(), (.15, .16, .13), primitive, mode)
    return r.rgb.sum() + .45*r.depth.sum() + .04*r.normal.sum() + .07*r.alpha.sum()


def finite_differences(function, arrays):
    """Independent central differences; includes every element of every block."""
    variables = [gs._Var(a.copy()) for a in arrays]
    result = function(variables)
    result.backward()
    np.testing.assert_allclose(result.value, function(arrays), atol=1e-11)
    for a, v in zip(arrays, variables):
        grad = np.empty_like(a)
        for index in np.ndindex(a.shape):
            old = a[index]
            a[index] = old + 1e-6
            plus = function(arrays)
            a[index] = old - 1e-6
            minus = function(arrays)
            a[index] = old
            grad[index] = (plus-minus)/2e-6
        np.testing.assert_allclose(v.grad, grad, atol=2e-7, rtol=2e-5)


class ProjectionTest(unittest.TestCase):
    def test_quaternion_and_covariance(self):
        _, q, scale, _, _ = splats()
        for rotation, cov, s in zip(gs.quaternion_matrix(q), gs.covariance(q, scale), scale):
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(rotation), 1.)
            np.testing.assert_allclose(np.linalg.eigvalsh(cov), np.sort(s*s))
        np.testing.assert_allclose(gs.covariance(-q, scale), gs.covariance(q, scale))
        normals = gs.unit(np.array([[0., 0., -1.], [.35, .65, -.8], [0., 0., 1.]]))
        np.testing.assert_allclose(gs.quaternion_matrix(gs.align_z(normals))[:, :, 2],
                                   normals, atol=1e-8)
        weights = np.arange(18).reshape(2, 3, 3)
        finite_differences(lambda p: (gs.covariance(*p)*weights).sum(), [q, scale])
        finite_differences(lambda p: (gs.quaternion_matrix(p[0])*weights).sum(), [q])

    def test_anisotropic_perspective_jacobian(self):
        p = np.array([[.2, -.3, 2.]])
        S = np.diag([.02, .04, .08])[None]
        K = camera().K
        u, v, C = gs.project_gaussians(p, S, K)
        self.assertAlmostEqual(u.item(), 3.)
        self.assertAlmostEqual(v.item(), 2.75)
        J = np.array([[2.5, 0, -.25], [0, 2.5, .375]])
        np.testing.assert_allclose(C[0], J@S[0]@J.T + gs.EPS2D*np.eye(2))

    def test_alpha_occlusion_depth_and_median(self):
        means = np.array([[0., 0., 4.], [0., 0., 2.]])  # reversed input order
        args = (means, np.tile([1., 0., 0., 0.], (2, 1)),
                np.tile([.4, .4, .1], (2, 1)), np.array([.8, .6]),
                np.array([[0., 0., 1.], [1., 0., 0.]]), camera(), (0., 1., 0.))
        for primitive in ("2dgs", "3dgs"):
            r = gs.render_ref(*args, primitive)
            np.testing.assert_allclose(r.rgb[3, 2], [.6, .08, .32])
            np.testing.assert_allclose(r.normal[3, 2], [0., 0., -1.], atol=1e-9)
            self.assertAlmostEqual(r.alpha[3, 2], .92)
            self.assertAlmostEqual(r.depth[3, 2], (2*.6 + 4*.32)/.92)
            median = gs.render_ref(*args, primitive, "median")
            self.assertAlmostEqual(median.depth[3, 2], 2.)
            np.testing.assert_allclose(r.rgb, median.rgb)

    def test_tilted_disc_and_behind_camera(self):
        args = [np.array([[0., 0., 2.]]), gs.align_z(np.array([[.6, 0., -.8]])),
                np.array([[.9, .9, .012]]), np.array([.8]), np.array([[1., 0., .2]]),
                camera(), (.01, .02, .03)]
        disc = gs.render_ref(*args, "2dgs")
        self.assertAlmostEqual(disc.depth[3, 3], 1.6/(.8-.6/5))
        np.testing.assert_allclose(disc.normal[3, 3], [.6, 0., -.8], atol=1e-8)
        self.assertAlmostEqual(gs.render_ref(*args).depth[3, 3], 2.)
        args[0][0, 2] = -2.
        empty = gs.render_ref(*args)
        np.testing.assert_allclose(empty.rgb, np.zeros_like(empty.rgb) + args[-1])
        self.assertEqual(empty.alpha.sum(), 0.)
        self.assertEqual(empty.depth.sum(), 0.)

    def test_intersecting_discs_change_order_inside_a_tile(self):
        # The red disc is closer at the image centre, but farther on its right.
        args = [np.array([[0., 0., 2.], [0., 0., 2.1]]),
                gs.align_z(np.array([[.6, 0., -.8], [0., 0., -1.]])),
                np.tile([1., 1., .02], (2, 1)), np.array([.96, .96]),
                np.array([[1., 0., 0.], [0., 0., 1.]])]
        r = gs.render_ref(*args, camera(), (0., 0., 0.), "2dgs", "median")
        self.assertAlmostEqual(r.depth[3, 2], 2.)
        self.assertAlmostEqual(r.depth[3, 3], 2.1)
        self.assertGreater(r.rgb[3, 2, 0], r.rgb[3, 2, 2])
        self.assertGreater(r.rgb[3, 3, 2], r.rgb[3, 3, 0])

    def test_reference_render_preserves_input_precision(self):
        for dtype in (np.float32, np.float64):
            args = [x.astype(dtype) for x in splats()]
            for primitive in ("3dgs", "2dgs"):
                result = gs.render_ref(*args, camera(), (.1, .2, .3), primitive)
                for a in (result.rgb, result.depth, result.normal, result.alpha):
                    self.assertEqual(a.dtype, dtype)

    def test_full_rasterizer_gradients(self):
        for primitive in ("3dgs", "2dgs"):
            for mode in ("expected", "median"):
                with self.subTest(primitive=primitive, mode=mode):
                    finite_differences(lambda args: scalar_render(args, primitive, mode), splats())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_pytorch_matches_numpy_and_gradcheck(self):
        import torch
        gs.resolve_engine("torch_ref", "torch", "cpu")
        torch.set_num_threads(1)
        for primitive in ("3dgs", "2dgs"):
            for mode in ("expected", "median"):
                values = [torch.tensor(a, requires_grad=True) for a in splats()]
                def fn(*p):
                    return scalar_render(p, primitive, mode)
                self.assertTrue(torch.autograd.gradcheck(fn, tuple(values), eps=1e-6, atol=2e-6))
                result = fn(*values)
                result.backward()
                variables = [gs._Var(a) for a in splats()]
                ref = scalar_render(variables, primitive, mode)
                ref.backward()
                self.assertAlmostEqual(ref.value, result.item(), places=8)
                for v, x in zip(variables, values):
                    np.testing.assert_allclose(x.grad.numpy(), v.grad, atol=1e-7)
        for profile in gs.PROFILES:
            report = gs.benchmark(gs.Options(steps=4, engine="torch"), 16, (profile,))
            self.assertEqual(len(report["results"]), 4)

    @unittest.skipUnless(importlib.util.find_spec("gsplat") and importlib.util.find_spec("torch"),
                         "gsplat or PyTorch unavailable")
    def test_native_gsplat_forward_and_backward(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        gs.resolve_engine("gsplat", "torch", "cuda")
        for primitive in ("3dgs", "2dgs"):
            for depth in ("expected", "median"):
                args = [torch.tensor(a, dtype=torch.float32, device="cuda", requires_grad=True)
                        for a in splats()]
                out = gs.render_gsplat(*args, camera(), (0., 0., 0.), primitive, depth)
                self.assertEqual(out.depth.shape, (7, 5))
                loss = out.rgb.sum() + out.depth.sum() + out.normal.sum()
                loss.backward()
                self.assertTrue(all(a.grad is not None and torch.isfinite(a.grad).all() for a in args))
                self.assertGreater(float(out.alpha.max()), .5)


def loss_for_view(pred, view, profile, step, steps):
    g = gs.prepare_geometry(view, profile, pred.depth)
    return gs.geometry_loss(pred, g, profile, step, steps)


class GeometryTest(unittest.TestCase):
    def test_annealing_and_profile(self):
        s = [gs.anneal(i, 100) for i in range(100)]
        self.assertEqual(s[0], 1.)
        self.assertAlmostEqual(s[-1], .06)
        self.assertTrue(np.all(np.diff(s) <= 0))
        self.assertGreater(gs.PROFILES["indoor"].plane, gs.PROFILES["outdoor"].plane)
        self.assertGreater(gs.PROFILES["indoor"].normal, gs.PROFILES["outdoor"].normal)

    def test_edge_sky_invalid_and_zero_support(self):
        v = camera(8, 10)
        v.depth[:, 5:] = 4.
        v.depth[2, 2] = np.nan
        v.normal[6, 7] = np.nan
        v.conf[5, 1] = 0.
        v.sky[0, :] = True  # even if supplied with positive depth and confidence
        p = gs.PROFILES["outdoor"]
        dw, nw = gs.geometry_weights(v, p)
        self.assertFalse(dw[:, 4:6].any())
        self.assertFalse(dw[0].any())
        self.assertEqual(dw[2, 2] + dw[5, 1] + nw[6, 7], 0.)
        self.assertEqual(dw[6, 7], 1.)
        self.assertGreater(nw.sum(), 0.)
        z = np.nan_to_num(v.depth.copy())
        z[dw == 0] += 100.
        n = np.nan_to_num(v.normal.copy())
        n[nw == 0] = [0., 0., 1.]
        pred = gs.Render(None, z, n, None)
        self.assertAlmostEqual(loss_for_view(pred, v, p, 0, 10), 0., places=8)
        v.sky[:] = True
        self.assertEqual(loss_for_view(pred, v, p, 0, 10), 0.)

    def test_continuous_slope_is_not_a_depth_step(self):
        v = camera(6, 7)
        v.normal[:] = gs.unit(np.array([.9, 0., -1.]))
        rays = gs.pixel_rays(v.K, *v.depth.shape)
        v.depth[:] = 2. / (1. - .9*rays[..., 0])
        self.assertTrue(np.all(np.diff(v.depth, axis=1) > .055*v.depth[:, :-1]))
        profile = gs.PROFILES["outdoor"]
        dw, _ = gs.geometry_weights(v, profile)
        np.testing.assert_array_equal(dw, 1.)
        v.depth[:, 4:] += 2.
        dw, _ = gs.geometry_weights(v, profile)
        self.assertFalse(dw[:, 3:5].any())
        self.assertTrue(dw[:, :3].all())

    def test_confidence_cosine_plane_and_gradients(self):
        v = camera(4, 5)
        v.conf[1, 1] = .1
        p = gs.PROFILES["indoor"]
        a = gs.Render(None, v.depth.copy(), v.normal.copy(), None)
        a.normal[1, 1] = [1., 0., 0.]
        low = loss_for_view(a, v, p, 0, 20)
        a.normal[1, 1] = v.normal[1, 1]
        a.normal[1, 2] = [1., 0., 0.]
        self.assertAlmostEqual(loss_for_view(a, v, p, 0, 20)/low, 10., places=7)
        self.assertAlmostEqual(loss_for_view(a, v, p, 19, 20)/low, .6, places=7)
        a.depth[:, 2] += .02
        finite_differences(lambda x: loss_for_view(gs.Render(None, *x, None), v, p, 3, 21),
                           [a.depth, a.normal])
        flat = gs.Render(None, v.depth+.02, v.normal, None)
        alternating = flat.depth.copy()
        alternating[:, ::2] -= .04
        ripple = gs.Render(None, alternating, v.normal, None)
        self.assertGreater(loss_for_view(ripple, v, p, 0, 20),
                           loss_for_view(flat, v, p, 0, 20))

    def test_metrics_do_not_discard_misses_or_include_sky(self):
        v = camera(4, 5)
        v.sky[0] = True
        v.wall = ~v.sky
        pred = gs.Render(v.rgb+.1, v.depth.copy(), v.normal.copy(), np.ones_like(v.depth))
        pred.depth[v.sky] = 100.
        pred.alpha[1, 1] = 0.
        m = gs.metrics([(v, pred)])
        self.assertAlmostEqual(m["depth_rmse_cm"], 200/np.sqrt(15))
        self.assertAlmostEqual(m["wall_mae_cm"], 200/15)
        self.assertAlmostEqual(m["lt2cm_pct"], 100*14/15)
        self.assertAlmostEqual(m["psnr_db"], 20.)
        self.assertAlmostEqual(m["l1"], .1)
        self.assertAlmostEqual(m["ssim"], .0001/.0101)
        self.assertAlmostEqual(gs.ssim(v.rgb, v.rgb), 1.)
        v.sky[:] = True
        m = gs.metrics([(v, pred)])
        for key in ("depth_rmse_cm", "lt2cm_pct", "wall_mae_cm", "normal_median_deg"):
            self.assertIsNone(m[key])


class BenchmarkTest(unittest.TestCase):
    def test_scenes_backproject_and_use_train_only(self):
        for profile in gs.PROFILES:
            train, held = gs.synthetic_views(profile, width=32)
            self.assertEqual((len(train), len(held)), (6, 2))
            self.assertFalse({v.name for v in train} & {v.name for v in held})
            self.assertEqual(len({v.w2c.tobytes() for v in train+held}), 8)
            for v in held:
                rays = gs.pixel_rays(v.K, *v.depth.shape)
                xyz = (v.depth[..., None]*rays - v.w2c[:3, 3]) @ v.w2c[:3, :3]
                self.assertLess(gs.surface_distance(xyz[~v.sky], profile).max(), 2e-6)
                np.testing.assert_allclose(np.linalg.norm(v.normal[~v.sky], axis=1), 1., atol=1e-6)
                if profile == "outdoor":
                    self.assertGreater(v.sky.mean(), .1)
                    self.assertFalse(v.depth[v.sky].any() or v.conf[v.sky].any())
                else:
                    self.assertGreater(v.wall.mean(), .6)
            clouds = gs.synthetic_clouds(train, profile, 42)
            n = len(clouds["v3"].xyz)
            self.assertLess(len(clouds["sparse"].xyz), n)
            self.assertEqual(len(clouds["noisy"].xyz), n)
            self.assertIs(clouds["v3"], clouds["v3_geo"])
            params = gs.initialise(clouds["v3"], "v3", len(train), gs.PROFILES[profile], gs.Options())
            s = np.exp(params["log_scales"])
            self.assertTrue(np.all(s[:, 2] < .12*s[:, 0]))
            np.testing.assert_allclose(gs.quaternion_matrix(params["quats"])[:, :, 2],
                                       clouds["v3"].normal, atol=2e-5)
            held[0].depth[:] = 1e6
            held[0].rgb[:] = np.nan
            rerun = gs.synthetic_clouds(train, profile, 42)
            for arm in gs.ARMS:
                np.testing.assert_array_equal(clouds[arm].xyz, rerun[arm].xyz)
                np.testing.assert_array_equal(clouds[arm].rgb, rerun[arm].rgb)

    def test_high_curvature_splits_voxels(self):
        xyz = np.array([[.1, .1, .1], [.7, .1, .1], [.1, .6, .1], [.7, .7, .1]])
        n = np.tile([0., 0., 1.], (4, 1))
        flat = gs.adaptive_cloud(xyz, xyz, n, 1., 10, 42)
        n[:2] = [0., 1., 0.]
        curved = gs.adaptive_cloud(xyz, xyz, n, 1., 10, 42)
        self.assertEqual(len(flat.xyz), 1)
        self.assertEqual(len(curved.xyz), 4)
        self.assertLess(curved.scale.max(), flat.scale.min())
        fitted = gs.adaptive_cloud(xyz, xyz, np.zeros_like(n), 1., 10, 42)
        self.assertAlmostEqual(abs(fitted.normal[0, 2]), 1.)
        # A standard PLY can have only one sample per voxel and no normals.
        sparse = gs.adaptive_cloud(xyz, xyz, np.zeros_like(n), .01, 10, 42)
        np.testing.assert_allclose(abs(sparse.normal[:, 2]), 1., atol=1e-6)
        with self.assertRaisesRegex(ValueError, "extent"):
            gs.adaptive_cloud(xyz, xyz, n, 1.e-25, 10, 42)

    def test_no_supervision_is_not_reported_as_supervised_training(self):
        train, _ = gs.synthetic_views("outdoor", width=20)
        clouds = gs.synthetic_clouds(train, "outdoor", 42)
        for v in train:
            v.sky[:] = True
        with self.assertRaisesRegex(ValueError, "no valid depth or normal"):
            gs.train_model(train, clouds["v3_geo"], gs.PROFILES["outdoor"], "v3_geo",
                           gs.Options(steps=2))

    def test_composed_training_loss_matches_central_differences(self):
        c = camera()
        profile = gs.PROFILES["indoor"]
        means, q, scales, alpha, rgb = splats()
        names = ("means", "quats", "log_scales", "opacity", "logits", "exposure")
        arrays = [means, q, np.log(scales), gs.logit(alpha), gs.logit(rgb),
                  np.array([[0., 0.], [.04, -.01]])]
        target = gs.prepare_geometry(c, profile, c.depth)

        def loss(args):
            params = dict(zip(names, args))
            pred = gs.render(params, c, profile, gs.Options())
            return gs.objective(params, pred, c.rgb, 1, profile, 1, 20, target)

        finite_differences(loss, arrays)

    def test_adam_bounds_splits_and_prunes_with_state(self):
        cloud = gs.Cloud(np.zeros((4, 3)), np.full((4, 3), .4), np.tile([0., 0., 1.], (4, 1)),
                         np.full(4, .05))
        profile = gs.PROFILES["indoor"]
        p = gs.initialise(cloud, "v3", 2, profile, gs.Options())
        adam = gs.Adam(p, profile)
        p["exposure"][:] = [[20., -20.], [-20., 20.]]
        p["log_scales"][0] = [40., -40., -40.]
        adam.update({k: np.ones_like(a) for k, a in p.items()}, 0, 10)
        np.testing.assert_array_equal(p["exposure"][0], [0., 0.])
        np.testing.assert_allclose(p["exposure"][1], [-.12, .055])
        self.assertLessEqual(abs(p["log_scales"]-adam.anchor).max(), 1.10001)
        p["opacity"][1] = -7.
        adam.score[2] = 10.
        parent, survivor = p["means"][2].copy(), adam.first["means"][0].copy()
        self.assertEqual(adam.refine(4, "3dgs"), (1, 1))
        self.assertEqual(len(p["means"]), 4)
        np.testing.assert_allclose(p["means"][-2:].mean(0), parent, atol=1e-7)
        self.assertGreater(np.linalg.norm(p["means"][-1]-p["means"][-2]), .01)
        np.testing.assert_array_equal(adam.first["means"][0], survivor)
        np.testing.assert_array_equal(adam.first["means"][-2:], np.zeros((2, 3)))
        self.assertEqual(adam.refine(4, "3dgs")[0], 0)

    def test_eight_real_optimizations_and_reproducibility(self):
        for primitive, depth in (("3dgs", "expected"), ("2dgs", "median")):
            opt = gs.Options(primitive=primitive, depth_mode=depth, steps=8, seed=17)
            report = gs.benchmark(opt, 20)
            self.assertEqual(len(report["results"]), 8)
            for profile in gs.PROFILES:
                rows = [r for r in report["results"] if r["profile"] == profile]
                self.assertEqual([r["arm"] for r in rows], list(gs.ARMS))
                self.assertEqual(len({r["schedule_sha256"] for r in rows}), 1)
                self.assertEqual(len({r["valid_pixels"] for r in rows}), 1)
                self.assertEqual(rows[2]["initial_sha256"], rows[3]["initial_sha256"])
                self.assertNotEqual(rows[2]["final_sha256"], rows[3]["final_sha256"])
                self.assertTrue(.15 < rows[1]["injected_outliers"]/rows[1]["initial_count"] < .20)
                for row in rows:
                    self.assertEqual(row["steps"], opt.steps)
                    self.assertEqual(row["depth_samples"] > 0, row["arm"] == "v3_geo")
                    self.assertEqual(row["normal_samples"] > 0, row["arm"] == "v3_geo")
                    self.assertNotEqual(row["initial_sha256"], row["final_sha256"])
                    self.assertGreater(row["train_seconds"], 0.)
                    self.assertGreater(row["split"], 0)
                    self.assertEqual(row["initial_count"]+row["split"]-row["pruned"], row["count"])
                    self.assertEqual(row["wall_mae_cm"] is None, profile == "outdoor")
                    for k in ("psnr_db", "ssim", "l1", "depth_rmse_cm", "normal_median_deg",
                              "lt2cm_pct", "floater_pct", "last_window_loss"):
                        self.assertTrue(np.isfinite(row[k]))
            if primitive == "3dgs":
                repeated = gs.benchmark(opt, 20)
                for a, b in zip(report["results"], repeated["results"]):
                    a.pop("train_seconds")
                    b.pop("train_seconds")
                    self.assertEqual(a, b)


class InputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/"sparse"/"0"
        self.folder.mkdir(parents=True)

    def test_colmap_binary_and_scale(self):
        (self.folder/"cameras.bin").write_bytes(struct.pack("<QIiQQ3d", 1, 7, 0, 8, 6, 6., 4., 3.))
        with (self.folder/"images.bin").open("wb") as f:
            f.write(struct.pack("<Q", 2))
            for i in (2, 1):
                f.write(struct.pack("<I7dI", i, 1., 0., 0., 0., 1., 2., 3., 7))
                f.write(f"path/帧 {i}.png".encode() + b"\0" + struct.pack("<Qddq", 1, .5, 3., 42))
        (self.folder/"points3D.bin").write_bytes(
            struct.pack("<QQ3d3BdQii", 1, 42, 1., 2., 3., 20, 255, 0, .1, 1, 1, 0))
        cameras = gs.read_colmap(self.folder, .5)
        self.assertEqual(cameras[0].name, "path/帧 1.png")
        np.testing.assert_array_equal(cameras[0].w2c[:3, 3], [.5, 1., 1.5])
        np.testing.assert_array_equal(cameras[1].K.diagonal(), [6., 6., 1.])
        xyz, rgb = gs.read_sparse(self.folder)
        np.testing.assert_array_equal(xyz, [[1., 2., 3.]])
        np.testing.assert_allclose(rgb, [[20/255., 1., 0.]])
        for name, load in (("images.bin", gs.read_colmap), ("points3D.bin", gs.read_sparse)):
            path = self.folder / name
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "truncated COLMAP track"):
                load(self.folder)

    def test_rejects_zero_camera_size_and_truncated_image_record(self):
        (self.folder/"cameras.txt").write_text("7 PINHOLE 8 0 6 6 4 3\n")
        path = self.folder/"images.txt"
        header = "1 1 0 0 0 0 0 0 7 frame.png\n"
        path.write_text(header + "\n")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            gs.read_colmap(self.folder)
        path.write_text(header)
        with self.assertRaisesRegex(ValueError, "image record"):
            gs.read_colmap(self.folder)

    def test_ply_ascii_and_binary(self):
        for fmt, endian in (("ascii", None), ("binary_little_endian", "<"), ("binary_big_endian", ">")):
            path = self.root/"points3D.ply"
            props = ("float x", "float y", "float z", "uchar blue", "uchar red",
                     "uchar green", "float nx", "float ny", "float nz", "float confidence")
            with path.open("wb") as f:
                f.write(f"ply\nformat {fmt} 1.0\nelement vertex 3\n".encode())
                f.writelines(f"property {field}\n".encode() for field in props)
                f.write(b"end_header\n")
                for i in range(3):
                    row = (i, 2, 3, 255, 0, 128, 0, 0, -1, .8)
                    if endian:
                        f.write(struct.pack(endian+"3f3B4f", *row))
                    else:
                        f.write((" ".join(map(str, row)) + "\n").encode())
            xyz, rgb, normals = gs.read_ply(path, 2, 0)
            self.assertEqual(xyz.shape, (2, 3))
            np.testing.assert_allclose(rgb[0], [0., 128/255., 1.])
            np.testing.assert_array_equal(normals[1], [0., 0., -1.])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
    def test_scene_roundtrip_and_train_only_maps(self):
        import cv2
        (self.folder/"cameras.txt").write_text("17 PINHOLE 16 12 15 15 8 6\n")
        (self.folder/"images.txt").write_text("".join(
            f"{i} 1 0 0 0 {i*.01} 0 0 17 sub/frame {i}.png\n\n" for i in range(3)))
        (self.root/"images"/"sub").mkdir(parents=True)
        for kind in ("depths", "conf", "normals", "sky"):
            (self.root/"supervision"/kind/"sub").mkdir(parents=True)
        for i in range(3):
            img_path = self.root/"images"/"sub"/f"frame {i}.png"
            self.assertTrue(cv2.imwrite(str(img_path), np.full((12, 16, 3), (22, 110, 200), np.uint8)))
            if i == 0:
                continue  # no supervision required on test images
            folder = self.root/"supervision"
            np.save(folder/"normals"/"sub"/f"frame {i}.npy", np.tile([0., 0., 1.], (6, 8, 1)))
            cv2.imwrite(str(folder/"depths"/"sub"/f"frame {i}.png"), np.full((12, 16), 2000, np.uint16))
            sky = np.zeros((12, 16), np.uint8)
            sky[:2] = 255
            cv2.imwrite(str(folder/"sky"/"sub"/f"frame {i}.png"), sky)
            with (folder/"conf"/"sub"/f"frame {i}.png.dmb").open("wb") as f:
                f.write(struct.pack("<4i", 1, 12, 16, 1))
                np.full((12, 16), .8, "<f4").tofile(f)
        path = self.root/"points3D.ply"
        path.write_text("ply\nformat ascii 1.0\nelement vertex 4\n"
                        "property float x\nproperty float y\nproperty float z\n"
                        "property float nx\nproperty float ny\nproperty float nz\n"
                        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                        + "".join(f"{x} {y} 2 0 0 -1 200 110 22\n" for x in (-.2, .2) for y in (-.2, .2)))
        cams = gs.read_colmap(self.folder)
        v = gs.load_view(self.root, cams[1], 8, "camera", 1., True)
        np.testing.assert_allclose(v.rgb[1, 2], np.array([200, 110, 22])/255.)
        np.testing.assert_allclose(v.normal[1, 2], [0., 0., -1.])
        self.assertAlmostEqual(v.depth[1, 2], 2.)
        self.assertEqual(v.depth[0, 2], 0.)
        self.assertAlmostEqual(v.conf[2, 3], .8)
        self.assertAlmostEqual(v.K[0, 0], 7.5)
        with self.assertRaises(FileNotFoundError):
            gs.load_view(self.root, cams[0], 8, "camera", 1., True)
        output = self.root/"trained"
        args = ["--mode", "train", "--data", str(self.root), "--voxel-size", ".26",
                "--steps", "5", "--output", str(output), "--ref-engine", "numpy", "--log-every", "0"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            gs.main(args)
            with self.assertRaises(SystemExit):
                gs.main(args)
        report = json.loads((output/"metrics.json").read_text())
        self.assertEqual(report["splits"]["test"], [cams[0].name])
        self.assertIsNone(report["results"][0]["depth_rmse_cm"])
        with np.load(output/"model.npz", allow_pickle=False) as model:
            self.assertEqual(gs.digest(model), report["results"][0]["final_sha256"])
            self.assertEqual(model["exposure"].shape, (2, 2))
            pred = gs.render(model, gs.load_view(self.root, cams[0], 96, "camera", 1., False),
                             gs.PROFILES["indoor"], gs.Options())
            np.testing.assert_allclose(gs.metrics([(gs.load_view(self.root, cams[0], 96, "camera",
                                                                 1., False), pred)])["psnr_db"],
                                       report["results"][0]["psnr_db"])

    def test_distorted_camera_and_gpu_fallback_rejected(self):
        (self.folder/"cameras.txt").write_text("4 RADIAL 16 12 15 8 6 .1 .1\n")
        with self.assertRaisesRegex(ValueError, "undistort"):
            gs.read_colmap(self.folder)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            gs.resolve_engine("gsplat", "auto", "cpu")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            gs.resolve_engine("torch_ref", "numpy", "cuda")


if __name__ == "__main__":
    unittest.main()
