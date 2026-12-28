"""CPU regressions for prior alignment, geometry and streaming I/O. No GT."""
import argparse
import importlib.util
import struct
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import generate_priors as gp


def options(mode="da3_analytic", *extra):
    return gp.parse_args(["--scene", "scene", "--out", "output", "--mode", mode, *extra])


def make_view(src=(160, 120), dst=(160, 120)):
    K = np.array([[170., 0., 74.2], [0., 158., 61.4], [0., 0., 1.]])
    return gp.View(7, Path("00000007.jpg"), K, np.eye(4), 0.2, 15., src, dst)


class LocalAffineTest(unittest.TestCase):
    def test_tiled_grid_matches_full_endpoint_interpolation_bytes(self):
        rng = np.random.default_rng(538)
        for size in ((1, 1), (19, 128), (123, 259), (161, 77)):
            w, h = size
            for nx, ny in ((4, 3), (7, 8)):
                field = rng.standard_normal((ny, nx)).astype(np.float32)
                i, u = gp._axis_weights(np.arange(w), w, nx)
                j, v = gp._axis_weights(np.arange(h), h, ny)
                u, v = u.astype(np.float32), v.astype(np.float32)[:, None]
                rows = field[:, i] * (1 - u) + field[:, i + 1] * u
                full = rows[j] * (1 - v) + rows[j + 1] * v
                self.assertEqual(gp._expand_grid(field, size).tobytes(), full.tobytes())

    def test_dense_window_tiles_preserve_pivots_masks_and_sparse_arithmetic(self):
        rng = np.random.default_rng(163)
        for count in (1, 2, 5):
            windows = []
            for _ in range(count):
                depth = rng.uniform(.98, 1.02, (99, 53)).astype(np.float32)
                weight = rng.random(depth.shape, dtype=np.float32)
                weight[::17] = 0
                weight[31:34] = 1
                windows.append((depth, weight))
            # Flat validation vectors use the original full-array reduction.
            flat = gp._fuse_aligned([(d.ravel(), w.ravel()) for d, w in windows])
            actual = gp._fuse_aligned(windows)
            for dense, expected in zip(actual, flat):
                self.assertEqual(dense.shape, depth.shape)
                self.assertEqual(dense.tobytes(), expected.tobytes())

    def test_warp_outliers_and_unseen_points(self):
        rng = np.random.default_rng(22)
        w, h = 321, 241
        y, x = np.mgrid[:h, :w]
        u, v = x / (w - 1), y / (h - 1)
        pred = rng.uniform(0.5, 3.5, x.shape).astype(np.float32)
        # Includes a cross term and a change of slope at a grid line.
        scale = 1.6 + 0.4*u - 0.25*v + 0.12*u*v
        shift = 0.18 + 0.22*abs(v - 0.5) - 0.13*u
        truth = scale * pred + shift
        sampled = rng.choice(x.size, 4200, replace=False)
        train, heldout = sampled[:3200], sampled[3200:]
        p = pred.flat[train]
        z = truth.flat[train] + rng.normal(0, 0.004, len(train))
        z[::7] *= 3.5
        z[1::17] *= 0.25
        model = gp.fit_local_affine(p, z, x.flat[train], y.flat[train], (w, h))
        self.assertEqual(model.field.shape, (2, 3, 4))
        self.assertGreater(model.field[0].min(), 0)
        out = model.apply(pred)
        # Grid expansion and the sparse evaluator must have identical centers.
        sparse = model.predict(pred.flat[heldout], x.flat[heldout], y.flat[heldout], (w, h))
        np.testing.assert_allclose(sparse, out.flat[heldout], atol=2e-6)
        rel = np.abs(sparse / truth.flat[heldout] - 1)
        global_rel = np.abs((pred * model.scale + model.shift) / truth - 1)
        self.assertLess(np.median(rel), 0.003)
        self.assertLess(np.percentile(rel, 95), 0.007)
        self.assertLess(np.median(rel), 0.1 * np.median(global_rel))

    def test_missing_support_and_sparse_fallback(self):
        rng = np.random.default_rng(3)
        u, v = rng.uniform(0, 15, 800), rng.uniform(0, 119, 800)
        p = rng.uniform(0.5, 2.0, len(u))
        z = p * (1.6 + 0.3 * v / 119) + 0.1
        z[0], p[1] = np.nan, 0
        model = gp.fit_local_affine(p, z, u, v, (160, 120), grid=(8, 6))
        # The opposite edge has no observations. The global prior should dominate.
        np.testing.assert_allclose(model.field[0, :, -1], model.scale, atol=0.002)
        np.testing.assert_allclose(model.field[1, :, -1], model.shift, atol=0.002)
        small = gp.fit_local_affine(p[:25], z[:25], u[:25], v[:25], (160, 120))
        self.assertIsNone(small.field)
        self.assertEqual((small.scale, small.shift), gp.robust_affine_align(p[:25], z[:25])[:2])
        empty = gp.fit_local_affine(p[:2], z[:2], u[:2], v[:2], (160, 120))
        np.testing.assert_array_equal(empty.apply(p), p)

    def test_validation_split_does_not_train_on_test_targets(self):
        view = make_view()
        args = options("da3_analytic", "--holdout-fraction", "0.2")
        rng = np.random.default_rng(109)
        raw = rng.uniform(1, 2, (120, 160)).astype(np.float32)
        x, y = rng.integers(160, size=800), rng.integers(120, size=800)
        z = raw[y, x] * (1.0 + 0.3*x/160) + 0.2
        first = gp.align_depth(raw, view, (x, y, z), args)[-1]
        test = np.random.default_rng(args.holdout_seed + view.vid).permutation(800)[:160]
        z[test] *= 2
        second = gp.align_depth(raw, view, (x, y, z), args)[-1]
        self.assertEqual(first["n_train"], 640)
        self.assertEqual(first["n_heldout"], 160)
        self.assertEqual(first["train_med_rel_err"], second["train_med_rel_err"])
        self.assertLess(first["heldout_med_rel_err"], 0.003)
        self.assertGreater(second["heldout_med_rel_err"], 0.48)

    def test_legacy_defaults_and_grid_parser(self):
        for mode in ("da3", "da3_moge", "moge"):
            self.assertEqual(options(mode).align, "affine")
        self.assertEqual(options().align, "local_affine")
        fast = options("da3_moge_fast")
        self.assertEqual((fast.moge_batch_size, fast.moge_max_edge, fast.moge_tokens), (4, 504, 512))
        self.assertEqual(options().local_grid, (4, 3))
        self.assertEqual(gp.parse_grid("20x15"), (20, 15))
        for bad in ("4", "1x4", "4x-1", "100000x100000"):
            with self.assertRaises(argparse.ArgumentTypeError):
                gp.parse_grid(bad)


class WindowAlignmentTest(unittest.TestCase):
    def test_each_prediction_has_its_own_scale_and_shift(self):
        view = make_view()
        args = options("da3_analytic", "--align-windows", "--align", "affine",
                       "--holdout-fraction", "0.2")
        y, x = np.mgrid[:120, :160]
        truth = (1. + x / 100 + y / 200).astype(np.float32)
        anchors = (x[::5, ::5].ravel(), y[::5, ::5].ravel(), truth[::5, ::5].ravel())
        weights = np.ones_like(truth)
        pairs = [(truth / 2, weights), (3 * truth + .4, weights)]
        d, valid, _, stats, agree = gp.align_windows(view, pairs, args, anchors)
        np.testing.assert_allclose(d, truth, atol=2e-6)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(agree, 1., atol=2e-6)
        self.assertAlmostEqual(stats['window_fits'][0]['scale'], 2., places=6)
        self.assertAlmostEqual(stats['window_fits'][1]['scale'], 1/3, places=6)
        self.assertLess(stats['heldout_med_rel_err'], 1e-6)
        split = gp._holdout(args, view, len(anchors[-1]))
        z = anchors[-1].copy()
        z[split] *= 2
        changed = gp.align_windows(view, pairs, args, (*anchors[:2], z))[3]
        self.assertEqual(stats['train_med_rel_err'], changed['train_med_rel_err'])
        self.assertGreater(changed['heldout_med_rel_err'], .49)

    def test_disagreeing_surfaces_do_not_blend_and_missing_depth_has_no_vote(self):
        a = np.array([1., 2., 3., 0.], np.float32)
        b = np.array([.7, 2.01, 0., 0.], np.float32)
        w = np.array([1., 1., 1., 0.], np.float32)
        y = np.array([2., 1., 0., 0.], np.float32)
        z, agreement = gp._fuse_aligned([(a, w), (b, y)])
        self.assertEqual(z[0], b[0])
        self.assertLess(agreement[0], .7)
        self.assertTrue(a[1] < z[1] < b[1])
        self.assertEqual(z[2], a[2])
        self.assertEqual(z[3], 0)
        self.assertTrue(np.isfinite(z).all())

    def test_unanchored_overlaps_never_contribute_raw_depth(self):
        view = make_view()
        args = options("da3_analytic", "--align-windows")
        d = np.ones((30, 40), np.float32)
        z, valid, q, stats, _ = gp.align_windows(view, [(d, d), (2*d, d)], args, None)
        self.assertFalse(z.any() or valid.any())
        self.assertEqual(q, 0)
        self.assertEqual(stats["window_fits"], [])
        self.assertFalse(options().align_windows)

    def test_direct_camera_normals_are_unit_length_and_face_the_camera(self):
        view = make_view()
        args = options("da3_moge_fast", "--moge-version", "2")
        normals = np.zeros((30, 40, 3), np.float32)
        normals[:] = (.6, 0, .8)
        normals[0, 0] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            args.out = Path(tmp)
            gp._post_moge(view, (np.ones((30, 40), np.float32), normals), args, {}, None, None)
            n = gp.read_dmb(args.out / "00000007_normal.dmb")
            np.testing.assert_allclose(np.linalg.norm(n, axis=2), 1., atol=1e-6)
            np.testing.assert_allclose(n[55, 30], [-.6, 0, -.8], atol=1e-6)
            self.assertTrue(np.isfinite(n).all())


class GeometryTest(unittest.TestCase):
    def test_perspective_plane_orientation(self):
        K = make_view().K
        v, u = np.mgrid[:120, :160]
        rx, ry = (u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1]
        plane = np.array([0.31, -0.12, 1.])
        d = 2.4 / (plane[0]*rx + plane[1]*ry + plane[2])
        normal = gp.depth_to_normal(d, K)
        np.testing.assert_allclose(np.linalg.norm(normal, axis=-1), 1, atol=1e-6)
        toward = np.sum(normal * np.stack((rx, ry, np.ones_like(rx)), axis=-1), axis=2)
        self.assertTrue((toward < 0).all())
        expected = -plane / np.linalg.norm(plane)
        self.assertLess(np.max(np.abs(normal[5:-5, 5:-5] - expected)), 0.001)
        self.assertFalse(gp.compute_depth_edges(d).any())

    def test_step_edges_and_invalid_pixels(self):
        depth = np.ones((120, 160), dtype=np.float32)
        depth[:, 80:] = 2
        depth[8, 8:11] = (0, np.nan, np.inf)
        edge = gp.compute_depth_edges(depth)
        self.assertEqual(edge.dtype, np.uint8)
        self.assertTrue((edge[:, 78:82] == 255).all())
        self.assertEqual(np.count_nonzero(edge), 120 * 4)
        normal = gp.depth_to_normal(depth, make_view().K)
        self.assertTrue(np.isfinite(normal).all())
        np.testing.assert_allclose(normal[..., 2], -1, atol=1e-6)
        depth[:] = 0
        self.assertFalse(gp.compute_depth_edges(depth).any())
        np.testing.assert_array_equal(gp.depth_to_normal(depth, make_view().K)[..., 2], -1)

    def test_max_edge_and_pixel_centers(self):
        self.assertEqual(gp.target_size((1600, 1200), 0), (1600, 1200))
        self.assertEqual(gp.target_size((1600, 1200), 1000), (1000, 750))
        self.assertEqual(gp.target_size((640, 480), 1000), (640, 480))
        self.assertEqual(gp.target_size((5, 8), 4), (3, 4))
        view = make_view((161, 121), (100, 75))
        ratios = np.array(view.size) / view.original
        ray = np.array([0.25, -0.23, 1])
        expected = ((view.K @ ray)[:2] + 0.5) * ratios - 0.5
        np.testing.assert_allclose((view.output_K @ ray)[:2], expected)
        y, x = np.mgrid[:75:4, :100:5]
        orig = (np.stack((x, y), axis=-1) + 0.5) / ratios - 0.5
        raw = np.random.default_rng(1).uniform(0.5, 2, (75, 100)).astype(np.float32)
        obs = (orig[..., 0].ravel(), orig[..., 1].ravel(), 1.75 * raw[y, x].ravel() + 0.25)
        out, _, _, metrics = gp.align_depth(raw, view, obs, options("da3"))
        np.testing.assert_allclose(out, 1.75 * raw + 0.25, atol=1e-6)
        self.assertLess(metrics["med_rel_err"], 1e-6)

    def test_thin_edges_survive_resizing(self):
        mask = np.zeros((30, 40), np.uint8)
        mask[:, 17] = 255
        small = gp.resize_edges(mask, (8, 6))
        self.assertTrue((small[:, 3] == 255).all())
        self.assertEqual(np.count_nonzero(small), 6)
        grown = gp.resize_edges(small, (40, 30))
        self.assertTrue((grown[:, 17] == 255).all())
        self.assertEqual(set(np.unique(grown)), {0, 255})


class LocalFeatureTest(unittest.TestCase):
    def test_local_fast_windows_are_automatic(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("config.json", "model.safetensors", "moge.pt"):
                (Path(tmp) / name).touch()
            args = options("da3_moge_fast", "--fast-local", "--da3-model", tmp,
                           "--moge-model", str(Path(tmp) / "moge.pt"))
        self.assertEqual((args.chunk_size, args.stride), (4, 2))
        with ExitStack() as stack:
            self.assertEqual(gp._cache_da3_blocks(stack, SimpleNamespace(model=object()), args), [])
        for mode in ("da3", "da3_moge", "da3_moge_fast", "da3_analytic"):
            normal = options(mode)
            self.assertEqual((normal.chunk_size, normal.stride), (16, 12))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_only_identical_local_tokens_can_be_reused(self):
        import torch

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.batches = []

            def forward(self, x, pos=None, attn_mask=None):
                self.batches.append(len(x))
                return x * 2 if pos is None else x * 2 + pos

        blocks = [Block().eval() for _ in range(24)]
        encoder = SimpleNamespace(alt_start=8, rope_start=8, blocks=blocks)
        backbone = SimpleNamespace(name="vitl", pretrained=encoder)
        model = SimpleNamespace(model=SimpleNamespace(backbone=backbone))
        x = torch.arange(48, dtype=torch.float32).reshape(8, 2, 3)
        x[4, 0, 0] = 0.
        args = options("da3_moge_fast", "--chunk-size", "4", "--stride", "2")
        args.fast_local = True
        for key, value in [("stride", 3), ("chunk_size", 6), ("mode", "da3"),
                           ("fast_local", False)]:
            with patch.object(args, key, value), ExitStack() as stack:
                self.assertEqual(gp._cache_da3_blocks(stack, model, args), [])
        with patch.object(encoder, "rope_start", 4), ExitStack() as stack:
            self.assertEqual(gp._cache_da3_blocks(stack, model, args), [])
        with torch.no_grad():
            with self.assertRaisesRegex(RuntimeError, "cancelled"), ExitStack() as stack:
                caches = gp._cache_da3_blocks(stack, model, args)
                self.assertEqual(len(caches), 8)
                previous = blocks[0](x[:4], pos=None)
                previous.zero_()  # Camera conditioning must not mutate the cache.
                self.assertTrue(torch.equal(blocks[0](x[2:6]), 2 * x[2:6]))
                x[4, 0, 0] = -0.
                blocks[0](x[4:8])  # Same float comparison, different bit pattern.
                blocks[0](x[:4])
                blocks[0](x[2:6], pos=1)
                blocks[0](x[4:7])
                self.assertEqual(blocks[0].batches, [4, 2, 4, 4, 4, 3])
                self.assertEqual(caches[0].hits, 1)
                for dtype in (torch.float16, torch.float64):
                    blocks[2](x[:4].to(dtype))
                    blocks[2](x[2:6].to(dtype))
                blocks[2](x[:4])
                blocks[2](x[2:6], attn_mask=torch.ones(1))
                blocks[2](x[2:6])
                blocks[2](x[4:7])
                self.assertEqual(blocks[2].batches, [4, 4, 4, 4, 4, 4, 4, 3])
                self.assertEqual(caches[2].hits, 0)
                blocks[8](x[:4])
                blocks[8](x[2:6])
                self.assertEqual(blocks[8].batches, [4, 4])
                blocks[1](x[:4])
                raise RuntimeError("cancelled")
            blocks[1](x[2:6])
            self.assertEqual(blocks[1].batches, [4, 4])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_noncontiguous_and_failed_forward_never_reuse_stale_output(self):
        import torch

        class FlakyBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fail_next = False
                self.batches = []

            def forward(self, x):
                self.batches.append(len(x))
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError("transient OOM")
                return x * 3

        blocks = [FlakyBlock().eval() for _ in range(24)]
        encoder = SimpleNamespace(alt_start=8, rope_start=8, blocks=blocks)
        backbone = SimpleNamespace(name="vitl", pretrained=encoder)
        model = SimpleNamespace(model=SimpleNamespace(backbone=backbone))
        args = options("da3_moge_fast", "--chunk-size", "4", "--stride", "2")
        args.fast_local = True
        x = torch.arange(48, dtype=torch.float32).reshape(8, 2, 3)
        with torch.no_grad(), ExitStack() as stack:
            caches = gp._cache_da3_blocks(stack, model, args)
            # Non-contiguous tensor must bypass cache cleanly without raising.
            non_contig = x[:4].transpose(1, 2)
            self.assertFalse(non_contig.is_contiguous())
            self.assertTrue(torch.equal(blocks[0](non_contig), non_contig * 3))
            self.assertEqual(caches[0].hits, 0)
            # After window 1 succeeds and window 2 fails mid-forward, window 3
            # matching window 2's tail must NOT reuse window 1's stale output.
            self.assertTrue(torch.equal(blocks[1](x[:4]), x[:4] * 3))
            blocks[1].fail_next = True
            with self.assertRaisesRegex(RuntimeError, "transient OOM"):
                blocks[1](x[2:6])
            out = blocks[1](x[4:8])
            self.assertTrue(torch.equal(out, x[4:8] * 3))
            self.assertEqual(caches[1].hits, 1)
            self.assertEqual(blocks[1].batches, [4, 2, 4])


class PipelineTest(unittest.TestCase):
    def test_priors_never_overwrite_old_files_or_follow_output_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = options()
            args.out = Path(tmp)
            path = args.out / "00000007_depth.dmb"
            data = np.ones((3, 4), np.float32)
            gp._prepare_outputs(args, [7])
            gp.write_dmb(path, data)
            with self.assertRaises(FileExistsError):
                gp._prepare_outputs(args, [7])
            with self.assertRaises(FileExistsError):
                gp.write_dmb(path, data + 1)
            edge = args.out / "00000007_edge.png"
            edge.symlink_to(path)
            with self.assertRaises(FileExistsError):
                gp._write_png(edge, np.zeros((3, 4), np.uint8))
            np.testing.assert_array_equal(gp.read_dmb(path), data)

    def test_strict_pair_camera_and_master_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "pair.txt"
            path.write_text("2 7 1 4 2 4 1 7 1")
            self.assertEqual(gp.read_pair_ids(path), [7, 4])
            for text in ("", "1 7 1", "1 -1 0", "1 4 0 7", "1 7 -1"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    gp.read_pair_ids(path)
            with self.assertRaisesRegex(ValueError, "camera"):
                gp.read_cam(path)
            folder = root / "2333_00000007"
            gp.write_dmb(folder / "depths_geom.dmb", np.ones((8, 8)))
            gp.write_dmb(folder / "costs.dmb", np.zeros((1, 8)))
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                gp.load_anchor_fallback(root, 7, 8, 8)

    def test_nonfinite_confidence_and_off_image_anchors(self):
        view = make_view()
        x = np.array([-40, 13, 250, np.nan])
        _, _, _, valid = gp._anchor_pixels(view, (x, np.ones_like(x), np.ones_like(x)))
        np.testing.assert_array_equal(valid, [False, True, False, False])
        with tempfile.TemporaryDirectory() as tmp:
            args = options()
            args.out = Path(tmp)
            depth = np.ones((120, 160), np.float32)
            conf = depth.copy()
            conf[0, :3] = [np.nan, np.inf, -np.inf]
            saved = gp._post_da3(view, [(depth, conf)], args, {}, False)
            self.assertTrue(np.isfinite(saved.samples).all())
            gp._finish_conf(view, saved, (0., 1.), args)
            values = gp.read_dmb(args.out / "00000007_conf.dmb")
            np.testing.assert_array_equal(values[0, :3], 0)
            np.testing.assert_array_equal(values[1:], 1)

    def test_preview_keeps_pair_order_and_scene_confidence(self):
        class Model:
            @classmethod
            def from_pretrained(cls, path):
                return cls()

            def to(self, device):
                return self

            def eval(self):
                return self

        views = [make_view() for _ in range(3)]
        for v, vid in zip(views, [10, 3, 8]):
            v.vid = vid
        depth = np.full((30, 40), 2., dtype=np.float32)
        pred = [(v, [(depth, np.full_like(depth, v.vid))]) for v in views]
        torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
        for threshold, chosen in [(.7, [3]), (.95, [])]:
            args = options("da3_moge_fast", "--moge-min-weak-fraction", str(threshold))
            ratios = {10: .4, 3: .7, 8: .6}
            with (tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool,
                  patch.dict(sys.modules, torch=torch),
                  patch.object(gp, "da3_class", return_value=Model),
                  patch.object(gp, "moge_class", return_value=Model) as load,
                  patch.object(gp, "_weak_fraction", side_effect=lambda v: ratios[v.vid]),
                  patch.object(gp, "run_da3_chunks", return_value=pred),
                  patch.object(gp, "run_moge", return_value=[(views[1], depth)]) as infer):
                args.out = Path(tmp)
                stats, times = gp.generate(views, pool.submit(dict), args, pool,
                                           SimpleNamespace(type="cpu"))
                self.assertEqual([s["view_id"] for s in stats], [10, 3, 8])
                self.assertEqual(gp.make_report(args, stats, times)["moge_views"], len(chosen))
                self.assertEqual(load.called, bool(chosen))
                self.assertEqual(infer.called, bool(chosen))
                if chosen:
                    self.assertEqual([v.vid for v in infer.call_args.args[1]], chosen)
                self.assertEqual(len(list(args.out.glob("*.dmb"))), 9)
                self.assertEqual(len(list(args.out.glob("*.png"))), 3)
                np.testing.assert_allclose(gp.read_dmb(args.out / "00000008_conf.dmb"), 5 / 7)

    def test_preview_texture_and_arguments(self):
        for mode, threshold in [("moge", ".3"), ("da3_moge_fast", "nan"),
                                ("da3_moge_fast", "1.1")]:
            with self.assertRaises(SystemExit):
                options(mode, "--moge-min-weak-fraction", threshold)
        view = make_view()
        with patch.object(cv2, "imread", return_value=np.full((10, 7), 200, np.uint8)):
            self.assertEqual(gp._weak_fraction(view), 1.)
        with patch.object(cv2, "imread", return_value=np.indices((10, 7))[0].astype(np.uint8) * 20):
            self.assertEqual(gp._weak_fraction(view), 0.)

    def test_local_loading_is_explicit_and_checks_only_selected_models(self):
        self.assertFalse(options().fast_local)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                options("da3", "--fast-local", "--da3-model", tmp)
            for name in ("config.json", "model.safetensors"):
                (Path(tmp) / name).touch()
            self.assertTrue(options("da3_analytic", "--fast-local", "--da3-model", tmp).fast_local)
            with self.assertRaises(SystemExit):
                options("da3_moge_fast", "--fast-local", "--da3-model", tmp)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_local_loading_preserves_tied_weights_and_rejects_incomplete_state(self):
        import torch

        class SharedLayer(torch.nn.Module):
            def __init__(self, width):
                super().__init__()
                self.steps = [x.item() for x in torch.linspace(0, 1, 2)]
                self.a = torch.nn.Linear(width, width)
                self.b = self.a

        original = SharedLayer(3)
        config = {"width": 3}
        state = dict(original.named_parameters())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save({"model_config": config, "model": state}, path)
            restored = gp._load_model(SharedLayer, path, True)
        self.assertIs(restored.a.weight, restored.b.weight)
        self.assertEqual(original.steps, restored.steps)
        for name, value in restored.state_dict().items():
            self.assertTrue(torch.equal(value, original.state_dict()[name]))
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            gp._assign_checkpoint(SharedLayer, config, {"a.weight": state["a.weight"]})
        with self.assertRaisesRegex(ValueError, "dtype"):
            gp._assign_checkpoint(SharedLayer, config, {"a.weight": state["a.weight"].double()})
        self.assertFalse(torch.empty(1).is_meta)

    def test_calibration_field_does_not_create_normal_seams(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = options()
            args.out = Path(tmp)
            view = make_view()
            depth = np.ones((60, 80), np.float32)
            y, x = np.mgrid[:120:5, :160:5].reshape(2, -1)
            obs = (x, y, 2 + 0.25 * np.abs(x / 159 - 0.5))
            gp._post_da3(view, [(depth, depth)], args, {view.vid: obs}, False)
            z = gp.read_dmb(args.out / "00000007_depth.dmb")
            normal = gp.read_dmb(args.out / "00000007_normal.dmb")
            self.assertGreater(np.ptp(z), 0.06)
            np.testing.assert_allclose(normal[..., 2], -1, atol=1e-6)

    def test_fast_local_overlaps_moge_import_and_propagates_worker_errors(self):
        args = options("da3_moge_fast", "--workers", "1")
        args.fast_local = True
        producer = get_ident()
        events = []

        class Model:
            def to(self, device):
                return self

            def eval(self):
                events.append("da3_ready")
                return self

        def import_moge(_):
            self.assertNotEqual(producer, get_ident())
            self.assertEqual(events, ["da3_ready"])
            raise ImportError("missing MoGe dependency")

        view = make_view()
        depth = np.ones((30, 40), np.float32)
        with (tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool,
              patch.dict(sys.modules, torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))),
              patch.object(gp, "da3_class", return_value=Model),
              patch.object(gp, "_load_model", return_value=Model()),
              patch.object(gp, "moge_class", side_effect=import_moge),
              patch.object(gp, "run_da3_chunks", return_value=[(view, [(depth, depth)])])):
            args.out = Path(tmp)
            with self.assertRaisesRegex(ImportError, "missing MoGe dependency"):
                gp.generate([view], pool.submit(dict), args, pool, SimpleNamespace(type="cpu"))

    def test_fast_moge_loads_on_worker_but_moves_on_producer(self):
        events = []
        view = make_view()
        depth = np.ones((30, 40), np.float32)
        conf = np.linspace(0, 1, depth.size, dtype=np.float32).reshape(depth.shape)

        class FakeModel:
            @classmethod
            def from_pretrained(cls, name):
                events.append(("load", name, get_ident()))
                obj = cls()
                obj.name = name
                return obj

            def to(self, device):
                events.append(("move", self.name, get_ident()))
                return self

            def eval(self):
                return self

        torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
        args = options("da3_moge_fast", "--workers", "1")
        with (tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool,
              patch.dict(sys.modules, torch=torch),
              patch.object(gp, "da3_class", return_value=FakeModel),
              patch.object(gp, "moge_class", return_value=FakeModel),
              patch.object(gp, "run_da3_chunks", return_value=[(view, [(depth, conf)])]),
              patch.object(gp, "run_moge", return_value=[(view, depth)])):
            args.out = Path(tmp)
            stats, times = gp.generate([view], pool.submit(dict), args, pool, SimpleNamespace(type="cpu"))
            self.assertEqual(stats[0]["view_id"], view.vid)
            self.assertIn("moge_cpu_load_sec", times)
            self.assertEqual(len(list(args.out.glob("*.dmb"))), 3)
        operations = {(op, name): tid for op, name, tid in events}
        self.assertNotEqual(operations["load", args.moge_model], get_ident())
        self.assertEqual(operations["move", args.moge_model], get_ident())
        self.assertEqual(operations["move", args.da3_model], get_ident())

    def test_colmap_tracks_and_pixel_convention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "selection").mkdir()
            (root / "selection/mapping.csv").write_text("colmap_id,output_id\n11,7\n")
            # Include a large non-contiguous point ID, a rejected two-view
            # track, an untriangulated observation and a point behind the camera.
            point_ids = list(range(19)) + [2**40, 22, 23]
            with (root / "points3D.bin").open("wb") as f:
                f.write(struct.pack("<Q", len(point_ids)))
                for pid in point_ids:
                    length = 2 if pid == 22 else 3
                    z = -5 if pid == 23 else 2
                    f.write(struct.pack("<QdddBBBdQ", pid, 0, 0, z, 0, 0, 0, 0.5, length))
                    f.write(bytes(8 * length))
            with (root / "images.bin").open("wb") as f:
                f.write(struct.pack("<Qi7di", 1, 11, 1, 0, 0, 0, 0, 0, 1, 42))
                f.write(b"frame.jpg\x00")
                f.write(struct.pack("<Q", len(point_ids) + 1))
                for i, pid in enumerate(point_ids + [-1]):
                    f.write(struct.pack("<ddq", i + 0.5, 4.5, pid))
            u, v, z = gp.load_colmap_sparse(root, root, [7])[7]
            np.testing.assert_array_equal(u, np.arange(20))
            np.testing.assert_array_equal(v, 4)
            np.testing.assert_array_equal(z, 3)
            (root / "cameras.bin").write_bytes(
                struct.pack("<QiiQQ4d", 1, 42, 1, 320, 240, 200., 200., 160., 120.))
            obs = gp.load_colmap_sparse(root, root, [7])[7]
            self.assertEqual(obs[3], (320, 240))
            i, j, _, _ = gp._anchor_pixels(make_view(), obs)
            np.testing.assert_array_equal(i, np.arange(20) // 2)
            np.testing.assert_array_equal(j, 2)
            image_file = root / "images.bin"
            image_file.write_bytes(image_file.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                gp.load_colmap_sparse(root, root, [7])

    def test_colmap_text_keeps_empty_observation_lines_and_exact_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scene.json").write_text('[{"id":7,"name":"frame 7.png"}]')
            ids = [2**53 + 2*i + 1 for i in range(20)]
            (root / "points3D.txt").write_text("".join(
                f"{pid} 0 0 {i+1} 0 0 0 1 1 1 2 1 3 1\n" for i, pid in enumerate(ids)))
            records = " ".join(f"{i+.5} 3.5 {pid}" for i, pid in enumerate(ids))
            (root / "images.txt").write_text(
                "# images\n1 1 0 0 0 0 0 0 9 empty.png\n\n"
                f"2 1 0 0 0 0 0 1 9 folder/frame 7.png\n{records}\n")
            u, v, z = gp.load_colmap_sparse(root, root, [7])[7]
            np.testing.assert_array_equal(u, np.arange(20))
            np.testing.assert_array_equal(v, 3)
            np.testing.assert_array_equal(z, np.arange(20) + 2)

    def test_mapping_errors_surface_and_unselected_basename_cannot_vote(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "scene.json"
            for payload in ('[', '[{"id":7,"name":"a.png"},{"id":8,"name":"a.png"}]'):
                manifest.write_text(payload)
                with self.assertRaises(ValueError):
                    gp._read_colmap_view_map(root)
            (root / "selection").mkdir()
            (root / "selection/mapping.csv").write_text(
                "colmap_id,output_id,name\n1,7,left/a.png\n2,,right/a.png\n")
            mapping = gp._read_colmap_view_map(root)
            self.assertIsNone(gp._colmap_view(2, "right/a.png", *mapping, {7}, set()))
            self.assertEqual(gp._colmap_view(1, "left/a.png", *mapping, {7}, set()), 7)

    def test_scaled_master_anchors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = options("da3", "--master-run", tmp)
            view = make_view(dst=(80, 60))
            maps = root / "2333_00000007"
            raw = np.random.default_rng(45).uniform(0.6, 1.8, (60, 80)).astype(np.float32)
            gt = 2 * raw + 0.3
            gp.write_dmb(maps / "depths_geom.dmb", gt)
            gp.write_dmb(maps / "costs.dmb", np.zeros_like(raw))
            out, _, _, metrics = gp.align_depth(raw, view, None, args)
            np.testing.assert_allclose(out, gt, atol=1e-6)
            self.assertEqual(metrics["n_sparse"], 800)

    def test_chunk_overlap_and_mixed_size_batches(self):
        args = options("da3_analytic", "--chunk-size", "4", "--stride", "2")
        views = [make_view() for _ in range(7)]
        for i, view in enumerate(views):
            view.vid = i
        calls = []

        def infer(image, **kwargs):
            calls.append(len(image))
            depth = np.full((len(image), 5, 6), len(calls), np.float32)
            return SimpleNamespace(depth=depth, conf=None)

        # No model or torch installation is needed to exercise the scheduler.
        with patch.dict(sys.modules, torch=SimpleNamespace(no_grad=nullcontext)):
            groups = gp.run_da3_chunks(SimpleNamespace(inference=infer), views, args)
            delivered = [(v.vid, [d[0, 0] for d, _ in pairs]) for v, pairs in groups]
        self.assertEqual(calls, [4, 4, 3])
        self.assertEqual(delivered, [(0, [1]), (1, [1]), (2, [1, 2]), (3, [1, 2]),
                                     (4, [2, 3]), (5, [2, 3]), (6, [3])])
        views[5].original = (120, 160)
        batches = list(gp._moge_batches(views, 4, 100))
        self.assertEqual([len(b) for b in batches], [4, 1, 1, 1])
        self.assertEqual(batches[2][0][1], (75, 100))

    def test_target_resolution_outputs_and_legacy_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = options("da3_moge_fast")
            args.out = root / "priors"
            view = make_view(dst=(80, 60))
            view.path = root / "00000007.png"
            image = np.random.default_rng(8).integers(0, 255, (120, 160, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(view.path), image))
            (root / "cams").mkdir()
            (root / "pair.txt").write_text("1\n7\n0\n")
            (root / "cams/00000007_cam.txt").write_text(
                "extrinsic\n" + " ".join(map(str, view.T_cw.flat)) +
                "\nintrinsic\n" + " ".join(map(str, view.K.flat)) + "\n0.1 0.05 192 10\n")
            with ThreadPoolExecutor(max_workers=2) as pool:
                gp.export_resized_scene(root, root/"matching", [view], pool)
            scaled = gp.read_view(root/"matching", 7, 0)
            self.assertEqual(scaled.size, view.size)
            np.testing.assert_allclose(scaled.K, view.output_K)
            np.testing.assert_array_equal(cv2.imread(str(scaled.path)), cv2.resize(image, view.size))

            depth = np.ones((30, 40), np.float32)
            depth[:, 20:] *= 2
            conf = np.linspace(0.1, 0.9, depth.size).reshape(depth.shape)
            pairs = [(depth, conf), (2*depth, conf)]
            saved = gp._post_da3(view, pairs, args, {}, True)
            other = np.ones_like(depth)
            other[15:] *= 3
            gp._post_moge(view, other, args, {}, saved, (0.1, 0.9))
            for kind, shape in (("depth", (60, 80)), ("normal", (60, 80, 3)), ("conf", (60, 80))):
                arr = gp.read_dmb(args.out / f"00000007_{kind}.dmb")
                self.assertEqual(arr.shape, shape)
                self.assertTrue(np.isfinite(arr).all())
                if kind == "depth":
                    np.testing.assert_allclose(arr, 1.5 * cv2.resize(depth, view.size))
                if kind == "conf":
                    self.assertTrue(((arr >= 0) & (arr <= 1)).all())
            edge = cv2.imread(str(args.out/"00000007_edge.png"), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(edge.shape, (60, 80))
            self.assertTrue(edge[:, 40].all() and edge[30, :].all())
            self.assertFalse(edge[0, 0])

    def test_bounded_ordered_map_and_error_propagation(self):
        requested = []

        def stream():
            for i in range(25):
                requested.append(i)
                yield (i,)

        with ThreadPoolExecutor(max_workers=2) as pool:
            iterator = gp._bounded_map(pool, 4, lambda i: i*i, stream())
            self.assertEqual(next(iterator), 0)
            self.assertLessEqual(len(requested), 5)
            self.assertEqual(list(iterator), [i*i for i in range(1, 25)])
            with self.assertRaises(ZeroDivisionError):
                list(gp._bounded_map(pool, 2, lambda i: 1/i, [(1,), (0,), (2,)]))


if __name__ == "__main__":
    unittest.main()
