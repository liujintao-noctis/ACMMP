"""End-to-end CPU checks with synthetic MVS maps and nonsequential view IDs."""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPLAY = os.environ.get("ACMMP_REPLAY_FUSION") or shutil.which("acmmp_replay_fusion")
if __name__ == "__main__" and len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    REPLAY = sys.argv.pop(1)


def write_map(path, value, side=4):
    data = np.broadcast_to(np.atleast_1d(value), (side, side, np.size(value)))
    with path.open("wb") as stream:
        np.array([1, *data.shape], dtype="<u4").tofile(stream)
        data.astype("<f4").tofile(stream)


@unittest.skipUnless(REPLAY, "set ACMMP_REPLAY_FUSION or build and run Tools.AccuracyReplay")
class AccuracyReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.priors = self.root / "priors"
        for name in ("priors", "images", "cams"):
            (self.root / name).mkdir()
        (self.root / "pair.txt").write_text("2\n7\n1 42 1\n42\n1 7 1\n")
        self.config = self.root / "config.yaml"
        self.config.write_text(
            "%YAML:1.0\n---\nfusion:\n  fusion_mode: 1\n  min_consistent_views: 1\n"
            "  joint_consistency: true\n  joint_weak_min_score: 0.6\n"
        )
        pose = np.eye(4, dtype=int).ravel()
        with (self.root / "views.csv").open("w") as stream:
            rows = csv.writer(stream)
            rows.writerow(["view_id", "width", "height", "fx", "fy", "cx", "cy",
                           *(f"T_cw_{i}" for i in range(16))])
            for view in (7, 42):
                stem = f"{view:08d}"
                rows.writerow([view, 4, 4, 8, 8, 1.5, 1.5, *pose])
                (self.root / "cams" / f"{stem}_cam.txt").write_text(
                    "extrinsic\n" + " ".join(map(str, pose)) +
                    "\nintrinsic\n8 0 1.5 0 8 1.5 0 0 1\n0.5 0.01 192 5\n"
                )
                self.assertTrue(cv2.imwrite(str(self.root / "images" / f"{stem}.png"),
                                            np.full((4, 4, 3), 80, np.uint8)))
                maps = self.root / f"2333_{stem}"
                maps.mkdir()
                write_map(maps / "depths_geom.dmb", 2.)
                write_map(maps / "normals.dmb", [0., 0., -1.])
                write_map(self.priors / f"{stem}_depth.dmb", 2.2)
                write_map(self.priors / f"{stem}_conf.dmb", 1.)

    def replay(self, name, *flags, error=None, preset=True):
        output = self.root / name
        config = ["--config", self.config] if preset else []
        result = subprocess.run(
            [REPLAY, "--input", self.root, "--maps", self.root, "--output", output,
             *config, *flags], capture_output=True, text=True
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse(output.exists())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads((output / "fusion.json").read_text())
        payload = (output / "ACMMP_model.ply").read_bytes().split(b"end_header\n", 1)[1]
        self.assertEqual(len(payload), int(summary["emitted"]) * 27)
        return summary, payload

    def test_indoor_defaults_with_no_explicit_config(self):
        summary, cloud = self.replay("implicit", "--priors", self.priors, preset=False)
        self.assertEqual(summary["emitted"], 16)
        self.assertEqual(summary["fusion_mode"], 1)
        self.assertTrue(summary["joint_consistency"] and summary["subpixel_match"])
        self.assertEqual(summary["prior_completion"], 0)
        self.assertEqual(summary["prior_views"], 2)
        self.assertAlmostEqual(summary["joint_prior_penalty"], .8)
        self.assertAlmostEqual(summary["joint_weak_min_score"], .23)
        self.assertEqual(summary["adaptive_joint_score"], 1)
        self.assertAlmostEqual(summary["high_coverage_conflict_depth_ratio"], .005)
        self.config = Path(__file__).resolve().parents[1] / "config/indoor_p1_apd_v5_accuracy.yaml"
        explicit, same = self.replay("explicit", "--priors", self.priors)
        self.assertEqual((summary, cloud), (explicit, same))
        no_prior, measured = self.replay("measured")
        self.assertEqual(no_prior["joint_prior_penalty"], 0)
        self.assertEqual(no_prior["prior_views"], 0)
        self.assertTrue(no_prior["adaptive_joint_score"] and no_prior["subpixel_match"])
        self.assertEqual(measured, cloud)

    def test_cross_check_does_not_imply_prior_completion(self):
        base, cloud = self.replay("baseline")
        self.assertEqual(base["joint_prior_penalty"], 0)
        self.assertEqual(base["emitted"], 16)
        checked, _ = self.replay("checked", "--priors", self.priors)
        self.assertEqual(checked["prior_completion"], 0)
        self.assertEqual(checked["emitted"], 0)
        self.assertAlmostEqual(checked["joint_prior_penalty"], .8)
        write_map(self.priors / "00000042_conf.dmb", 0.)
        for reverse in ("0", "1"):
            summary, payload = self.replay("reversed" + reverse, "--priors", self.priors,
                                           "--reverse", reverse)
            self.assertEqual(summary["emitted"], 16)
            self.assertEqual(payload, cloud)

    def test_incomplete_or_invalid_priors_fail_before_output(self):
        self.replay("completion", "--priors", self.priors, "--prior-completion", "1",
                    error="missing or misaligned")
        self.replay("missing", "--prior-completion", "1", error="requires --priors")
        (self.priors / "00000042_conf.dmb").unlink()
        self.replay("bad", "--priors", self.priors, error="missing or misaligned priors for view 42")
        self.config.write_text(self.config.read_text() + "  joint_prior_penalty: -1\n")
        self.replay("bounds", error="joint_prior_penalty")

    def test_two_cameras_do_not_change_the_joint_gate(self):
        auto, cloud = self.replay("auto")
        self.assertEqual(len(cloud), 16 * 27)
        self.assertEqual(auto["adaptive_joint_score"], 1)
        self.assertEqual(auto["joint_sample_eligible"], 0)
        self.assertEqual(auto["joint_sample_passed"], 0)
        self.assertEqual(auto["joint_sample_positions"], 0)
        self.assertEqual(auto["high_coverage_views"], 0)
        self.assertEqual(auto["joint_support_cap"], 1.)
        self.config.write_text(self.config.read_text() + "  adaptive_joint_score: 2\n")
        self.replay("bad-flag", error="adaptive_joint_score")

    def test_mode_zero_does_not_require_priors_or_sample_scores(self):
        out, cloud = self.replay("anchors", "--fusion-mode", "0")
        self.assertEqual(out["fusion_mode"], 0)
        self.assertNotIn("joint_sample_positions", out)
        self.assertNotIn("joint_prior_penalty", out)
        self.assertEqual(out["emitted"], 16)
        self.assertTrue(cloud)

    def test_reject_wrong_resolution_and_check_inactive_gates(self):
        weighted, _ = self.replay("independent", "--joint-consistency", "0")
        self.assertEqual(weighted["adaptive_joint_score"], 0)
        self.assertEqual(weighted["high_coverage_conflict_depth_ratio"], 0)
        write_map(self.priors / "00000007_depth.dmb", 2., side=5)
        self.replay("wrong-grid", "--priors", self.priors, error="invalid prior map header or length")

    def test_coverage_requires_visibility_and_an_ordered_depth_interval(self):
        original, cloud = self.replay("enabled")
        self.assertAlmostEqual(original["high_coverage_conflict_depth_ratio"], .005)
        self.assertEqual(original["high_coverage_views"], 0)
        disabled, same = self.replay("paired", "--visibility-all-views", "0")
        self.assertEqual(disabled["high_coverage_conflict_depth_ratio"], 0)
        self.assertEqual(same, cloud)
        self.replay("empty-range", "--free-space-ratio", ".005", error="free_space_ratio")

    def test_reconstruction_validates_sourced_priors_before_creating_output(self):
        binary = Path(REPLAY).with_name("acmmp_reconstruct")
        (self.priors / "00000042_conf.dmb").unlink()
        out = self.root / "reconstruction"
        result = subprocess.run([binary, "--input", self.root, "--output", out,
                                 "--priors", self.priors], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing or misaligned priors for view 42", result.stderr)
        self.assertFalse(out.exists())
        empty_cfg = self.root / "empty_cfg"
        result = subprocess.run([binary, "--input", self.root, "--output", empty_cfg,
                                 "--config", ""], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("empty --config", result.stderr)
        self.assertFalse(empty_cfg.exists())

    def test_empty_config_rejected_and_optional_edge_only_priors_allowed(self):
        self.replay("empty-config", "--config", "", preset=False, error="empty --config")
        self.config.write_text(self.config.read_text() + "  joint_prior_penalty: 0\n")
        summary, cloud = self.replay("edge-only-no-edges", "--priors", self.priors)
        self.assertEqual(summary["joint_prior_penalty"], 0)
        self.assertEqual(summary["emitted"], 16)
        self.assertTrue(cloud)


if __name__ == "__main__":
    unittest.main()
