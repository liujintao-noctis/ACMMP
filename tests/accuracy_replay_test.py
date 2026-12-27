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

    def replay(self, name, *flags, error=None):
        output = self.root / name
        result = subprocess.run(
            [REPLAY, "--input", self.root, "--maps", self.root, "--output", output,
             "--config", self.config, *flags], capture_output=True, text=True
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

    def test_cross_check_does_not_imply_prior_completion(self):
        base, cloud = self.replay("baseline")
        self.assertNotIn("joint_prior_penalty", base)
        self.assertEqual(base["emitted"], 16)
        checked, _ = self.replay("checked", "--priors", self.priors, "--joint-prior-penalty", ".8")
        self.assertEqual(checked["prior_completion"], 0)
        self.assertEqual(checked["emitted"], 0)
        self.assertAlmostEqual(checked["joint_prior_penalty"], .8)
        self.config.write_text(self.config.read_text() +
                               "  joint_prior_penalty: 0.8\n  prior_completion: false\n")
        restored, payload = self.replay("override", "--joint-prior-penalty", "0")
        self.assertEqual((restored, payload), (base, cloud))
        write_map(self.priors / "00000042_conf.dmb", 0.)
        for reverse in ("0", "1"):
            summary, payload = self.replay("reversed" + reverse, "--priors", self.priors,
                                           "--reverse", reverse)
            self.assertEqual(summary["emitted"], 16)
            self.assertEqual(payload, cloud)

    def test_incomplete_or_invalid_priors_fail_before_output(self):
        self.replay("legacy", "--priors", self.priors, error="missing or misaligned")
        self.replay("missing", "--joint-prior-penalty", "1", error="requires --priors")
        self.replay("bounds", "--joint-prior-penalty", "-1", error="joint_prior_penalty")
        (self.priors / "00000042_conf.dmb").unlink()
        self.replay("bad", "--priors", self.priors, "--joint-prior-penalty", ".8",
                    error="missing or misaligned priors for view 42")

    def test_two_cameras_do_not_change_the_joint_gate(self):
        base, cloud = self.replay("legacy")
        auto, adjusted = self.replay("auto", "--adaptive-joint-score", "1")
        self.assertNotIn("adaptive_joint_score", base)
        self.assertEqual(auto["adaptive_joint_score"], 1)
        self.assertEqual(auto["joint_sample_eligible"], 0)
        self.assertEqual(auto["joint_sample_passed"], 0)
        self.assertEqual(auto["joint_sample_positions"], 0)
        self.assertEqual(auto["high_coverage_views"], 0)
        self.assertEqual(auto["joint_support_cap"], 1.)
        self.assertEqual(adjusted, cloud)
        self.replay("invalid", "--adaptive-joint-score", "2", error="flag must be 0 or 1")

    def test_reject_wrong_resolution_and_incompatible_flags(self):
        self.replay("wrong-mode", "--joint-consistency", "0", "--adaptive-joint-score", "1",
                    error="joint_consistency")
        self.replay("missing-visibility", "--high-coverage-conflict-depth-ratio", ".008",
                    error="visibility_conflicts")
        write_map(self.priors / "00000007_depth.dmb", 2., side=5)
        self.replay("wrong-grid", "--priors", self.priors, "--joint-prior-penalty", ".8",
                    error="invalid prior map header or length")

    def test_coverage_overrides_require_an_ordered_depth_interval(self):
        self.config.write_text(self.config.read_text() +
                               "  visibility_conflicts: true\n  visibility_all_views: true\n"
                               "  high_coverage_conflict_depth_ratio: 0.005\n")
        original, cloud = self.replay("enabled")
        self.assertAlmostEqual(original["high_coverage_conflict_depth_ratio"], .005)
        self.assertEqual(original["high_coverage_views"], 0)
        disabled, same = self.replay("disabled", "--high-coverage-conflict-depth-ratio", "0")
        self.assertNotIn("high_coverage_conflict_depth_ratio", disabled)
        self.assertEqual(same, cloud)
        self.replay("no-all-views", "--visibility-all-views", "0", error="visibility_all_views")
        self.replay("empty-range", "--free-space-ratio", ".005", error="free_space_ratio")


if __name__ == "__main__":
    unittest.main()
