"""Exercise the Tier-0 gate, including errors a PLY-only comparison misses."""
import contextlib
import hashlib
import io
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import compare_lossless as gate


class LosslessComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "base"
        self.new = Path(tmp.name) / "new"
        self.prior = Path(tmp.name) / "priors"
        self.prior.mkdir()
        maps = self.base / "2333_00000007"
        maps.mkdir(parents=True)
        (self.base / "views.csv").write_text("view_id,width,height\n7,3,2\n")
        (self.base / "input_pairs.txt").write_text("1\n7\n1 12 0.5\n")
        (self.base / "ACMMP_model.ply").write_bytes(b"ply\n")
        for name, channels in (("depths_geom", 1), ("normals", 3), ("costs", 1)):
            payload = struct.pack("<4I", 1, 2, 3, channels) + bytes(24 * channels)
            (maps / (name + ".dmb")).write_bytes(payload)
            key = {"depths_geom": "depth", "normals": "normal", "costs": "conf"}[name]
            (self.prior / f"00000007_{key}.dmb").write_bytes(payload)
        (self.prior / "00000007_edge.png").write_bytes(b"edge")
        shutil.copytree(self.base, self.new)

    def test_hashes_and_exit_status(self):
        args = [str(self.base), str(self.new)]
        (self.new / "stats.json").write_text('{"total_ms": 3}')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(gate.main(args), 0)
        # A sign bit on a zero depth is invisible to floating-point equality.
        key = "2333_00000007/depths_geom.dmb"
        depth = self.new / key
        depth.write_bytes(depth.read_bytes()[:-1] + b"\x80")
        with contextlib.redirect_stdout(io.StringIO()) as result:
            self.assertEqual(gate.main(args), 1)
        report = json.loads(result.getvalue())
        self.assertEqual(report["differences"], [key])
        self.assertEqual(report["candidate"][key], hashlib.sha256(depth.read_bytes()).hexdigest())

    def test_prior_edge_and_cloud_are_checked(self):
        before = gate.manifest(self.base, self.prior)
        self.assertEqual(len(before), 10)
        (self.prior / "00000007_edge.png").write_bytes(b"changed")
        (self.new / "ACMMP_model.ply").write_bytes(b"new ply")
        self.assertEqual(gate.compare(before, gate.manifest(self.new, self.prior)),
                         ["ACMMP_model.ply", "priors/00000007_edge.png"])

    def test_missing_truncated_and_stale_maps_fail_closed(self):
        cost = self.new / "2333_00000007/costs.dmb"
        cost.write_bytes(cost.read_bytes()[:-4])
        with self.assertRaisesRegex(ValueError, "length"):
            gate.manifest(self.new)
        cost.unlink()
        with self.assertRaises(FileNotFoundError):
            gate.manifest(self.new)
        (self.prior / "00000008_depth.dmb").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            gate.manifest(self.base, self.prior)

    def test_wrong_reference_set_is_rejected(self):
        (self.new / "views.csv").write_text("view_id,width,height\n8,3,2\n")
        with self.assertRaisesRegex(ValueError, "views"):
            gate.manifest(self.new)


if __name__ == "__main__":
    unittest.main()
