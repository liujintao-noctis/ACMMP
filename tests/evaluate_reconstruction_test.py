"""Regression checks for evaluation when an image has no usable depth."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from evaluate_reconstruction import evaluate


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(result=self.root/'result', output=self.root/'report',
                                    baseline=None, board=False)
        self.make_scene(self.args.result)

    def make_scene(self, directory, offset=0):
        directory.mkdir()
        (directory/'ACMMP_model.ply').write_bytes(
            b'ply\nformat binary_little_endian 1.0\nelement vertex 0\nend_header\n')
        pose = np.eye(4)
        pose[0, 3] = offset
        with (directory/'views.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['view_id','width','height','fx','fy','cx','cy']+
                            [f'T_cw_{i}' for i in range(16)])
            writer.writerow([7, 2, 2, 2, 2, .5, .5, *pose.flat])
        maps = directory/'2333_00000007'
        maps.mkdir()
        for name, channels in [('depths_geom', 1), ('normals', 3)]:
            with (maps/(name+'.dmb')).open('wb') as f:
                np.array([1, 2, 2, channels], dtype='<i4').tofile(f)
                np.zeros(4*channels, dtype='<f4').tofile(f)

    def test_empty_observations_are_not_perfect_matches(self):
        self.args.baseline = self.args.result
        self.args.board = True
        evaluate(self.args)
        data = json.loads((self.args.output/'quality.json').read_text())
        self.assertEqual(data['valid'], 0)
        self.assertEqual(data['points'], 0)
        self.assertIsNone(data['board_coverage'])
        self.assertIsNone(data['relative_depth_change']['median'])

    def test_same_ids_different_pose(self):
        self.args.baseline = self.root/'other'
        self.make_scene(self.args.baseline, offset=.1)
        with self.assertRaisesRegex(ValueError, 'camera mismatch'):
            evaluate(self.args)

    def test_protect_input_cameras(self):
        v = self.args.result/'views.csv'
        old = v.read_bytes()
        self.args.output = self.args.result
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            evaluate(self.args)
        self.assertEqual(v.read_bytes(), old)


if __name__ == '__main__':
    unittest.main()
