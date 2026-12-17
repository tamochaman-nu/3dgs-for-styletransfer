"""propagate_3dgs.py の --squash auto で使う口の高さの計算の単体テスト。noobai コンテナ内で実行する:

  docker compose run --rm -T noobai python -m unittest discover -s tests -v
"""
import argparse
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import propagate_3dgs as prop  # noqa: E402


def face(mouth_y, angle=0.0, scale=100.0, offset=(500.0, 400.0)):
    """目尻間の距離 1、目の高さ 0、口の中心の高さ mouth_y の顔の点を、angle 度回して scale 倍した点。"""
    pts = {}
    for k in range(36, 48):
        pts[k] = (-0.5 + (k - 36) / 11.0, 0.0)
    pts[36], pts[45] = (-0.5, 0.0), (0.5, 0.0)
    for k in range(48, 68):
        pts[k] = (-0.2 + 0.4 * (k - 48) / 19.0, mouth_y)
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return {k: (offset[0] + scale * (c * x - s * y), offset[1] + scale * (s * x + c * y)) for k, (x, y) in pts.items()}


class MouthHeightTest(unittest.TestCase):
    def test_upright(self):
        self.assertAlmostEqual(prop.mouth_height(face(0.93)), 0.93, places=6)

    def test_invariant_to_roll_scale_and_position(self):
        for angle in (-20.0, 7.0, 25.0):
            self.assertAlmostEqual(prop.mouth_height(face(0.8, angle, 37.0, (10.0, 3.0))), 0.8, places=6)

    def test_missing_points(self):
        pts = face(0.9)
        del pts[45]
        self.assertIsNone(prop.mouth_height(pts))
        pts = face(0.9)
        for k in range(48, 60):
            del pts[k]
        self.assertIsNone(prop.mouth_height(pts))


class SquashArgTest(unittest.TestCase):
    def test_values(self):
        self.assertEqual(prop.squash_arg("auto"), "auto")
        self.assertEqual(prop.squash_arg("0.8"), 0.8)
        for bad in ("0", "1.2", "-0.5"):
            with self.assertRaises(argparse.ArgumentTypeError):
                prop.squash_arg(bad)


if __name__ == "__main__":
    unittest.main()
