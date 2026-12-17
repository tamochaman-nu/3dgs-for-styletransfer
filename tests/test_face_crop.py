"""Unit tests for style_pipeline/face_crop.py. Run in the style-transfer image:

  docker compose run --rm -v "$(pwd)/tests:/workspace/tests:ro" --entrypoint python3 \\
      style-transfer -m unittest discover -s tests -v
"""
import copy
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from style_pipeline.face_crop import (build_face_boxes, clip_square, compute_square, load_face_boxes,  # noqa: E402
                                      validate_face_boxes, write_face_boxes)


def ddpm_reference(bbox, scale, w, h):
    """DDPMStyleTransfer.stylize's crop formula as it was before being moved
    into face_crop.py (commit 1060409), kept verbatim as the reference."""
    x1, y1, x2, y2 = bbox
    side = int(round(max(x2 - x1, y2 - y1) * scale))
    cx0 = int(round((x1 + x2) / 2 - side / 2))
    cy0 = int(round((y1 + y2) / 2 - side / 2))
    ix0, iy0 = max(cx0, 0), max(cy0, 0)
    ix1, iy1 = min(cx0 + side, w), min(cy0 + side, h)
    return (cx0, cy0, side), (ix0, iy0, ix1, iy1)


def sample_view(name="Cam2rev_frame_00008.jpg"):
    square = compute_square((412, 690, 904, 1200), 2.0)
    return name, {"file": f"{name}.png", "image_size": [1036, 1830], "face_bbox": [412, 690, 904, 1200],
                  "det_conf": 0.97, "square": list(square), "clip": list(clip_square(square, 1036, 1830))}


class ComputeSquareTest(unittest.TestCase):
    def test_design_doc_example(self):
        square = compute_square((412, 690, 904, 1200), 2.0)
        self.assertEqual(square, (148, 435, 1020))
        self.assertEqual(clip_square(square, 1036, 1830), (148, 435, 1036, 1455))

    def test_matches_ddpm_formula_on_random_boxes(self):
        rng = random.Random(0)
        for i in range(10000):
            w, h = rng.randint(64, 2000), rng.randint(64, 2000)
            x1, y1 = rng.randint(-50, w), rng.randint(-50, h)
            x2, y2 = x1 + rng.randint(1, w), y1 + rng.randint(1, h)
            # Every 4th case uses a scale that lands max(w, h) * scale exactly on .5.
            scale = rng.choice([1.5, 2.5, 0.5]) if i % 4 == 0 else rng.uniform(0.5, 3.0)
            square, clip = ddpm_reference((x1, y1, x2, y2), scale, w, h)
            self.assertEqual(compute_square((x1, y1, x2, y2), scale), square)
            self.assertEqual(clip_square(square, w, h), clip)

    def test_half_rounds_to_even(self):
        # max side 5 * 1.5 = 7.5 -> 8 (even); 3 * 1.5 = 4.5 -> 4 (even)
        self.assertEqual(compute_square((0, 0, 5, 1), 1.5)[2], 8)
        self.assertEqual(compute_square((0, 0, 3, 1), 1.5)[2], 4)

    def test_clip_overhang_on_every_side(self):
        self.assertEqual(clip_square((-10, -20, 100), 50, 60), (0, 0, 50, 60))
        self.assertEqual(clip_square((30, 40, 100), 50, 60), (30, 40, 50, 60))


class FaceBoxesFileTest(unittest.TestCase):
    def doc(self):
        name, view = sample_view()
        return build_face_boxes({name: view}, {"Cam1rev_frame_00006.jpg": "no_face_detected"}, "detector",
                                2.0, 0.5, None, (255, 255, 255), "test", None)

    def test_valid_document_round_trips(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "face_boxes.json")
            write_face_boxes(path, self.doc())
            data = load_face_boxes(path, ["Cam2rev_frame_00008.jpg", "Cam1rev_frame_00006.jpg"])
            self.assertEqual(data["views"]["Cam2rev_frame_00008.jpg"]["clip"], [148, 435, 1036, 1455])
            self.assertEqual(sorted(os.listdir(d)), ["face_boxes.json"])  # no temp file left behind

    def assert_invalid(self, data, render_names=None, message=None):
        with self.assertRaises(ValueError) as ctx:
            validate_face_boxes(data, render_names)
        if message:
            self.assertIn(message, str(ctx.exception))

    def test_wrong_schema(self):
        data = self.doc()
        data["schema"] = "face_boxes/v0"
        self.assert_invalid(data, message="schema")

    def test_inconsistent_clip(self):
        data = self.doc()
        data["views"]["Cam2rev_frame_00008.jpg"]["clip"] = [148, 435, 1168, 1455]
        self.assert_invalid(data, message="clip")

    def test_image_size_mismatch_changes_expected_clip(self):
        data = self.doc()
        data["views"]["Cam2rev_frame_00008.jpg"]["image_size"] = [1100, 1830]
        self.assert_invalid(data, message="clip")

    def test_missing_and_extra_views(self):
        data = self.doc()
        self.assert_invalid(copy.deepcopy(data), ["Cam2rev_frame_00008.jpg"], message="listed without a render")
        self.assert_invalid(copy.deepcopy(data), ["Cam2rev_frame_00008.jpg", "Cam1rev_frame_00006.jpg",
                                                  "Cam3rev_frame_00001.jpg"], message="renders not listed")

    def test_view_both_stylized_and_skipped(self):
        data = self.doc()
        data["skipped"]["Cam2rev_frame_00008.jpg"] = "no_face_detected"
        self.assert_invalid(data, message="both")


if __name__ == "__main__":
    unittest.main()
