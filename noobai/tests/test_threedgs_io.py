"""scripts/threedgs_io.py の単体テスト。noobai コンテナ内で実行する:

  docker compose run --rm -T noobai python -m unittest discover -s tests -v
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import threedgs_io as io  # noqa: E402


class CropPasteTest(unittest.TestCase):
    def test_identity_round_trip_with_overhang_on_every_side(self):
        rng = np.random.default_rng(0)
        render = rng.integers(0, 256, (120, 90, 3), dtype=np.uint8)
        for square in [(-30, 10, 70), (40, 10, 70), (10, -40, 70), (10, 80, 70), (-20, -20, 200), (5, 5, 20)]:
            crop = io.crop_square(render, square, (255, 255, 255))
            self.assertEqual(crop.shape, (square[2], square[2], 3))
            np.testing.assert_array_equal(io.paste_back(render, crop, square), render)

    def test_overhang_is_filled(self):
        render = np.zeros((10, 10, 3), dtype=np.uint8)
        crop = io.crop_square(render, (-5, 0, 10), (255, 0, 0))
        np.testing.assert_array_equal(crop[:, :5], np.broadcast_to([255, 0, 0], (10, 5, 3)))
        np.testing.assert_array_equal(crop[:, 5:], 0)
        alpha_crop = io.crop_square(np.full((10, 10), 200, np.uint8), (-5, 0, 10), 0)
        self.assertTrue((alpha_crop[:, :5] == 0).all() and (alpha_crop[:, 5:] == 200).all())


class SilhouetteTest(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)

    def test_fully_transparent_gives_background(self):
        mask = io.silhouette_mask(np.zeros((64, 64), np.uint8), 0.5, 4, 1.5)
        np.testing.assert_array_equal(io.composite(self.image, mask, (255, 255, 255)), 255)

    def test_fully_opaque_keeps_image(self):
        mask = io.silhouette_mask(np.full((64, 64), 255, np.uint8), 0.5, 4, 1.5)
        np.testing.assert_array_equal(io.composite(self.image, mask, (255, 255, 255)), self.image)

    def test_dilation_grows_the_mask(self):
        alpha = np.zeros((32, 32), np.uint8)
        alpha[16, 16] = 255
        mask = io.silhouette_mask(alpha, 0.5, 4, 0.0)
        self.assertEqual(int(mask.sum()), 81)  # 9x9 square


class FaceBoxesTest(unittest.TestCase):
    def make_run(self, d):
        run = Path(d)
        (run / "renders").mkdir()
        for name in ["A.jpg", "B.jpg"]:
            Image.new("RGB", (100, 80)).save(run / "renders" / f"{name}.png")
        square = [-10, 5, 60]
        data = {"schema": "face_boxes/v1", "box_source": "detector", "crop_scale": 2.0, "bg_color": [255, 255, 255],
                "render_dir": "renders", "alpha_dir": "renders_alpha",
                "views": {"A.jpg": {"file": "A.jpg.png", "image_size": [100, 80], "square": square,
                                    "clip": list(io.clip_square(square, 100, 80))}},
                "skipped": {"B.jpg": "no_face_detected"}}
        return run, data

    def write(self, run, data):
        (run / "renders" / "face_boxes.json").write_text(json.dumps(data))

    def test_valid(self):
        with tempfile.TemporaryDirectory() as d:
            run, data = self.make_run(d)
            self.write(run, data)
            loaded, path = io.load_face_boxes(run)
            self.assertEqual(loaded["views"]["A.jpg"]["clip"], [0, 5, 50, 65])

    def assert_invalid(self, mutate, message):
        with tempfile.TemporaryDirectory() as d:
            run, data = self.make_run(d)
            data = copy.deepcopy(data)
            mutate(run, data)
            self.write(run, data)
            with self.assertRaises(ValueError) as ctx:
                io.load_face_boxes(run)
            self.assertIn(message, str(ctx.exception))

    def test_wrong_schema(self):
        self.assert_invalid(lambda run, data: data.update(schema="face_boxes/v2"), "スキーマ")

    def test_inconsistent_clip(self):
        self.assert_invalid(lambda run, data: data["views"]["A.jpg"].update(clip=[0, 5, 60, 65]), "clip")

    def test_render_not_listed(self):
        self.assert_invalid(lambda run, data: Image.new("RGB", (100, 80)).save(run / "renders" / "C.jpg.png"),
                            "未記載")

    def test_listed_without_render(self):
        self.assert_invalid(lambda run, data: data["skipped"].update({"D.jpg": "no_face_detected"}), "画像なし")

    def test_image_size_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            run, data = self.make_run(d)
            (run / "renders_alpha").mkdir()
            Image.new("L", (100, 80)).save(run / "renders_alpha" / "A.jpg.png")
            data["views"]["A.jpg"]["image_size"] = [100, 81]
            data["views"]["A.jpg"]["clip"] = list(io.clip_square(data["views"]["A.jpg"]["square"], 100, 81))
            self.write(run, data)
            loaded, _ = io.load_face_boxes(run)
            with self.assertRaises(ValueError) as ctx:
                io.load_view(run, loaded, "A.jpg")
            self.assertIn("サイズ", str(ctx.exception))


class StyleConfigTest(unittest.TestCase):
    def test_relative_paths(self):
        with tempfile.TemporaryDirectory() as d:
            cond = Path(d) / "noobai" / "s0.7_c0.6"
            cond.mkdir(parents=True)
            io.write_style_config(cond, Path(d) / "renders" / "face_boxes.json",
                                  {"crop_scale": 2.0, "box_source": "detector"})
            text = (cond / "style_config.yml").read_text()
            self.assertIn("face_boxes: ../../renders/face_boxes.json", text)
            self.assertIn("method: external", text)


if __name__ == "__main__":
    unittest.main()
