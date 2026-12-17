"""Step 3 for `method: external`: instead of translating the renders here,
read views stylized by an external tool (noobai/scripts/stylize_3dgs.py) from
disk, together with the face crops (renders/face_boxes.json) they were made
for, and hand them to baking exactly as stylize_views would.

The config is written by the external tool next to its outputs (see
STYLE_TRANSFER.md), with every path relative to the config itself, since the
3DGS and the stylizer containers mount the run directory at different
absolute paths:

  method: external
  face_crop: {scale, source}          # must match face_boxes.json
  external:
    stylized_dir: .
    face_boxes: ../../renders/face_boxes.json
    expected_schema: face_boxes/v1
    verify_renders: true
    render_tolerance: 1

This process re-loads and re-prunes the Gaussians and re-renders the views;
verify_renders checks those renders against the renders/ the stylizer worked
from, and stops if any differ by more than render_tolerance (8-bit levels):
baking against stylized images of slightly different renders would quietly
misalign every target.
"""

import os

import numpy as np
import torch
from PIL import Image

from style_pipeline.face_crop import SCHEMA, load_face_boxes

_EXTERNAL_KEYS = ("stylized_dir", "face_boxes", "expected_schema", "verify_renders", "render_tolerance")


def _resolve(cfg_path, rel):
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(cfg_path)), rel))


def _load_rgb(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0).permute(2, 0, 1)


def verify_renders(rendered, render_dir, tolerance):
    """rendered: {image_name: (3, H, W) in [0, 1]} from this process. Raises
    SystemExit listing every view whose 8-bit render differs from
    render_dir/<image_name>.png by more than tolerance."""
    bad, worst = [], 0
    for name, image in rendered.items():
        path = os.path.join(render_dir, f"{name}.png")
        if not os.path.exists(path):
            bad.append(f"{name}: no {path}")
            continue
        # Quantized the way torchvision.utils.save_image wrote render_dir (x * 255 + 0.5, truncated).
        ours = (image * 255.0 + 0.5).clamp(0, 255).to(torch.int16)
        theirs = (_load_rgb(path) * 255.0).round().to(torch.int16)
        if ours.shape != theirs.shape:
            bad.append(f"{name}: size {tuple(ours.shape)} vs {tuple(theirs.shape)}")
            continue
        diff = int((ours - theirs).abs().max())
        worst = max(worst, diff)
        if diff > tolerance:
            bad.append(f"{name}: max diff {diff}")
    if bad:
        raise SystemExit(f"[external] this run's renders don't match {render_dir} (tolerance {tolerance}) "
                         f"in {len(bad)}/{len(rendered)} views -- the Gaussians or the face pruning differ "
                         "from the stage that produced them:\n  " + "\n  ".join(bad))
    print(f"[external] renders match {render_dir} in all {len(rendered)} views (max diff {worst})")


def load_external_stylized(cfg, cfg_path, rendered):
    """-> (stylized {name: (3, H, W)}, boxes {name: (x0, y0, x1, y1)}), as
    stylize_views returns. Views the external tool produced no image for are
    left out of baking, like views with no detected face."""
    ext = cfg["external"]
    missing = [k for k in _EXTERNAL_KEYS if k not in ext]
    if missing:
        raise ValueError(f"{cfg_path}: external is missing {missing}")
    if ext["expected_schema"] != SCHEMA:
        raise ValueError(f"{cfg_path}: expected_schema {ext['expected_schema']!r}, this code reads {SCHEMA!r}")

    boxes_path = _resolve(cfg_path, ext["face_boxes"])
    face_boxes = load_face_boxes(boxes_path, render_names=list(rendered))
    crop = cfg["face_crop"]
    if (float(crop["scale"]), crop["source"]) != (float(face_boxes["crop_scale"]), face_boxes["box_source"]):
        raise SystemExit(f"[external] {cfg_path} face_crop (scale {crop['scale']}, source {crop['source']}) "
                         f"doesn't match {boxes_path} (scale {face_boxes['crop_scale']}, "
                         f"source {face_boxes['box_source']})")

    if ext["verify_renders"]:
        verify_renders(rendered, os.path.dirname(boxes_path), ext["render_tolerance"])

    stylized_dir = _resolve(cfg_path, ext["stylized_dir"])
    stylized, boxes, excluded = {}, {}, dict(face_boxes["skipped"])
    for name, view in face_boxes["views"].items():
        path = os.path.join(stylized_dir, view["file"])
        if not os.path.exists(path):
            excluded[name] = "no_stylized_image"
            continue
        image = _load_rgb(path)
        size = [image.shape[2], image.shape[1]]
        if size != list(view["image_size"]):
            raise SystemExit(f"[external] {path} is {size[0]}x{size[1]}, face_boxes says "
                             f"{view['image_size'][0]}x{view['image_size'][1]}")
        stylized[name] = image
        boxes[name] = tuple(view["clip"])
    if excluded:
        reasons = {}
        for reason in excluded.values():
            reasons[reason] = reasons.get(reason, 0) + 1
        print(f"[stylize] {len(excluded)}/{len(rendered)} views excluded from baking "
              f"({', '.join(f'{r}: {n}' for r, n in sorted(reasons.items()))}): {sorted(excluded)}")
    if not stylized:
        raise SystemExit(f"[external] no stylized image found in {stylized_dir}; nothing to bake.")
    print(f"[external] {len(stylized)} stylized views from {stylized_dir}")
    return stylized, boxes
