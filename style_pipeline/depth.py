"""Per-view depth and camera geometry for an external stylizer that reprojects
one stylized view into another (noobai/scripts/propagate_3dgs.py).

Writes, next to renders/:
  renders_depth/<image_name>.npy  float16 (H, W) camera-space z of the surface:
                                  the rasterizer's alpha-weighted inverse depth
                                  divided by alpha, inverted. 0 where alpha < MIN_ALPHA.
  renders_depth/cameras.json      schema view_geometry/v1, per view: width, height,
                                  fx, fy, cx, cy and the world->camera rotation R
                                  (3x3, rows) and translation t, so that a world
                                  point X is at x = R X + t in camera space (x right,
                                  y down, z forward) and at pixel
                                  (fx x/z + cx, fy y/z + cy), with pixel centers on
                                  integer coordinates (gaussian_renderer's ndc2Pix).
"""
import json
import os

import numpy as np
import torch
from tqdm import tqdm

from gaussian_renderer import render
from style_pipeline.alpha import render_alpha
from utils.graphics_utils import fov2focal

SCHEMA = "view_geometry/v1"
MIN_ALPHA = 0.05


@torch.no_grad()
def render_depth(cam, gaussians, pipe, background):
    """-> (H, W) float tensor of camera-space z, 0 where alpha < MIN_ALPHA."""
    invdepth = render(cam, gaussians, pipe, background)["depth"][0]
    alpha = render_alpha(cam, gaussians, pipe)
    ok = (alpha >= MIN_ALPHA) & (invdepth > 0)
    z = torch.zeros_like(invdepth)
    z[ok] = alpha[ok] / invdepth[ok]
    return z


def camera_geometry(cam):
    w2c = cam.world_view_transform.transpose(0, 1).cpu().numpy().astype(np.float64)  # stored transposed
    w, h = cam.image_width, cam.image_height
    return {"width": w, "height": h, "fx": fov2focal(cam.FoVx, w), "fy": fov2focal(cam.FoVy, h),
            "cx": (w - 1) / 2.0, "cy": (h - 1) / 2.0,
            "R": w2c[:3, :3].tolist(), "t": w2c[:3, 3].tolist()}


def save_depth_views(cameras, gaussians, pipe, background, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    views = {}
    for cam in tqdm(cameras, desc="Rendering depth"):
        z = render_depth(cam, gaussians, pipe, background)
        np.save(os.path.join(out_dir, f"{cam.image_name}.npy"), z.cpu().numpy().astype(np.float16))
        views[cam.image_name] = dict(camera_geometry(cam), file=f"{cam.image_name}.npy")
    tmp = os.path.join(out_dir, "cameras.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"schema": SCHEMA, "min_alpha": MIN_ALPHA, "views": views}, f, indent=1)
    os.replace(tmp, os.path.join(out_dir, "cameras.json"))
