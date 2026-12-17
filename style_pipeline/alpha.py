"""Accumulated opacity (alpha) of the Gaussians from a camera: every Gaussian
coloured 1 and rasterized over a black background, the same quantity
export_bench.raster_colors renders. Goes through gaussian_renderer.render with
the run's own pipe, so anti-aliasing etc. match the colour renders exactly.

An external stylizer composites its output back onto the render's silhouette
with it (noobai/scripts/threedgs_io.py): baking keeps Gaussian positions
fixed, so any change of outline the stylizer draws can't be reproduced and
only turns into halos around the silhouette."""

import os

import torch
from PIL import Image
from tqdm import tqdm

from gaussian_renderer import render


@torch.no_grad()
def render_alpha(cam, gaussians, pipe):
    """-> (H, W) float tensor in [0, 1]."""
    ones = torch.ones_like(gaussians.get_xyz)
    black = torch.zeros(3, device=ones.device)
    return render(cam, gaussians, pipe, black, override_color=ones)["render"][0].clamp(0.0, 1.0)


def save_alpha_views(cameras, gaussians, pipe, out_dir):
    """Writes out_dir/<image_name>.png: 8-bit grayscale, round(alpha * 255)."""
    os.makedirs(out_dir, exist_ok=True)
    for cam in tqdm(cameras, desc="Rendering alpha"):
        alpha = render_alpha(cam, gaussians, pipe)
        a8 = (alpha * 255.0).round().to(torch.uint8).cpu().numpy()
        Image.fromarray(a8, mode="L").save(os.path.join(out_dir, f"{cam.image_name}.png"))
