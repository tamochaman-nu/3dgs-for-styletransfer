"""Orbit video of one or more Gaussian models side by side, from new cameras
around the head (not the training cameras), to check how a bake holds up
between and beyond the views it was fit to.

The orbit is centred on the point the training cameras look at (least-squares
intersection of their optical axes, from the run's cameras.json), swings
--yaw degrees each way around the cameras' mean up axis starting from their
mean viewing direction, and keeps the median training-camera distance times
--zoom, with the training cameras' median horizontal field of view (unless
--fov is given), so --zoom 1 frames the head about as the training views do.

  docker compose run --rm -T --entrypoint python3 style-transfer tools/orbit_video.py \\
      --run /workspace/output/sample03-noobai --out /workspace/output/sample03-noobai/review/orbit.mp4 \\
      --model photoreal=point_cloud/iteration_30000/point_cloud.ply \\
      --model ddpm=bakes/ddpm_fresh/point_cloud_stylized/point_cloud.ply \\
      --model noobai=bakes/s0.9_c0.9/point_cloud_stylized/point_cloud.ply

Model paths are relative to --run (or absolute). Needs ffmpeg (in the image).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaussian_renderer import render  # noqa: E402
from scene import GaussianModel  # noqa: E402
from scene.cameras import MiniCam  # noqa: E402
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2  # noqa: E402

PIPE = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)


def look_at_point(centers, forwards):
    """Least-squares point closest to every ray center + t * forward."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in zip(centers, forwards):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    return np.linalg.solve(A, b)


def orbit_cameras(cameras_json, yaw, frames, zoom, size, fov_deg, front_view=None):
    centers = np.array([c["position"] for c in cameras_json])
    rots = np.array([c["rotation"] for c in cameras_json])  # camera-to-world, columns = x right, y down, z forward
    forwards, ups = rots[:, :, 2], -rots[:, :, 1]
    target = look_at_point(centers, forwards)
    up = ups.mean(axis=0)
    up /= np.linalg.norm(up)
    if front_view is None:
        front = (centers - target).mean(axis=0)
        elevation = 0.0
    else:  # start from this training camera's direction, at its height above/below the target
        names = [c["img_name"] for c in cameras_json]
        front = centers[names.index(front_view)] - target
        front /= np.linalg.norm(front)
        elevation = float(np.arcsin(np.clip(front.dot(up), -1, 1)))
    front -= up * front.dot(up)
    front /= np.linalg.norm(front)
    side = np.cross(up, front)
    dist = float(np.median(np.linalg.norm(centers - target, axis=1))) * zoom
    if fov_deg is None:
        fov_deg = float(np.median([np.degrees(focal2fov(c["fx"], c["width"])) for c in cameras_json]))
    f = size / 2 / np.tan(np.radians(fov_deg) / 2)
    angles = np.concatenate([np.linspace(0, yaw, frames // 4), np.linspace(yaw, -yaw, frames // 2),
                             np.linspace(-yaw, 0, frames - frames // 4 - frames // 2)])
    cams = []
    for a in np.radians(angles):
        C = target + dist * (np.cos(elevation) * (np.cos(a) * front + np.sin(a) * side) + np.sin(elevation) * up)
        fwd = (target - C) / np.linalg.norm(target - C)
        right = np.cross(-up, fwd)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd])  # world -> camera
        world_view = torch.tensor(getWorld2View2(R.T, -R @ C)).transpose(0, 1).float().cuda()
        fov = focal2fov(f, size)
        proj = getProjectionMatrix(0.01, 100.0, fov, fov).transpose(0, 1).float().cuda()
        cams.append(MiniCam(size, size, fov, fov, 0.01, 100.0, world_view,
                            world_view.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)))
    return cams


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run directory (cameras.json; model paths are relative to it)")
    p.add_argument("--model", action="append", required=True, help="LABEL=PATH to a point_cloud.ply (repeatable)")
    p.add_argument("--out", required=True, help="output .mp4")
    p.add_argument("--yaw", type=float, default=80.0, help="degrees each way from the mean view")
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--zoom", type=float, default=1.0, help="distance as a multiple of the median camera distance")
    p.add_argument("--size", type=int, default=600)
    p.add_argument("--fov", type=float, default=None, help="degrees (default: the training cameras' median)")
    p.add_argument("--bg", default="255,255,255", help="background R,G,B")
    p.add_argument("--front-view", default=None,
                   help="training image name (cameras.json img_name) to centre the orbit on, keeping its elevation "
                        "(default: the cameras' mean direction, level with the target)")
    a = p.parse_args()

    with open(os.path.join(a.run, "cameras.json")) as f:
        cams = orbit_cameras(json.load(f), a.yaw, a.frames, a.zoom, a.size, a.fov, a.front_view)
    models = []
    for spec in a.model:
        label, path = spec.split("=", 1)
        g = GaussianModel(3)
        g.load_ply(path if os.path.isabs(path) else os.path.join(a.run, path))
        models.append((label, g))
    bg = torch.tensor([int(c) / 255.0 for c in a.bg.split(",")], device="cuda")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        with torch.no_grad():
            for i, cam in enumerate(cams):
                tiles = []
                for label, g in models:
                    img = render(cam, g, PIPE, bg)["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                    img = cv2.cvtColor((img * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
                    cv2.putText(img, label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
                    tiles.append(img)
                cv2.imwrite(os.path.join(tmp, f"{i:04d}.png"), np.hstack(tiles))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                        os.path.join(tmp, "%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out],
                       check=True)
    print(f"{len(cams)} frames, {len(models)} models -> {a.out}")


if __name__ == "__main__":
    main()
