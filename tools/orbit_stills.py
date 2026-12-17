"""学習に使っていない新しい視点から、複数の 3DGS を静止画でレンダリングする（修論の図用）。

視点は頭の中心（全カメラの光軸に最も近い点）の周りに、--front-view の学習カメラの方向を基準として
方位 --yaws（度）・仰角 --elevs（度、基準からの差）で置く。距離・画角は orbit_video.py と同じ。
各視点について、学習カメラの方向との最小角度（頭の中心から見た角度）を stills.json に書く。

  docker compose run --rm -T --entrypoint python3 style-transfer tools/orbit_stills.py \\
      --run /workspace/output/sample04-prop --front-view Cam3_frame_00016.jpg --out /workspace/output/x \\
      --model base=bakes/bk_base/point_cloud_stylized/point_cloud.ply --yaws -60 -30 30 60 --elevs 0 20
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaussian_renderer import render  # noqa: E402
from scene import GaussianModel  # noqa: E402
from scene.cameras import MiniCam  # noqa: E402
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2  # noqa: E402

from tools.orbit_video import PIPE, look_at_point  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--model", action="append", required=True, help="LABEL=PATH（--run からの相対パス可）")
    p.add_argument("--out", required=True, help="出力ディレクトリ（<LABEL>_<yaw>_<elev>.png と stills.json）")
    p.add_argument("--front-view", required=True)
    p.add_argument("--yaws", type=float, nargs="+", required=True)
    p.add_argument("--elevs", type=float, nargs="+", default=[0.0])
    p.add_argument("--zoom", type=float, default=1.0)
    p.add_argument("--size", type=int, default=768)
    p.add_argument("--fov", type=float, default=None)
    a = p.parse_args()

    cams_json = json.load(open(os.path.join(a.run, "cameras.json")))
    centers = np.array([c["position"] for c in cams_json])
    rots = np.array([c["rotation"] for c in cams_json])
    target = look_at_point(centers, rots[:, :, 2])
    up = -rots[:, :, 1].mean(axis=0)
    up /= np.linalg.norm(up)
    names = [c["img_name"] for c in cams_json]
    front = centers[names.index(a.front_view)] - target
    front /= np.linalg.norm(front)
    elev0 = float(np.degrees(np.arcsin(np.clip(front.dot(up), -1, 1))))
    flat = front - up * front.dot(up)
    flat /= np.linalg.norm(flat)
    side = np.cross(up, flat)
    dist = float(np.median(np.linalg.norm(centers - target, axis=1))) * a.zoom
    fov_deg = a.fov or float(np.median([np.degrees(focal2fov(c["fx"], c["width"])) for c in cams_json]))
    f = a.size / 2 / np.tan(np.radians(fov_deg) / 2)
    dirs = (centers - target) / np.linalg.norm(centers - target, axis=1, keepdims=True)

    models = []
    for spec in a.model:
        label, path = spec.split("=", 1)
        g = GaussianModel(3)
        g.load_ply(path if os.path.isabs(path) else os.path.join(a.run, path))
        models.append((label, g))
    bg = torch.tensor([1.0, 1.0, 1.0], device="cuda")
    os.makedirs(a.out, exist_ok=True)
    info = {}
    for yaw in a.yaws:
        for de in a.elevs:
            az, el = np.radians(yaw), np.radians(elev0 + de)
            u = np.cos(el) * (np.cos(az) * flat + np.sin(az) * side) + np.sin(el) * up
            C = target + dist * u
            fwd = (target - C) / np.linalg.norm(target - C)
            right = np.cross(-up, fwd)
            right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            R = np.stack([right, down, fwd])
            wv = torch.tensor(getWorld2View2(R.T, -R @ C)).transpose(0, 1).float().cuda()
            fov = focal2fov(f, a.size)
            proj = getProjectionMatrix(0.01, 100.0, fov, fov).transpose(0, 1).float().cuda()
            cam = MiniCam(a.size, a.size, fov, fov, 0.01, 100.0, wv, wv.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0))
            ang = np.degrees(np.arccos(np.clip(dirs @ u, -1, 1)))
            key = f"{yaw:+.0f}_{de:+.0f}"
            info[key] = {"yaw": yaw, "elev_offset": de, "nearest_train_deg": float(ang.min()),
                         "nearest_train": names[int(ang.argmin())],
                         "from_front_deg": float(np.degrees(np.arccos(np.clip(u @ front, -1, 1))))}
            with torch.no_grad():
                for label, g in models:
                    img = render(cam, g, PIPE, bg)["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                    cv2.imwrite(os.path.join(a.out, f"{label}_{key}.png"),
                                cv2.cvtColor((img * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    json.dump(info, open(os.path.join(a.out, "stills.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
