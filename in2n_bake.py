"""Bake external target images onto a photoreal 3DGS model (one round of the
Instruct-NeRF2NeRF-style iterative dataset update), reusing
style_transfer.bake_and_optimize_color unchanged.

Start model: --init_ply (e.g. the previous round's point_cloud_stylized), or the
photo model's point_cloud/iteration_* pruned to the face region (--face_only,
same region and defaults as style_transfer.py --face_only).

Targets: --targets_dir/<stem>.png (full-frame images, same size as the camera),
for the views in --views (stems, comma separated; empty = every target found).
The loss of each view is restricted to a box: the bounding box of
--masks_dir/<stem>.png >= --mask_threshold (the paste-back weight, 0-255),
grown by --box_margin of its size on each side. Baking options default to
style_transfer.py's (see the line numbers in the help).

Outputs (--out_dir):
  point_cloud_stylized/point_cloud.ply, final_renders/  (bake_and_optimize_color)
  targets/<stem>.png   the targets actually baked against (after --keep)
  renders/<stem>.png   every training view rendered after baking (or, with
                       --render_only, the start model without baking)
  in2n_bake.json       options, views, boxes, Gaussian counts

--schedule_out PATH writes the order in which views join the targets and exits:
each view outside --schedule_seed (stems) gets its smallest angle between optical
axes to a seed view (the angle avatar-bench geo_warp uses for pairs); sorted by
that angle, they are split into --schedule_rounds groups of (nearly) equal size.
  {"seed": [...], "rounds": [[views of round 1], ...], "angle_deg": {view: angle}}

--project_view STEM --project_image PNG --project_out DIR projects one view's target onto
the start model's surface for every training view and exits (the frontal-decal scheme: the
best converted view is shared by all views, the rest is converted per view):
  for each view v, every pixel is lifted to 3D with v's depth (rendered from the start model,
  alpha-normalized camera z as in export_bench.render_all) and looked up in the source view;
  it is covered when it is visible from the source (relative depth difference below
  --project_depth_tol), its surface (normal from v's depth) faces the source within
  --project_max_angle degrees (linear ramp over the last --project_angle_ramp degrees), and it
  lies in the source's head mask (--masks_dir/STEM.png, soft). The cover is blurred by
  --project_feather pixels. Normals: central differences of the point map box-filtered over
  --project_normal_smooth pixels (3DGS depth is bumpy at the scale of single Gaussians).
  DIR/proj/<v>.png       the projected image (white where not covered)
  DIR/cover/<v>.png      cover weight (0-255)
  DIR/composite/<v>.png  start render x (1 - cover) + projection x cover
  DIR/renders/<v>.png    start render;  DIR/project.json  options and per-view cover area
--keep DIR:MASKDIR (baking, repeatable, applied in the given order): target = target x (1 - m)
+ DIR/<v>.png x m with m = MASKDIR/<v>.png / 255. E.g. first the start render where the face
interior mask is (so the face is not taught by the per-view SDEdit), then composite/ where
cover/ is (so the covered part of every view is the shared projection).

Usage: docker compose run --rm in2n-bake [opts] (docker-compose.yml).
"""
import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
import torchvision
from PIL import Image

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from style_pipeline.face_region import compute_face_region, prune_gaussians_to_region
from style_transfer import bake_and_optimize_color
from utils.general_utils import safe_state


def stem_of(cam):
    return os.path.splitext(cam.image_name)[0]


def mask_box(path, threshold, margin, w, h):
    m = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    if m.shape != (h, w):
        raise SystemExit(f"{path}: size {m.shape[::-1]} differs from the camera {w}x{h}")
    ys, xs = np.nonzero(m >= threshold)
    if len(ys) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mx, my = int(round((x1 - x0) * margin)), int(round((y1 - y0) * margin))
    return (max(int(x0) - mx, 0), max(int(y0) - my, 0), min(int(x1) + mx, w), min(int(y1) + my, h))


@torch.no_grad()
def render_all(scene, gaussians, pipe, background, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for cam in scene.getTrainCameras():
        image = render(cam, gaussians, pipe, background)["render"].clamp(0, 1)
        torchvision.utils.save_image(image, os.path.join(out_dir, f"{stem_of(cam)}.png"))


def intrinsics(cam):
    w, h = int(cam.image_width), int(cam.image_height)
    fx, fy = w / (2 * np.tan(cam.FoVx / 2)), h / (2 * np.tan(cam.FoVy / 2))
    return w, h, fx, fy, w / 2, h / 2


@torch.no_grad()
def depth_alpha(cam, g, pipe):
    """alpha-normalized camera z and alpha (as export_bench.render_all), [H x W] each."""
    zero = torch.zeros(3, device="cuda")
    w2c = cam.world_view_transform.T
    z = g.get_xyz @ w2c[2, :3] + w2c[2, 3]
    zmax = float(z.abs().max())
    alpha = render(cam, g, pipe, zero, override_color=torch.ones_like(g.get_xyz))["render"][0]
    zs = render(cam, g, pipe, zero, override_color=(z / zmax)[:, None].repeat(1, 3))["render"][0] * zmax
    return torch.where(alpha > 1e-6, zs / alpha.clamp_min(1e-6), torch.zeros_like(zs)), alpha


def load_rgb(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)


def load_gray(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0)


def sample(img, u, v):
    """bilinear lookup of img [C x H x W] at continuous pixel coords u, v [h x w] (0 = left/top edge)."""
    _, H, W = img.shape
    grid = torch.stack([2 * u / W - 1, 2 * v / H - 1], -1)[None]
    return torch.nn.functional.grid_sample(img[None], grid, mode="bilinear", padding_mode="zeros",
                                           align_corners=False)[0]


def save_img(t, path):
    torchvision.utils.save_image(t.clamp(0, 1), path)


@torch.no_grad()
def project_views(scene, g, pipe, background, args):
    cams = {stem_of(c): c for c in scene.getTrainCameras()}
    if args.project_view not in cams:
        raise SystemExit(f"[in2n-bake] --project_view {args.project_view}: no such camera")
    src = cams[args.project_view]
    W, H, fx, fy, cx, cy = intrinsics(src)
    img = load_rgb(args.project_image).cuda()
    if tuple(img.shape[1:]) != (H, W):
        raise SystemExit(f"[in2n-bake] {args.project_image}: size {tuple(img.shape[1:])} vs camera {(H, W)}")
    mask = load_gray(os.path.join(args.masks_dir, args.project_view + ".png")).cuda()[None]
    d_s, a_s = depth_alpha(src, g, pipe)
    w2c_s = src.world_view_transform.T
    c_s = src.camera_center
    cos_max = np.cos(np.radians(args.project_max_angle))
    cos_ramp = np.cos(np.radians(max(args.project_max_angle - args.project_angle_ramp, 0)))
    out = args.project_out
    for sub in ("proj", "cover", "composite", "renders"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    area = {}
    for k, cam in cams.items():
        w, h, fxv, fyv, cxv, cyv = intrinsics(cam)
        d, a = depth_alpha(cam, g, pipe)
        ys, xs = torch.meshgrid(torch.arange(h, device="cuda") + 0.5, torch.arange(w, device="cuda") + 0.5,
                                indexing="ij")
        pc = torch.stack([(xs - cxv) / fxv * d, (ys - cyv) / fyv * d, d], 0)        # camera coords [3 x h x w]
        w2c = cam.world_view_transform.T
        pw = torch.einsum("ij,jhw->ihw", w2c[:3, :3].T, pc - w2c[:3, 3, None, None])  # world
        # normal from the (smoothed) point map, oriented towards this camera
        ks = 2 * (args.project_normal_smooth // 2) + 1
        ps = torch.nn.functional.avg_pool2d(pw[None], ks, 1, ks // 2, count_include_pad=False)[0]
        dx = torch.nn.functional.pad(ps[:, :, 2:] - ps[:, :, :-2], (1, 1))
        dy = torch.nn.functional.pad(ps[:, 2:, :] - ps[:, :-2, :], (0, 0, 1, 1))
        n = torch.nn.functional.normalize(torch.cross(dx, dy, dim=0), dim=0)
        to_v = torch.nn.functional.normalize(cam.camera_center[:, None, None] - pw, dim=0)
        n = torch.where((n * to_v).sum(0, keepdim=True) < 0, -n, n)
        cos = (n * torch.nn.functional.normalize(c_s[:, None, None] - pw, dim=0)).sum(0)
        # into the source view
        qs = torch.einsum("ij,jhw->ihw", w2c_s[:3, :3], pw) + w2c_s[:3, 3, None, None]
        zq = qs[2].clamp_min(1e-6)
        u, v = fx * qs[0] / zq + cx, fy * qs[1] / zq + cy
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (qs[2] > 0)
        ds = sample(d_s[None], u, v)[0]
        vis = (qs[2] - ds).abs() < args.project_depth_tol * qs[2]
        valid = inside & vis & (a > 0.5) & (sample(a_s[None], u, v)[0] > 0.5)
        ramp = ((cos - cos_max) / max(cos_ramp - cos_max, 1e-6)).clamp(0, 1)
        cover = valid.float() * ramp * sample(mask, u, v)[0]
        if args.project_feather > 0:
            k_ = int(2 * round(2 * args.project_feather) + 1)
            cover = torchvision.transforms.functional.gaussian_blur(cover[None, None], k_, args.project_feather)[0, 0]
        proj = sample(img, u, v)
        rgb = render(cam, g, pipe, background)["render"].clamp(0, 1)
        save_img(torch.where(cover[None] > 0, proj, torch.ones_like(proj)), os.path.join(out, "proj", k + ".png"))
        save_img(cover[None], os.path.join(out, "cover", k + ".png"))
        save_img(rgb * (1 - cover[None]) + proj * cover[None], os.path.join(out, "composite", k + ".png"))
        save_img(rgb, os.path.join(out, "renders", k + ".png"))
        area[k] = float(cover.sum() / max(float(a.gt(0.5).sum()), 1.0))
    with open(os.path.join(out, "project.json"), "w") as f:
        json.dump({"args": {k: v for k, v in vars(args).items() if k.startswith("project") or k in
                            ("masks_dir", "init_ply", "face_only")}, "cover_over_alpha": area}, f, indent=1)
    print(f"[in2n-bake] projected {args.project_view} onto {len(cams)} views -> {out}")


def optical_axis(cam):
    w2c = cam.world_view_transform.T.cpu().numpy()  # stored transposed
    return w2c[2, :3] / np.linalg.norm(w2c[2, :3])


def write_schedule(scene, args):
    cams = {stem_of(c): c for c in scene.getTrainCameras()}
    seed = [v for v in args.schedule_seed.split(",") if v]
    bad = [v for v in seed if v not in cams]
    if not seed or bad:
        raise SystemExit(f"[in2n-bake] --schedule_seed: unknown or empty {bad}")
    axes = {k: optical_axis(c) for k, c in cams.items()}
    ang = {}
    for k in cams:
        if k in seed:
            continue
        cos = max(float(np.clip(axes[k] @ axes[s], -1, 1)) for s in seed)
        ang[k] = float(np.degrees(np.arccos(cos)))
    order = sorted(ang, key=lambda k: (ang[k], k))
    rounds = [list(r) for r in np.array_split(np.array(order, dtype=object), args.schedule_rounds)]
    os.makedirs(os.path.dirname(args.schedule_out) or ".", exist_ok=True)
    with open(args.schedule_out, "w") as f:
        json.dump({"seed": seed, "rounds": rounds, "angle_deg": ang}, f, indent=1)
    for i, r in enumerate(rounds, 1):
        print(f"[in2n-bake] round {i}: {len(r)} views, angle {ang[r[0]]:.1f}-{ang[r[-1]]:.1f} deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    parser.add_argument("--model_dir", required=True, help="photo 3DGS output dir (colmap/, point_cloud/)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--init_ply", default="", help="start from this ply instead of point_cloud/iteration_*")
    parser.add_argument("--render_only", action="store_true", help="only render the start model to out_dir/renders")
    parser.add_argument("--targets_dir", default="")
    parser.add_argument("--masks_dir", default="")
    parser.add_argument("--views", default="", help="stems to bake against (comma separated); empty = all targets")
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument("--box_margin", type=float, default=0.1)
    parser.add_argument("--bg", default="1,1,1", help="background R,G,B in [0,1]")
    # Same as style_transfer.py --face_only (467-494), applied only when starting from point_cloud/iteration_*.
    parser.add_argument("--face_only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--face_conf_threshold", type=float, default=0.5)
    parser.add_argument("--face_hit_ratio_threshold", type=float, default=0.5)
    parser.add_argument("--face_region_percentile", type=float, default=90.0)
    parser.add_argument("--face_region_margin", type=float, default=0.6)
    # Baking: defaults of style_transfer.py (500-520).
    parser.add_argument("--style_iterations", type=int, default=3000)
    parser.add_argument("--style_lr", type=float, default=0.01)
    parser.add_argument("--bake_geometry", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bake_geometry_lr_scale", type=float, default=0.1)
    parser.add_argument("--bake_densify_until", type=int, default=1500)
    parser.add_argument("--bake_densification_interval", type=int, default=100)
    parser.add_argument("--bake_lambda_edge", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--schedule_out", default="", help="write the view schedule (json) and exit")
    parser.add_argument("--schedule_seed", default="", help="seed views (stems, comma separated)")
    parser.add_argument("--schedule_rounds", type=int, default=4)
    parser.add_argument("--project_view", default="", help="project this view's target and exit")
    parser.add_argument("--project_image", default="")
    parser.add_argument("--project_out", default="")
    parser.add_argument("--project_max_angle", type=float, default=60.0)
    parser.add_argument("--project_angle_ramp", type=float, default=10.0)
    parser.add_argument("--project_depth_tol", type=float, default=0.02)
    parser.add_argument("--project_feather", type=float, default=2.0)
    parser.add_argument("--project_normal_smooth", type=int, default=31, help="box filter (px) of the point map for normals")
    parser.add_argument("--keep", action="append", default=[], metavar="DIR:MASKDIR",
                        help="replace targets by DIR/<v>.png weighted by MASKDIR/<v>.png (repeatable, in order)")
    args = parser.parse_args()
    args.source_path = os.path.join(args.model_dir, "colmap")
    args.model_path = args.model_dir

    safe_state(False)
    torch.manual_seed(args.seed)
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset, opt, pipe = lp.extract(args), op.extract(args), pp.extract(args)
    background = torch.tensor([float(v) for v in args.bg.split(",")], dtype=torch.float32, device="cuda")
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
    if args.schedule_out:
        write_schedule(scene, args)
        return
    info = {"args": vars(args), "start": None}
    if args.init_ply:
        gaussians.load_ply(args.init_ply)
        info["start"] = args.init_ply
    else:
        info["start"] = f"point_cloud/iteration_{scene.loaded_iter}"
        if args.face_only:
            colmap_dir = args.source_path
            c, r = compute_face_region(os.path.join(colmap_dir, "sparse", "0"), os.path.join(colmap_dir, "images"),
                                       conf_threshold=args.face_conf_threshold,
                                       hit_ratio_threshold=args.face_hit_ratio_threshold,
                                       margin_ratio=args.face_region_margin,
                                       distance_percentile=args.face_region_percentile)
            prune_gaussians_to_region(gaussians, c, r)
    info["start_gaussians"] = int(gaussians.get_xyz.shape[0])
    print(f"[in2n-bake] start {info['start']}: {info['start_gaussians']} Gaussians")
    if args.project_view:
        project_views(scene, gaussians, pipe, background, args)
        return
    os.makedirs(args.out_dir, exist_ok=True)

    if not args.render_only:
        cams = {stem_of(c): c for c in scene.getTrainCameras()}
        avail = sorted(os.path.splitext(f)[0] for f in os.listdir(args.targets_dir) if f.endswith(".png"))
        views = [v for v in args.views.split(",") if v] or avail
        bad = [v for v in views if v not in cams or v not in avail]
        if bad:
            raise SystemExit(f"[in2n-bake] no camera or target for {bad}")
        stylized, boxes = {}, {}
        for v in views:
            cam = cams[v]
            w, h = int(cam.image_width), int(cam.image_height)
            box = mask_box(os.path.join(args.masks_dir, v + ".png"), args.mask_threshold, args.box_margin, w, h)
            if box is None:
                print(f"[in2n-bake] {v}: empty mask, skipped")
                continue
            t = load_rgb(os.path.join(args.targets_dir, v + ".png"))
            if tuple(t.shape[1:]) != (h, w):
                raise SystemExit(f"[in2n-bake] {v}: target {tuple(t.shape[1:])} vs camera {(h, w)}")
            for spec in args.keep:
                kd, _, km = spec.partition(":")
                m = load_gray(os.path.join(km, v + ".png"))[None]
                t = t * (1 - m) + load_rgb(os.path.join(kd, v + ".png")) * m
            stylized[cam.image_name] = t
            boxes[cam.image_name] = box
            os.makedirs(os.path.join(args.out_dir, "targets"), exist_ok=True)
            save_img(t, os.path.join(args.out_dir, "targets", v + ".png"))  # what is actually baked against
        info["views"] = {os.path.splitext(k)[0]: list(b) for k, b in boxes.items()}
        print(f"[in2n-bake] baking against {len(stylized)} views")
        bake_and_optimize_color(scene, gaussians, pipe, background, stylized, boxes, opt,
                                SimpleNamespace(**vars(args)), args.out_dir)
    info["end_gaussians"] = int(gaussians.get_xyz.shape[0])
    render_all(scene, gaussians, pipe, background, os.path.join(args.out_dir, "renders"))
    with open(os.path.join(args.out_dir, "in2n_bake.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[in2n-bake] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
