"""Write the avatar-bench reference for a photoreal 3DGS model, and add 2D-only
methods next to it, without needing a baked point_cloud_stylized and without
wiping methods that are already there (export_bench.py does both).

    {out}/{exp}/{subject}/cameras/{train,orbit}.json
    {out}/{exp}/{subject}/reference/{renders,depth,alpha}/{split}/{cam}.{png,npy}
    {out}/{exp}/{subject}/{name}/renders/train/{cam}.png        (--add_2d)
    {out}/{exp}/{subject}/{name}/{renders,depth,alpha}/{train,orbit}/{cam}.{png,npy},
                                {name}/targets/train/{cam}.png  (--add_3d)

--reference renders the photoreal Gaussians (point_cloud/iteration_*; with
--face_only pruned to the face region exactly as export_bench.py does) on the
training cameras and on an orbit (export_bench.orbit_cameras) centered at the
median of the reference Gaussians. It refuses to replace an existing
cameras/ or reference/ unless --overwrite is given, since every method of the
subject is evaluated on those cameras.

--add_2d NAME=DIR (repeatable) copies one image per training camera from DIR
(file stem = camera id, e.g. Cam1_frame_00001.{png,jpg}) to
NAME/renders/train/{cam}.png. Every training camera must have an image whose
size equals the camera's width x height (2D-only methods are evaluated with
the reference depth and alpha, pixel for pixel). An existing NAME is replaced
only with --overwrite.

--add_3d NAME=PLY[:TARGETS_DIR] (repeatable) renders a baked Gaussian model on
the existing cameras/{train,orbit}.json (export_bench.render_all, same background
as --bg_color) and copies TARGETS_DIR/{cam}.png (the images it was baked
against; only the cameras found there) to NAME/targets/train/.

Usage: docker compose run --rm export-bench [opts] (docker-compose.yml).
"""
import argparse
import glob
import json
import os
import re
import shutil

import numpy as np
from PIL import Image


def train_cameras(model_dir):
    from export_bench import bench_camera
    with open(os.path.join(model_dir, "cameras.json")) as f:
        cj = json.load(f)
    return [bench_camera(os.path.splitext(c["img_name"])[0], c["rotation"], c["position"],
                         c["fx"], c["fy"], c["width"], c["height"]) for c in cj]


def write_reference(a, root):
    import torch
    from export_bench import orbit_cameras, render_all, save_view
    from scene import GaussianModel
    from style_pipeline.face_region import compute_face_region, prune_gaussians_to_region

    for sub in ("cameras", "reference"):
        d = os.path.join(root, sub)
        if os.path.exists(d):
            if not a.overwrite:
                raise SystemExit(f"[export-ref] {d} exists; pass --overwrite to replace it")
            shutil.rmtree(d)
    os.makedirs(os.path.join(root, "cameras"))
    bg = torch.tensor([float(v) for v in a.bg_color.split(",")], device="cuda")

    train = train_cameras(a.model_dir)
    iters = glob.glob(os.path.join(a.model_dir, "point_cloud", "iteration_*"))
    last = max(iters, key=lambda d: int(re.search(r"iteration_(\d+)", d).group(1)))
    g = GaussianModel(a.sh_degree)
    g.load_ply(os.path.join(last, "point_cloud.ply"))
    n0 = g.get_xyz.shape[0]
    if a.face_only:
        colmap_dir = os.path.join(a.model_dir, "colmap")
        c, r = compute_face_region(os.path.join(colmap_dir, "sparse", "0"), os.path.join(colmap_dir, "images"),
                                   conf_threshold=a.face_conf_threshold, hit_ratio_threshold=a.face_hit_ratio_threshold,
                                   margin_ratio=a.face_region_margin, distance_percentile=a.face_region_percentile)
        prune_gaussians_to_region(g, c, r)
    print(f"[export-ref] reference {last}: {n0} -> {g.get_xyz.shape[0]} Gaussians (face_only={a.face_only})")

    center = np.median(g.get_xyz.detach().cpu().numpy(), axis=0)
    orbit, span = orbit_cameras(train, center, a.n_orbit, a.orbit_span_scale)
    print(f"[export-ref] {len(train)} train cameras, {len(orbit)} orbit cameras over {span:.1f} deg")
    for split, cams in (("train", train), ("orbit", orbit)):
        with open(os.path.join(root, "cameras", f"{split}.json"), "w") as f:
            json.dump({"cams": cams, "order": [c["id"] for c in cams]}, f, indent=1)
        for c in cams:
            save_view(root, "reference", split, c["id"], *render_all(c, g, bg))
    with open(os.path.join(root, "reference", "export.json"), "w") as f:
        json.dump({"args": vars(a), "point_cloud": last, "num_gaussians": int(g.get_xyz.shape[0]),
                   "orbit_center": center.tolist(), "orbit_span_deg": span}, f, indent=1)


def add_2d(a, root, spec):
    name, sep, src = spec.partition("=")
    if not sep or not name or not src:
        raise SystemExit(f"[export-ref] --add_2d expects NAME=DIR, got {spec!r}")
    if name in ("reference", "cameras"):
        raise SystemExit(f"[export-ref] reserved method name {name!r}")
    cams_path = os.path.join(root, "cameras", "train.json")
    if not os.path.exists(cams_path):
        raise SystemExit(f"[export-ref] {cams_path} missing; run with --reference first")
    with open(cams_path) as f:
        cams = json.load(f)["cams"]
    files = {}
    for fn in os.listdir(src):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in (".png", ".jpg", ".jpeg"):
            if stem in files:
                raise SystemExit(f"[export-ref] {src}: two images for {stem}")
            files[stem] = os.path.join(src, fn)
    missing = [c["id"] for c in cams if c["id"] not in files]
    if missing:
        raise SystemExit(f"[export-ref] {src}: no image for {len(missing)} cameras, e.g. {missing[:5]}")
    bad = []
    for c in cams:
        with Image.open(files[c["id"]]) as im:
            if im.size != (c["width"], c["height"]):
                bad.append((c["id"], im.size, (c["width"], c["height"])))
    if bad:
        raise SystemExit(f"[export-ref] {src}: size differs from the camera for {len(bad)} images, e.g. {bad[:3]}")

    mdir = os.path.join(root, name)
    if os.path.exists(mdir):
        if not a.overwrite:
            raise SystemExit(f"[export-ref] {mdir} exists; pass --overwrite to replace it")
        shutil.rmtree(mdir)
    out = os.path.join(mdir, "renders", "train")
    os.makedirs(out)
    for c in cams:
        dst = os.path.join(out, f"{c['id']}.png")
        if files[c["id"]].lower().endswith(".png"):
            shutil.copy(files[c["id"]], dst)
        else:
            with Image.open(files[c["id"]]) as im:
                im.convert("RGB").save(dst)
    extra = sorted(set(files) - {c["id"] for c in cams})
    with open(os.path.join(mdir, "source.json"), "w") as f:
        json.dump({"source_dir": src, "num_images": len(cams), "ignored": extra}, f, indent=1)
    print(f"[export-ref] {name}: {len(cams)} train images from {src}" + (f" ({len(extra)} ignored)" if extra else ""))


def add_3d(a, root, spec):
    import torch
    from export_bench import render_all, save_view
    from scene import GaussianModel

    name, sep, rest = spec.partition("=")
    if not sep or not name or not rest:
        raise SystemExit(f"[export-ref] --add_3d expects NAME=PLY[:TARGETS_DIR], got {spec!r}")
    if name in ("reference", "cameras"):
        raise SystemExit(f"[export-ref] reserved method name {name!r}")
    ply, _, tdir = rest.partition(":")
    mdir = os.path.join(root, name)
    if os.path.exists(mdir):
        if not a.overwrite:
            raise SystemExit(f"[export-ref] {mdir} exists; pass --overwrite to replace it")
        shutil.rmtree(mdir)
    g = GaussianModel(a.sh_degree)
    g.load_ply(ply)
    bg = torch.tensor([float(v) for v in a.bg_color.split(",")], device="cuda")
    n = {}
    for split in ("train", "orbit"):
        path = os.path.join(root, "cameras", f"{split}.json")
        if not os.path.exists(path):
            raise SystemExit(f"[export-ref] {path} missing; run with --reference first")
        with open(path) as f:
            cams = json.load(f)["cams"]
        for c in cams:
            save_view(root, name, split, c["id"], *render_all(c, g, bg))
        n[split] = len(cams)
    n_t = 0
    if tdir:
        with open(os.path.join(root, "cameras", "train.json")) as f:
            ids = [c["id"] for c in json.load(f)["cams"]]
        out = os.path.join(mdir, "targets", "train")
        os.makedirs(out)
        for cid in ids:
            src = os.path.join(tdir, cid + ".png")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(out, cid + ".png"))
                n_t += 1
    with open(os.path.join(mdir, "source.json"), "w") as f:
        json.dump({"ply": ply, "targets_dir": tdir or None, "num_gaussians": int(g.get_xyz.shape[0]),
                   "num_targets": n_t, **{f"num_{k}": v for k, v in n.items()}}, f, indent=1)
    print(f"[export-ref] {name}: {g.get_xyz.shape[0]} Gaussians, train {n['train']} / orbit {n['orbit']} views, "
          f"{n_t} targets")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True, help="3DGS model directory (cameras.json, point_cloud/, colmap/)")
    p.add_argument("--out", required=True, help="avatar-bench outputs root")
    p.add_argument("--exp", required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--reference", action="store_true", help="write cameras/ and reference/")
    p.add_argument("--add_2d", action="append", default=[], metavar="NAME=DIR",
                   help="add a 2D-only method from a directory of per-camera images (repeatable)")
    p.add_argument("--add_3d", action="append", default=[], metavar="NAME=PLY[:TARGETS_DIR]",
                   help="add a baked 3DGS method rendered on cameras/ (repeatable)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing cameras/+reference/ or method")
    p.add_argument("--sh_degree", type=int, default=3)
    p.add_argument("--n_orbit", type=int, default=48)
    p.add_argument("--orbit_span_scale", type=float, default=1.0)
    p.add_argument("--bg_color", default="1,1,1", help="render background, R,G,B in [0,1]")
    p.add_argument("--face_only", action=argparse.BooleanOptionalAction, default=True,
                   help="prune the reference to the face region (export_bench.py / style_transfer.py --face_only)")
    p.add_argument("--face_conf_threshold", type=float, default=0.5)
    p.add_argument("--face_hit_ratio_threshold", type=float, default=0.5)
    p.add_argument("--face_region_percentile", type=float, default=90.0)
    p.add_argument("--face_region_margin", type=float, default=0.6)
    a = p.parse_args()
    if not a.reference and not a.add_2d and not a.add_3d:
        p.error("nothing to do: give --reference, --add_2d and/or --add_3d")

    root = os.path.join(a.out, a.exp, a.subject)
    os.makedirs(root, exist_ok=True)
    if a.reference:
        write_reference(a, root)
    for spec in a.add_2d:
        add_2d(a, root, spec)
    for spec in a.add_3d:
        add_3d(a, root, spec)
    print(f"[export-ref] wrote {root}")


if __name__ == "__main__":
    main()
