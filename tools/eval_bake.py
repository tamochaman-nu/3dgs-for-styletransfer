"""Evaluate a bake against the stylized views it was baked from.

  M1  bake residual: L1 / PSNR between final_renders and the stylized targets
      inside each view's clip (the region the bake loss covered). Positions are
      fixed and colour is view-independent (DC only), so the lower the
      residual, the more the stylized views agree with each other.
  M2  coverage: stylized views / all views, per camera (face_boxes.json).
  M3  sharpness: variance of the Laplacian of the grayscale final render
      inside each clip (and of the targets and the photoreal renders, for
      reference).
  M1s M1 inside the face silhouette only (renders_alpha >= 0.5): most of a
      clip is background, which matches trivially and inflates M1.
  M4  target consistency (needs renders_depth/): each target is compared with
      its --neighbours nearest views' targets, reprojected through the depth
      (pixels whose depths agree within --depth_tol), inside the silhouette;
      the same comparison on the photoreal renders gives the floor that comes
      from the reprojection itself (depth error, resampling, view-dependent
      shading). Target minus floor is the inconsistency the stylization added,
      which no view-independent bake can fit.

  # a NoobAI condition baked with --bake_out_subdir <cond> (targets: noobai/<cond>/)
  python3 tools/eval_bake.py --run output/sample03-noobai --cond s0.7_c0.6
  # any other bake, e.g. a DDPM run, scored on the same face crops
  python3 tools/eval_bake.py --face_boxes output/sample03-noobai/renders/face_boxes.json \\
      --final output/sample03-27243460/final_renders --targets output/sample03-27243460/stylized \\
      --out output/sample03-noobai/bakes/ddpm_baseline_eval.json

Writes eval.json next to the bake (bakes/<cond>/eval.json with --run/--cond)
and prints a one-line summary. Only needs numpy and OpenCV.
"""
import argparse
import json
import os

import cv2
import numpy as np


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    return {"median": round(float(np.median(v)), 4), "mean": round(float(v.mean()), 4),
            "p10": round(float(np.percentile(v, 10)), 4), "p90": round(float(np.percentile(v, 90)), 4)}


def laplacian_var(bgr):
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def psnr_of(mse):
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def load_alpha(render_dir, view):
    path = os.path.join(os.path.dirname(os.path.abspath(render_dir)), "renders_alpha", view["file"])
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE) if os.path.exists(path) else None


def target_consistency(boxes, target_dir, render_dir, depth_dir, neighbours, depth_tol, min_angle, max_angle):
    """M4 (see the module docstring). None if depth_dir has no cameras.json."""
    cams_path = os.path.join(depth_dir, "cameras.json")
    if not os.path.exists(cams_path):
        return None
    with open(cams_path) as f:
        geo = json.load(f)["views"]
    names = [n for n in sorted(boxes["views"]) if n in geo and os.path.exists(os.path.join(target_dir, boxes["views"][n]["file"]))]
    cam = {}
    for n in names:
        R, t = np.array(geo[n]["R"]), np.array(geo[n]["t"])
        cam[n] = (R, t, -R.T @ t)
    A, b = np.zeros((3, 3)), np.zeros(3)                 # point closest to every optical axis = head centre
    for n in names:
        d = cam[n][0][2]
        P = np.eye(3) - np.outer(d, d)
        A, b = A + P, b + P @ cam[n][2]
    centre = np.linalg.solve(A, b)
    dirs = {n: (cam[n][2] - centre) / np.linalg.norm(cam[n][2] - centre) for n in names}

    def load(n):
        v = boxes["views"][n]
        return {"depth": np.load(os.path.join(depth_dir, geo[n]["file"])).astype(np.float32),
                "alpha": load_alpha(render_dir, v),
                "target": cv2.imread(os.path.join(target_dir, v["file"])).astype(np.float32) / 255.0,
                "photoreal": cv2.imread(os.path.join(render_dir, v["file"])).astype(np.float32) / 255.0}

    out = {"target": {"l1": [], "psnr": []}, "photoreal": {"l1": [], "psnr": []}}
    for n in names:
        angles = {m: float(np.degrees(np.arccos(np.clip(dirs[n] @ dirs[m], -1, 1)))) for m in names if m != n}
        near = sorted((m for m in angles if min_angle <= angles[m] <= max_angle), key=angles.get)[:neighbours]
        if not near:
            continue
        a, g = load(n), geo[n]
        x0, y0, x1, y1 = boxes["views"][n]["clip"]
        sel = np.zeros(a["depth"].shape, bool)
        sel[y0:y1, x0:x1] = True
        sel &= a["depth"] > 0
        if a["alpha"] is not None:
            sel &= a["alpha"] >= 128
        ys, xs = np.nonzero(sel)
        z = a["depth"][ys, xs]
        R, t, _ = cam[n]
        xw = (np.stack([(xs - g["cx"]) / g["fx"] * z, (ys - g["cy"]) / g["fy"] * z, z], 1) - t) @ R
        err = {"target": [0.0, 0.0, 0], "photoreal": [0.0, 0.0, 0]}
        for m in near:
            bm, h = load(m), geo[m]
            Rm, tm, _ = cam[m]
            xc = xw @ Rm.T + tm
            zm = np.maximum(xc[:, 2], 1e-6)
            u = np.round(h["fx"] * xc[:, 0] / zm + h["cx"]).astype(int)
            v = np.round(h["fy"] * xc[:, 1] / zm + h["cy"]).astype(int)
            H, W = bm["depth"].shape
            ok = (xc[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            uu, vv = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
            ok &= np.abs(bm["depth"][vv, uu] - zm) < depth_tol * zm
            if bm["alpha"] is not None:
                ok &= bm["alpha"][vv, uu] >= 128
            for key in err:
                d = a[key][ys[ok], xs[ok]] - bm[key][vv[ok], uu[ok]]
                err[key][0] += float(np.abs(d).sum())
                err[key][1] += float((d ** 2).sum())
                err[key][2] += d.size
        for key, (l1, se, cnt) in err.items():
            if cnt:
                out[key]["l1"].append(l1 / cnt)
                out[key]["psnr"].append(psnr_of(se / cnt))
    return {key: {k: stats(v) for k, v in m.items()} for key, m in out.items()} | {
        "neighbours": neighbours, "depth_tol": depth_tol, "angle_range": [min_angle, max_angle],
        "views": len(out["target"]["l1"])}


def evaluate(face_boxes_path, final_dir, target_dir, render_dir):
    with open(face_boxes_path) as f:
        boxes = json.load(f)
    l1, psnr, sharp_final, sharp_target, sharp_render, per_view = [], [], [], [], [], {}
    l1_sil, psnr_sil = [], []
    missing = []
    for name, view in sorted(boxes["views"].items()):
        final_path, target_path = os.path.join(final_dir, view["file"]), os.path.join(target_dir, view["file"])
        if not (os.path.exists(final_path) and os.path.exists(target_path)):
            missing.append(name)
            continue
        x0, y0, x1, y1 = view["clip"]
        final = cv2.imread(final_path)[y0:y1, x0:x1]
        target = cv2.imread(target_path)[y0:y1, x0:x1]
        render = cv2.imread(os.path.join(render_dir, view["file"]))[y0:y1, x0:x1]
        diff = final.astype(np.float64) / 255.0 - target.astype(np.float64) / 255.0
        mse = float((diff ** 2).mean())
        v = {"l1": float(np.abs(diff).mean()), "psnr": psnr_of(mse), "sharpness": laplacian_var(final)}
        alpha = load_alpha(render_dir, view)
        if alpha is not None:
            sil = alpha[y0:y1, x0:x1] >= 128
            if sil.any():
                v["l1_silhouette"] = float(np.abs(diff[sil]).mean())
                v["psnr_silhouette"] = psnr_of(float((diff[sil] ** 2).mean()))
                l1_sil.append(v["l1_silhouette"]), psnr_sil.append(v["psnr_silhouette"])
        per_view[name] = {k: round(x, 4) for k, x in v.items()}
        l1.append(v["l1"]), psnr.append(v["psnr"]), sharp_final.append(v["sharpness"])
        sharp_target.append(laplacian_var(target)), sharp_render.append(laplacian_var(render))
    if not per_view:
        raise SystemExit(f"no view has both a final render ({final_dir}) and a target ({target_dir})")

    per_camera = {}
    for name in list(boxes["views"]) + list(boxes["skipped"]):
        cam = name.split("_frame_")[0]
        c = per_camera.setdefault(cam, {"stylized": 0, "total": 0})
        c["total"] += 1
        c["stylized"] += name in per_view
    total = len(boxes["views"]) + len(boxes["skipped"])
    return {
        "face_boxes": os.path.abspath(face_boxes_path), "final_dir": os.path.abspath(final_dir),
        "target_dir": os.path.abspath(target_dir),
        "M1_residual": {"l1": stats(l1), "psnr": stats(psnr)},
        "M1s_residual_silhouette": {"l1": stats(l1_sil), "psnr": stats(psnr_sil)} if l1_sil else None,
        "M2_coverage": {"stylized": len(per_view), "total": total, "ratio": round(len(per_view) / total, 4),
                        "per_camera": per_camera, "missing_outputs": missing},
        "M3_sharpness": {"final": stats(sharp_final), "target": stats(sharp_target), "photoreal": stats(sharp_render)},
        "views": per_view,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="run directory (with renders/face_boxes.json, noobai/<cond>/, bakes/<cond>/)")
    p.add_argument("--cond", help="--run: the condition (bakes/<cond>/ against noobai/<cond>/)")
    p.add_argument("--face_boxes", help="instead of --run/--cond: face_boxes.json giving each view's clip")
    p.add_argument("--final", help="instead of --run/--cond: directory of final renders")
    p.add_argument("--targets", help="instead of --run/--cond: directory of the stylized targets")
    p.add_argument("--renders", help="photoreal renders (default: renders/ next to face_boxes.json)")
    p.add_argument("--out", help="output json (default: bakes/<cond>/eval.json with --run/--cond)")
    p.add_argument("--depth", help="renders_depth/ for M4 (default: renders_depth/ next to renders/)")
    p.add_argument("--neighbours", type=int, default=2, help="M4: neighbouring views compared per view")
    p.add_argument("--depth_tol", type=float, default=0.06, help="M4: relative depth agreement")
    p.add_argument("--min_angle", type=float, default=3.0, help="M4: neighbours at least this far apart (deg)")
    p.add_argument("--max_angle", type=float, default=30.0, help="M4: and at most this far (deg)")
    p.add_argument("--no_m4", action="store_true", help="skip M4 (the slowest metric)")
    a = p.parse_args()
    if a.run and a.cond:
        face_boxes = os.path.join(a.run, "renders", "face_boxes.json")
        final, targets = os.path.join(a.run, "bakes", a.cond, "final_renders"), os.path.join(a.run, "noobai", a.cond)
        out = a.out or os.path.join(a.run, "bakes", a.cond, "eval.json")
    elif a.face_boxes and a.final and a.targets and a.out:
        face_boxes, final, targets, out = a.face_boxes, a.final, a.targets, a.out
    else:
        p.error("give --run and --cond, or --face_boxes, --final, --targets and --out")
    renders = a.renders or os.path.dirname(os.path.abspath(face_boxes))

    result = evaluate(face_boxes, final, targets, renders)
    if not a.no_m4:
        depth = a.depth or os.path.join(os.path.dirname(os.path.abspath(renders)), "renders_depth")
        with open(face_boxes) as f:
            boxes = json.load(f)
        result["M4_target_consistency"] = target_consistency(boxes, targets, renders, depth, a.neighbours,
                                                             a.depth_tol, a.min_angle, a.max_angle)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    m1, m2, m3 = result["M1_residual"], result["M2_coverage"], result["M3_sharpness"]
    print(f"M1 L1 {m1['l1']['median']:.4f} PSNR {m1['psnr']['median']:.2f} dB | "
          f"M2 {m2['stylized']}/{m2['total']} | M3 final {m3['final']['median']:.1f} "
          f"(target {m3['target']['median']:.1f}, photoreal {m3['photoreal']['median']:.1f})"
          + (f" | M1s PSNR {result['M1s_residual_silhouette']['psnr']['median']:.2f} dB"
             if result.get("M1s_residual_silhouette") else "")
          + (f" | M4 PSNR target {result['M4_target_consistency']['target']['psnr']['median']:.2f} / photoreal "
             f"{result['M4_target_consistency']['photoreal']['psnr']['median']:.2f} dB"
             if result.get("M4_target_consistency") else "") + f" -> {out}")


if __name__ == "__main__":
    main()
