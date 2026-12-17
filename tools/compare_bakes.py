"""Side-by-side grid of bake conditions: per view, the photoreal render, then for every condition the
stylized target it was baked to (noobai/<cond>/) and the bake's own render of that view
(bakes/<cond>/final_renders/), all cropped to the view's face square (renders/face_boxes.json).

Views default to the ones closest to --yaws (degrees around the head, 0 = the cameras' mean direction,
signed by the cameras' mean up axis), so the grid covers both sides.

  python3 tools/compare_bakes.py --out output/sample03-prop/review/cmp.jpg \\
      --cond flat_rr=output/sample03-prop:prop_flat_h4_bg_rr \\
      --cond flat_rr_30k=output/sample03-prop:prop_flat_h4_bg_rr:prop_flat_h4_bg_rr_it30000

Runs on the host (numpy + OpenCV only).
"""
import argparse
import json
import os

import cv2
import numpy as np


def look_at_point(centers, forwards):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in zip(centers, forwards):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    return np.linalg.solve(A, b)


def view_yaws(run):
    """image_name -> signed yaw in degrees around the head (cameras.json of the run)."""
    cams = json.load(open(os.path.join(run, "cameras.json")))
    centers = np.array([c["position"] for c in cams])
    rots = np.array([c["rotation"] for c in cams])
    target = look_at_point(centers, rots[:, :, 2])
    up = -rots[:, :, 1].mean(0)
    up /= np.linalg.norm(up)
    d = centers - target
    d -= np.outer(d @ up, up)
    front = d.mean(0)
    front /= np.linalg.norm(front)
    side = np.cross(up, front)
    yaw = np.degrees(np.arctan2(d @ side, d @ front))
    return {c["img_name"]: float(y) for c, y in zip(cams, yaw)}


def crop(path, square, size):
    img = cv2.imread(path)
    if img is None:
        out = np.full((size, size, 3), 200, np.uint8)
        cv2.putText(out, "missing", (10, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
        return out
    x0, y0, side = square
    h, w = img.shape[:2]
    canvas = np.full((side, side, 3), 255, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cond", action="append", required=True,
                   help="LABEL=RUN_DIR:COND[:BAKE] (repeatable; BAKE = bakes/ subdirectory, default COND)")
    p.add_argument("--out", required=True)
    p.add_argument("--views", nargs="*", default=None, help="image names (default: closest to --yaws)")
    p.add_argument("--yaws", type=float, nargs="*", default=[-75, -40, 0, 40, 75])
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args()

    conds = []
    for spec in a.cond:
        lab, rest = spec.split("=", 1)
        run, cond = rest.split(":", 1)
        cond, bake = cond.split(":", 1) if ":" in cond else (cond, cond)
        fb = json.load(open(os.path.join(run, "renders", "face_boxes.json")))
        conds.append((lab, run, cond, bake, fb))
    run0, fb0 = conds[0][1], conds[0][4]
    if a.views:
        views = a.views
    else:
        yaws = {k: v for k, v in view_yaws(run0).items() if k in fb0["views"]}
        views = [min(yaws, key=lambda n: abs(yaws[n] - y)) for y in a.yaws]
        print("views:", {n: round(yaws[n], 1) for n in views})
    rows = []
    for name in views:
        v0 = fb0["views"][name]
        tiles = [label(crop(os.path.join(run0, fb0["render_dir"], v0["file"]), v0["square"], a.size),
                       f"photoreal {name.split('.')[0]}")]
        for lab, run, cond, bake, fb in conds:
            v = fb["views"][name]
            tiles.append(label(crop(os.path.join(run, "noobai", cond, v["file"]), v["square"], a.size), f"{lab}: target"))
            tiles.append(label(crop(os.path.join(run, "bakes", bake, "final_renders", v["file"]), v["square"], a.size),
                               f"{lab}: baked"))
        rows.append(np.hstack(tiles))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{len(views)} views x {len(conds)} conditions -> {a.out}")


if __name__ == "__main__":
    main()
