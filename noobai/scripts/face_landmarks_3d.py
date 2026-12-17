"""顔の特徴点（眉・目・鼻・口）の 3D 位置を求める（propagate_3dgs.py --landmarks 用）。

各視点の 3DGS のレンダリング画像（顔クロップ）で OpenPose の顔の特徴点（70 点）を検出し、
--min-points 点以上を検出できた視点（正面寄り）から、特徴点ごとにカメラの光線の交点を最小二乗で求める
（三角測量。3DGS の深度は精度が低いので使わない）。再投影誤差の大きい視点は外して解き直す。
あごの輪郭（0〜16）は見る向きで位置が変わる輪郭線なので、あご先付近（6〜10）だけを、顔の正面から
--chin-max-angle 度以内の視点（輪郭がほぼ顔の表面の同じ場所に出る）から求める（propagate_3dgs.py の
--landmark-style anime_chin で、正面寄りの視点にあごの位置を描くため）。

必要なもの: renders/, renders/face_boxes.json, renders_depth/cameras.json（style_transfer.py --stop_after_render）。

例（コンテナ内）:
  python scripts/face_landmarks_3d.py --run /data/3dgs/sample03-prop
出力: <run>/face_landmarks/{landmarks3d.json, check.jpg（投影した特徴点。赤 = 見えている、灰 = 隠れている）}
"""
import common  # 警告フィルタを先に設定するため最初に import する

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import threedgs_io as io

SCHEMA = "face_landmarks3d/v1"
FIRST = 17          # 0〜16 はあごの輪郭（視点依存）なので、正面寄りの視点のあご先（CHIN）だけを別に求める
NUM = 70
CHIN = range(6, 11)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--min-points", type=int, default=60, help="この数以上の特徴点を検出できた視点だけを使う")
    p.add_argument("--min-views", type=int, default=3, help="特徴点ごとに必要な視点の数")
    p.add_argument("--size", type=int, default=768, help="検出時のクロップの解像度")
    p.add_argument("--max-error", type=float, default=4.0, help="再投影誤差（画素）の許容値の下限")
    p.add_argument("--chin-max-angle", type=float, default=25.0,
                   help="あご先（6〜10）を求めるのに使う視点の、顔の正面からの角度の上限（0 で求めない）")
    return p.parse_args()


def camera(g):
    R, t = np.array(g["R"]), np.array(g["t"])
    return R, t, -R.T @ t


def ray(g, u, v):
    R, t, C = camera(g)
    d = R.T @ np.array([(u - g["cx"]) / g["fx"], (v - g["cy"]) / g["fy"], 1.0])
    return C, d / np.linalg.norm(d)


def triangulate(rays):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    return np.linalg.solve(A, b)


def face_front(points):
    """(顔の正面の向きの単位ベクトル, 鼻先) を目・口・鼻先（30）の 3D 位置から求める。points は {番号: 3D 位置}。"""
    P = {int(k): np.asarray(v) for k, v in points.items()}
    le, re = np.mean([P[k] for k in range(36, 42)], 0), np.mean([P[k] for k in range(42, 48)], 0)
    mouth = np.mean([P[k] for k in range(48, 60)], 0)
    n = np.cross(re - le, mouth - (le + re) / 2)
    n /= np.linalg.norm(n)
    if n @ (P[30] - (le + re + mouth) / 3) < 0:
        n = -n
    return n, P[30]


def solve_point(obs, geo, min_views, max_error):
    """obs = [(視点名, (u, v))] から三角測量し、再投影誤差の大きい視点を外して解き直す -> (X, 使った obs, 誤差)。"""
    X = triangulate([ray(geo[n], *uv) for n, uv in obs])
    for _ in range(2):
        err = np.array([np.linalg.norm(project(geo[n], X)[0] - np.array(uv)) for n, uv in obs])
        keep = err <= max(3 * np.median(err), max_error)
        if keep.all() or keep.sum() < min_views:
            break
        obs = [o for o, k in zip(obs, keep) if k]
        X = triangulate([ray(geo[n], *uv) for n, uv in obs])
    err = np.array([np.linalg.norm(project(geo[n], X)[0] - np.array(uv)) for n, uv in obs])
    return X, obs, err


def project(g, X):
    R, t, _ = camera(g)
    x = R @ X + t
    return np.array([g["fx"] * x[0] / x[2] + g["cx"], g["fy"] * x[1] / x[2] + g["cy"]]), x[2]


def main():
    args = parse_args()
    run = Path(args.run)
    fb, _ = io.load_face_boxes(run)
    geo = json.loads((run / "renders_depth" / "cameras.json").read_text())["views"]
    from controlnet_aux.open_pose import OpenposeDetector
    det = OpenposeDetector.from_pretrained(common.ANNOTATORS)
    det.to("cuda")

    detections = {}                                   # 視点名 -> {特徴点番号: (u, v)}（全体画像の画素）
    jaw = {}                                          # 視点名 -> {あご先の番号: (u, v)}
    for name, v in fb["views"].items():
        render, _ = io.load_view(run, fb, name)
        x0, y0, side = v["square"]
        img = np.asarray(Image.fromarray(io.crop_square(render, v["square"], tuple(fb["bg_color"])))
                         .resize((args.size, args.size), Image.LANCZOS))
        poses = det.detect_poses(img[:, :, ::-1].copy(), include_hand=False, include_face=True)
        faces = [p.face for p in poses if p.face is not None]
        if not faces:
            continue
        face = max(faces, key=lambda f: sum(k is not None for k in f))
        pts = {i: (x0 + k.x * side, y0 + k.y * side) for i, k in enumerate(face) if k is not None and i >= FIRST}
        if len(pts) + FIRST >= args.min_points:
            detections[name] = pts
            jaw[name] = {i: (x0 + face[i].x * side, y0 + face[i].y * side) for i in CHIN if face[i] is not None}
    print(f"{len(detections)} 視点で特徴点を検出（{args.min_points} 点以上）")
    if len(detections) < args.min_views:
        raise SystemExit("特徴点を検出できた視点が足りません")

    points, stats = {}, {}
    for i in range(FIRST, NUM):
        obs = [(n, d[i]) for n, d in detections.items() if i in d]
        if len(obs) < args.min_views:
            continue
        X, obs, err = solve_point(obs, geo, args.min_views, args.max_error)
        points[str(i)] = X.tolist()
        stats[str(i)] = {"views": len(obs), "reproj_px_median": round(float(np.median(err)), 2)}
    chin_views = []
    if args.chin_max_angle > 0:
        # あご先: 顔の正面から chin_max_angle 度以内の視点だけ（輪郭線なので斜めの視点では別の場所に出る）
        n, nose = face_front(points)
        for name in jaw:
            R, t, C = camera(geo[name])
            d = (C - nose) / np.linalg.norm(C - nose)
            if np.degrees(np.arccos(np.clip(d @ n, -1, 1))) <= args.chin_max_angle:
                chin_views.append(name)
        for i in CHIN:
            obs = [(nm, jaw[nm][i]) for nm in chin_views if i in jaw[nm]]
            if len(obs) < args.min_views:
                continue
            X, obs, err = solve_point(obs, geo, args.min_views, args.max_error)
            points[str(i)] = X.tolist()
            stats[str(i)] = {"views": len(obs), "reproj_px_median": round(float(np.median(err)), 2)}
        print(f"あご先: 正面から {args.chin_max_angle:g} 度以内の {len(chin_views)} 視点から "
              f"{sum(str(i) in points for i in CHIN)} 点")
    out_dir = run / "face_landmarks"
    out_dir.mkdir(exist_ok=True)
    io.write_json(out_dir / "landmarks3d.json", {
        "schema": SCHEMA, "created_at": io.now(), "index": "OpenPose face (dlib 68 + pupils 68, 69)",
        "views": sorted(detections), "points": points, "stats": stats,
        "chin": {"max_angle": args.chin_max_angle, "views": sorted(chin_views)}})
    med = np.median([s["reproj_px_median"] for s in stats.values()])
    print(f"{len(points)} 点の 3D 位置（再投影誤差の中央値 {med:.2f} 画素）-> {out_dir / 'landmarks3d.json'}")

    # 確認用: 角度の違う 6 視点に投影する（見えているかは 3DGS の深度で判定）
    names = sorted(fb["views"])
    tiles = []
    for name in names[:: max(1, len(names) // 6)][:6]:
        v, g = fb["views"][name], geo[name]
        render, _ = io.load_view(run, fb, name)
        depth = np.load(run / "renders_depth" / g["file"]).astype(np.float32)
        x0, y0, side = v["square"]
        im = Image.fromarray(io.crop_square(render, v["square"], tuple(fb["bg_color"]))).resize((384, 384))
        d = ImageDraw.Draw(im)
        for X in points.values():
            (u, vv), z = project(g, np.array(X))
            ui, vi = int(round(u)), int(round(vv))
            vis = 0 <= vi < depth.shape[0] and 0 <= ui < depth.shape[1] and depth[vi, ui] > 0 \
                and z <= depth[vi, ui] * 1.06
            px, py = (u - x0) * 384 / side, (vv - y0) * 384 / side
            d.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(255, 0, 0) if vis else (150, 150, 150))
        d.text((4, 4), name, fill=(0, 0, 255))
        tiles.append(np.asarray(im))
    Image.fromarray(np.hstack(tiles)).save(out_dir / "check.jpg", quality=90)


if __name__ == "__main__":
    main()
