"""修論の図: 伝播の射影（propagate_3dgs.warp）の解析。拡散モデルは使わない。

reasons  対象視点の各画素が、1 つの射影元から色を取れたか、取れなければどの条件で外れたかを色分けする
         （範囲外 / 射影元のシルエット外 / 深度の不一致 = 隠れている / 見る向きの角度が --max-angle 超 /
         背景色に近い）。条件を外した場合（深度判定なし・角度制限なし）の射影結果も書き出す。
tree     条件 <cond> の全視点について、記録された射影元で射影し直して射影元ごとの画素数を数え、
         視点の向き（シード視点から見た方位角・仰角）、受け渡し回数、主な射影元を JSON に書く。

  python scripts/thesis_warp_figs.py reasons --cond v2_orig_s0 --pairs Cam4_frame_00028.jpg:Cam3_frame_00016.jpg ...
  python scripts/thesis_warp_figs.py tree --cond v2_orig_s0
出力: /data/3dgs/sample04-prop/review/thesis/warp/
"""
import sys
sys.path.insert(0, "/workspace/scripts")
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import propagate_3dgs as P
import threedgs_io as io

RUN = Path("/data/3dgs/" + __import__("os").environ.get("THESIS_RUN", "sample04-prop"))
OUT = RUN / "review" / "thesis" / "warp"
S = 768
# 0 = シルエット外（描かない）, 1 = 取れた, 2 = 範囲外, 3 = 射影元のシルエット外, 4 = 深度の不一致, 5 = 角度超, 6 = 背景色
REASON_COLORS = np.array([[255, 255, 255], [60, 170, 60], [150, 150, 150], [70, 110, 220], [220, 50, 50],
                          [240, 160, 30], [190, 70, 200]], np.uint8)


def load(cond):
    rec = json.loads((RUN / "noobai" / cond / "params.json").read_text())
    args = argparse.Namespace(**rec["params"])
    face_boxes, _ = io.load_face_boxes(RUN)
    geometry = json.loads((RUN / "renders_depth" / "cameras.json").read_text())
    views = {n: P.View(RUN, face_boxes, geometry, n, "cuda", getattr(args, "drop_floaters", 0))
             for n in face_boxes["views"]}   # 伝播と同じく浮遊物を除いたシルエット
    center = P.set_directions(list(views.values()))
    for n, v in views.items():
        if (RUN / "noobai" / cond / v.file).exists():
            v.finish(np.asarray(Image.open(RUN / "noobai" / cond / v.file).convert("RGB")))
    return rec, args, views, tuple(face_boxes["bg_color"]), center


def crop(img, v, fill=255):
    return Image.fromarray(io.crop_square(img, v.square, fill)).resize((S, S), Image.LANCZOS)


def reasons(tgt, src, args, bg, depth_test=True, angle_test=True):
    """(理由のラベル (H, W) uint8, 色 (H, W, 3) uint8)。warp() と同じ判定を 1 つの射影元について行う。"""
    x0, y0, x1, y1 = tgt.clip
    lab = np.zeros((tgt.h, tgt.w), np.uint8)
    col = np.full((tgt.h, tgt.w, 3), 255, np.uint8)
    sel = (tgt.alpha[y0:y1, x0:x1] >= args.alpha_threshold) & (tgt.depth[y0:y1, x0:x1] > 0)
    ys, xs = torch.nonzero(sel, as_tuple=True)
    ys, xs = ys + y0, xs + x0
    z = tgt.depth[ys, xs].float()
    xc = torch.stack([(xs - tgt.cx) / tgt.fx * z, (ys - tgt.cy) / tgt.fy * z, z], 1)
    xw = (xc - tgt.t) @ tgt.R
    xs_ = xw @ src.R.T + src.t
    zs = xs_[:, 2].clamp(min=1e-6)
    u, v = src.fx * xs_[:, 0] / zs + src.cx, src.fy * xs_[:, 1] / zs + src.cy
    sx0, sy0, sx1, sy1 = src.clip
    inb = (xs_[:, 2] > 0) & (u >= sx0) & (u <= sx1 - 1) & (v >= sy0) & (v <= sy1 - 1)
    dz = P.sample(src.depth[None], u, v, "nearest")[0]
    a = P.sample(src.alpha_eroded[None], u, v, "nearest")[0]
    cos = (F.normalize(xw - tgt.C, dim=1) * F.normalize(xw - src.C, dim=1)).sum(1)
    c = P.sample(src.stylized, u, v, "bilinear") / 255.0
    bg_t = torch.tensor(bg, dtype=torch.float32, device=c.device)[:, None] / 255.0
    sil = a >= args.alpha_threshold
    dep = (dz - zs).abs() < args.depth_tol * zs if depth_test else torch.ones_like(sil)
    ang = cos >= float(np.cos(np.radians(args.max_angle))) if angle_test else torch.ones_like(sil)
    nbg = (c - bg_t).abs().amax(0) * 255.0 >= args.reject_bg
    r = torch.full_like(z, 1, dtype=torch.long)
    for k, ok in ((6, nbg), (5, ang), (4, dep), (3, sil), (2, inb)):   # 後に書いた条件ほど優先して表示する
        r = torch.where(ok, r, torch.full_like(r, k))
    r = r.cpu().numpy().astype(np.uint8)
    yy, xx = ys.cpu().numpy(), xs.cpu().numpy()
    lab[yy, xx] = r
    cc = (c.clamp(0, 1) * 255).round().byte().T.cpu().numpy()
    got = r == 1
    col[yy[got], xx[got]] = cc[got]
    col[yy[~got], xx[~got]] = 200
    return lab, col


def cmd_reasons(a):
    rec, args, views, bg, _ = load(a.cond)
    stats = {}
    for pair in a.pairs:
        t, s = pair.split(":")
        tv, sv = views[t], views[s]
        d = OUT / "reasons" / f"{t[:-4]}__{s[:-4]}"
        d.mkdir(parents=True, exist_ok=True)
        crop(tv.render_np, tv).save(d / "target_render.png")
        crop(sv.render_np, sv).save(d / "source_render.png")
        crop(to_np(sv.stylized), sv).save(d / "source_target.png")
        for tag, dt, at in (("full", True, True), ("nodepth", False, True), ("noangle", True, False),
                            ("nodepth_noangle", False, False)):
            lab, col = reasons(tv, sv, args, bg, dt, at)
            crop(col, tv).save(d / f"warp_{tag}.png")
            if tag == "full":
                crop(REASON_COLORS[lab], tv).save(d / "reasons.png")
                n = int((lab > 0).sum())
                stats[pair] = {"angle": P.view_angle(tv, sv), "silhouette_px": n,
                               **{name: round(float((lab == k).sum()) / max(n, 1), 4) for k, name in
                                  enumerate(["", "ok", "out_of_crop", "src_silhouette", "depth", "angle", "bg"]) if k}}
        print(pair, stats[pair], flush=True)
    (OUT / "reasons" / "stats.json").write_text(json.dumps(stats, indent=1))


def to_np(t):
    return t.permute(1, 2, 0).cpu().numpy()


def cmd_tree(a):
    rec, args, views, bg, center = load(a.cond)
    seed = views[rec["params"]["seed_view"]]
    # シード視点のカメラ座標系で、頭の中心から見た各視点の方位角（左右）と仰角（上下）
    Rs = seed.R
    out = {}
    for n, r in rec["views"].items():
        v = views[n]
        d = Rs @ v.dir                                   # シード視点のカメラ座標（x 右, y 下, z 奥）
        az = float(torch.rad2deg(torch.atan2(d[0], -d[2])))   # 右が正
        el = float(torch.rad2deg(torch.asin((-d[1]).clamp(-1, 1))))
        counts = []
        if r["sources"]:
            _, _, counts = P.warp(v, [views[s] for s in r["sources"]], args, bg)
        out[n] = {"az": az, "el": el, "hops": r["hops"], "kind": r["kind"], "angle": r["angle_from_seed"],
                  "sources": r["sources"], "counts": counts}
    p = OUT / f"tree_{a.cond}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reasons")
    r.add_argument("--cond", default="v2_orig_s0")
    r.add_argument("--pairs", nargs="+", required=True)
    t = sub.add_parser("tree")
    t.add_argument("--cond", default="v2_orig_s0")
    a = ap.parse_args()
    {"reasons": cmd_reasons, "tree": cmd_tree}[a.cmd](a)
