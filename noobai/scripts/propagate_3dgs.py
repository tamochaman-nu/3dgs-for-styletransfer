"""正面の 1 視点を変換し、その結果を深度で隣の視点へ射影しながら、全視点へ順に広げていく。

視点ごとに独立に変換すると、同じ顔でも視点ごとに描き方が変わり、焼き込みでぼやける。ここでは
  1. --seed-view を ControlNet（--control: 線画か 3DGS の深度）+ NoobAI で変換する
  2. 残りの視点を、頭から見て --seed-view に近い順に処理する。各画素をその視点の深度で 3D に戻し、
     処理済みの視点のうち角度が近いもの（--max-sources 個）へ投影して、同じ面が見えている
     （深度が --depth-tol 以内で一致する）視点のうち、最も近い向きから見たものの色を取る
  3. どの視点にも見えていなかった部分がシルエットの --inpaint-threshold を超えたら、そこを inpainting で
     描き足す（超えなければ小さな穴として OpenCV で埋める）
  4. 3DGS の深度は精度が低く（射影すると鼻や口が数画素〜十数画素ずれる）、ずれは射影を重ねるほど
     たまるので、--refine-strength で全体を弱く作り直す（ControlNet の線画はその視点の
     レンダリング画像から取るので、目鼻の位置がその視点の形に戻る）。作り直しで変わるのは細部だけにし、
     大まかな色は射影の結果に戻す（--keep-color-sigma。戻さないと作り直すたびに色が寄っていく）
  5. 結果はその視点の変換画像になり、以降の視点の射影元になる
射影と作り直しを何度も重ねると乱れが増幅する（線の縁の色にじみなど）。--source-window を使うと、
射影元を受け渡し回数の少ない視点から選び、回数の積み重なりを角度 / --source-window 程度に抑える。
--max-incidence を使うと、射影元のカメラが面を浅い角度で見ている画素（正面から見た頭の側面など）は射影せず、
その視点で描き足す（射影元で数画素しかない面が引き伸ばされ、そこにあった光の縁取りなどが側面全体に広がるため）。各視点が「シード視点から何回
受け渡されたか」（射影元の画素数で重み付けした平均 + 1）を数え、--reanchor-hops を超えたら
--reanchor-strength で強めに作り直して数え直す（--reanchor-init render ならレンダリング画像から）。また、射影元のシルエット内で背景色に近い画素
（--reject-bg。輪郭が合わず生成側が背景として描いた部分）は射影せず、描き足しの対象にする。
--squash は、シード視点と描き足しの生成で目より下を縦に縮めて生成し、伸ばして戻す（生成側が口を上に描くのを防ぐ）。
--squash auto なら、シード視点を何通りかの倍率で生成して口の高さを測り、本来の高さに最も近い倍率を選んで
描き足しにも使う（候補の画像は squash_auto.jpg、測った値は params.json の squash_auto）。
焼き込みは stylize_3dgs.py の出力と同じく style_config.yml で Stage C に渡す（ガウシアンの形状も最適化する）。

必要なもの（style_transfer.py --stop_after_render が書く）: renders/, renders_alpha/,
renders/face_boxes.json（全視点にクロップがある face_crop.source: projection を推奨）,
renders_depth/{<image_name>.npy, cameras.json}（style_pipeline/depth.py）。

例（コンテナ内）:
  python scripts/propagate_3dgs.py --run /data/3dgs/sample03-prop --seed-view Cam3rev_frame_00018.jpg \\
      --ip-ref /data/3dgs/sample03-noobai/review/ip_ref_cam3rev18_s0.9_nocn.png --prompt '1girl, ...'
出力: <run>/<out-subdir>/<cond>/{<image_name>.png, masks/, crops/, params.json, style_config.yml, run_*.log}
  masks/<file>: 緑 = 射影した部分、赤 = inpainting で描き足した部分、黄 = 小さな穴を OpenCV で埋めた部分
  crops/<file>: 左から レンダリング画像、射影と穴埋めの結果、作り直した結果（--landmarks なら目鼻の線、
               --tile-scale なら tile の入力も）
"""
import common  # 警告フィルタを先に設定するため最初に import する

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage

import threedgs_io as io

GEOMETRY_SCHEMA = "view_geometry/v1"
INPAINT_MAX_STRENGTH = 0.99


def squash_arg(s):
    """--squash: "auto" か倍率（0 より大きく 1 以下）。"""
    if s == "auto":
        return s
    x = float(s)
    if not 0.0 < x <= 1.0:
        raise argparse.ArgumentTypeError(f"--squash は auto か (0, 1] の数です: {s}")
    return x


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--out-subdir", default="noobai")
    p.add_argument("--seed-view", required=True, help="最初に変換する視点（正面）。face_boxes.json の視点名")
    common.add_generation_args(p, strength=0.9)
    p.add_argument("--control", choices=["lineart", "depth"], default="lineart",
                   help="lineart: レンダリング画像の線画（写真の線に従うので写実寄り）/ depth: 3DGS の深度"
                        "（顔の凹凸と目鼻の位置だけを伝えるので、アニメの比率で描く余地がある）")
    p.add_argument("--depth-blur", type=float, default=0.0,
                   help="--control depth の深度をぼかす σ（生成解像度の画素）。16 で陰影の少ない平塗りに近づく")
    p.add_argument("--landmarks", default=None,
                   help="face_landmarks_3d.py の landmarks3d.json。各視点に投影した眉・目・鼻・口の線を 2 つ目の "
                        "ControlNet（lineart_anime）で渡し、目鼻の位置を視点間でそろえる")
    p.add_argument("--landmark-scale", type=float, default=0.6)
    p.add_argument("--landmark-end", type=float, default=None, help="既定: --cn-end と同じ")
    p.add_argument("--landmark-width", type=int, default=3, help="線の太さ（生成解像度の画素）")
    p.add_argument("--landmark-style", choices=sorted(LANDMARK_STROKES), default="anime",
                   help="anime = 眉・太い上まぶた・瞳・小さな鼻・1 本線の口、full = 写実的な輪郭、"
                        "anime_chin = anime + 顔の正面から --chin-angle 度以内の視点にあご先の弧（6〜10。"
                        "face_landmarks_3d.py が正面寄りの視点から求めたもの）。あごの位置を伝えないと、"
                        "生成側が口の線の高さにあごを描き、その下のシルエットにもう一つあごを描く（二重あご）")
    p.add_argument("--chin-angle", type=float, default=35.0)
    p.add_argument("--squash", type=squash_arg, default=1.0,
                   help="1 未満なら、シード視点と描き足しの生成で、目の高さより下を縦にこの倍率に縮めた入力"
                        "（ControlNet の入力・元画像・マスク）で生成し、結果を元の比率に伸ばして戻す。生成側は目から"
                        "下が短い顔に描きたがり、口が本来の位置より上（鼻の位置）に描かれるのを防ぐ。"
                        "顔の正面から --squash-max-angle 度以内の視点だけ。auto なら、シード視点を "
                        "--squash-candidates の各倍率で生成して口の高さを OpenPose で測り、3D の特徴点から求めた"
                        "本来の高さに最も近い倍率を選んで、描き足しの生成にも使う")
    p.add_argument("--squash-candidates", type=float, nargs="+", default=[1.0, 0.9, 0.85, 0.8, 0.75],
                   help="--squash auto で試す倍率（0.7 以下は画質が崩れる）")
    p.add_argument("--squash-tolerance", type=float, default=0.02,
                   help="--squash auto で、口の高さの誤差が最小値からこの差（目尻間の距離が 1）以内なら、"
                        "縮める量の少ない倍率を選ぶ")
    p.add_argument("--squash-fallback", type=float, default=0.8,
                   help="--squash auto で、どの候補でも顔を検出できなかったとき（アニメ塗りなど）に使う倍率")
    p.add_argument("--stop-after-seed", action="store_true",
                   help="シード視点だけを処理して終わる（--squash などをシード視点で比べるため）")
    p.add_argument("--squash-max-angle", type=float, default=45.0)
    p.add_argument("--squash-refine", type=float, default=0.3,
                   help="--squash でシード視点を伸ばして戻した後、縮めない入力で作り直す strength（伸ばしたぼけを整える）")
    p.add_argument("--tile-scale", type=float, default=0.0,
                   help="0 より大きければ、3 つ目の ControlNet（tile）でその視点のレンダリング画像（つやを除いて "
                        "--tile-blur でぼかしたもの）を渡し、大まかな色と配置（髪型・あごの位置）を寄せる")
    p.add_argument("--tile-end", type=float, default=1.0, help="tile を効かせる生成の割合")
    p.add_argument("--tile-blur", type=float, default=8.0, help="tile に渡す画像のぼかし（生成解像度の画素）")
    p.add_argument("--negative", default="", help="否定プロンプトに追加する語（NEG の後ろに付ける）。"
                   "77 トークンを超えても切り捨てない（common.encode_prompt_long）")
    p.add_argument("--cn-scale", type=float, default=0.9)
    p.add_argument("--cn-end", type=float, default=0.8)
    p.add_argument("--inpaint-strength", type=float, default=0.9,
                   help="描き足す部分の strength（その部分はレンダリング画像から作り直す）")
    p.add_argument("--refine-strength", type=float, default=0.4,
                   help="射影した結果を全体で作り直す strength（0 で作り直さない）")
    p.add_argument("--keep-color-max", type=float, default=0.0,
                   help="大まかな色の差（RGB の距離、0〜441）がこれに近いほど戻す量を減らし、これ以上なら戻さない"
                        "（0 で常に戻す）")
    p.add_argument("--max-chroma-gain", type=float, default=0.0,
                   help="作り直しで、各画素の彩度（Lab の a, b の大きさ）が入力より増えてよい量（0 で制限しない）。"
                        "作り直すたびに少しずつ鮮やかになり、受け渡しを重ねると虹色の模様に育つのを防ぐ")
    p.add_argument("--keep-color-sigma", type=float, default=16.0,
                   help="作り直した結果の大まかな色（このσでぼかした成分、生成解像度の画素）を射影の結果に戻す。"
                        "作り直すたびに色が少しずつ変わり、射影を重ねるうちにずれていくのを防ぐ（0 で戻さない）")
    p.add_argument("--ip-ref", default=None, help="IP-Adapter の参照画像（全生成で同じ見た目に寄せる）")
    p.add_argument("--ip-scale", type=float, default=0.7)
    p.add_argument("--ip-adapter", choices=sorted(common.IP_ADAPTERS), default="noob")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--alpha-threshold", type=float, default=0.5)
    p.add_argument("--dilate-px", type=int, default=4)
    p.add_argument("--feather-sigma", type=float, default=1.5)
    p.add_argument("--depth-tol", type=float, default=0.06, help="深度の一致とみなす相対誤差")
    p.add_argument("--max-angle", type=float, default=60.0,
                   help="この角度（度）より斜めから見た視点の色は使わない（引き伸ばされてぼやけるため）")
    p.add_argument("--max-incidence", type=float, default=0.0,
                   help="0 より大きければ、射影元のカメラが面をこの角度（度、面の法線との角度）より浅く見ている画素の色は"
                        "使わない（真横に近い面は射影元では数画素しかなく、引き伸ばされて側面全体に広がるため。"
                        "法線は射影先の深度を --normal-sigma でぼかして求める）")
    p.add_argument("--normal-sigma", type=float, default=16.0, help="法線を求めるときの深度のぼかし（画素）")
    p.add_argument("--max-sources", type=int, default=4, help="射影元に使う、頭から見て角度が近い処理済みの視点の数")
    p.add_argument("--source-window", type=float, default=0.0,
                   help="0 より大きければ、最も近い処理済みの視点からこの角度（度）以内の視点のうち、受け渡し回数の"
                        "少ないものを射影元にする（隣の視点からばかり受け渡すと回数が数十回に積み重なり、"
                        "作り直しのたびに絵柄が崩れていくため）")
    p.add_argument("--drop-floaters", type=int, default=0,
                   help="0 より大きければ、alpha の最大の連結成分（頭）からこの画素数より離れた部分（浮いたガウシアン）を"
                        "シルエットから外す")
    p.add_argument("--inpaint-threshold", type=float, default=0.03,
                   help="どの視点にも見えていない部分がシルエットのこの割合を超えたら inpainting で描き足す")
    p.add_argument("--mask-dilate", type=int, default=12, help="描き足す範囲を未知の部分から広げる画素数（生成解像度）")
    p.add_argument("--mask-blur", type=float, default=6.0, help="描き足す範囲の境界のぼかし（生成解像度）")
    p.add_argument("--reanchor-hops", type=float, default=0.0,
                   help="受け渡し回数がこれ以上になった視点は --reanchor-strength で作り直し、回数を 0 に戻す（0 で無効）")
    p.add_argument("--reanchor-strength", type=float, default=0.7)
    p.add_argument("--reanchor-init", choices=["warped", "warped_nokeep", "render"], default="warped",
                   help="作り直しの入力: warped = 射影の結果（大まかな色も戻す）、warped_nokeep = 射影の結果"
                        "（大まかな色は戻さない）、render = その視点の 3DGS のレンダリング画像（射影でたまった"
                        "乱れを持ち越さないが、描き直しになるので視点間の一貫性は落ちる。大まかな色は戻さない）")
    p.add_argument("--reject-bg", type=float, default=0.0,
                   help="射影元のシルエット内で、背景色との差（RGB の最大差、0〜255）がこれ未満の画素は使わない（0 で無効）")
    p.add_argument("--cond", default=None,
                   help="出力の条件名（既定: prop_s<strength>_c<cn>_r<refine>[_ip<scale>]）")
    return p.parse_args()


class View:
    """1 視点分のレンダリング画像・alpha・深度・カメラ（GPU 上）。"""

    def __init__(self, run_dir, face_boxes, geometry, name, dev, drop_floaters=0):
        fb, geo = face_boxes["views"][name], geometry["views"][name]
        self.name, self.file, self.square, self.clip = name, fb["file"], fb["square"], fb["clip"]
        render, alpha = io.load_view(run_dir, face_boxes, name)
        if drop_floaters > 0:
            alpha = main_component_alpha(alpha, drop_floaters)
        depth = np.load(Path(run_dir) / "renders_depth" / geo["file"])
        if depth.shape != alpha.shape:
            raise ValueError(f"{name}: 深度 {depth.shape} と alpha {alpha.shape} のサイズが違います")
        self.render_np, self.alpha_np = render, alpha
        self.alpha = torch.from_numpy(alpha.copy()).to(dev).half() / 255.0
        self.depth = torch.from_numpy(depth.astype(np.float16)).to(dev)
        self.R = torch.tensor(geo["R"], dtype=torch.float32, device=dev)
        self.t = torch.tensor(geo["t"], dtype=torch.float32, device=dev)
        self.C = -self.R.T @ self.t
        self.fx, self.fy, self.cx, self.cy = geo["fx"], geo["fy"], geo["cx"], geo["cy"]
        self.h, self.w = alpha.shape
        self.dir = None                               # 頭の中心からカメラへの向き（set_directions）
        self.stylized = None                          # 処理後: (3, H, W) uint8（以降の視点の射影元）
        self.alpha_eroded = None                      # 処理後: 輪郭際の色を射影元にしないための縮めた alpha

    def finish(self, image):
        self.stylized = torch.from_numpy(image).to(self.depth.device).permute(2, 0, 1).contiguous()
        self.alpha_eroded = -F.max_pool2d(-self.alpha[None, None].float(), 5, 1, 2)[0, 0].half()


def main_component_alpha(alpha, margin, threshold=128):
    """--drop-floaters: alpha >= threshold の連結成分のうち最大のもの（頭）だけを残し、そこから margin 画素より
    離れた alpha を 0 にする。頭から離れて浮いているガウシアン（floater）をシルエット・深度の入力・
    未知の割合から外すため。"""
    lab, n = ndimage.label(alpha >= threshold, structure=np.ones((3, 3), bool))
    if n <= 1:
        return alpha
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = ndimage.binary_dilation(lab == 1 + int(np.argmax(sizes)), structure=np.ones((3, 3), bool),
                                   iterations=margin)
    return np.where(keep, alpha, 0).astype(alpha.dtype)


def set_directions(views):
    """各視点の dir（全カメラの光軸に最も近い点 = 頭の中心からカメラへの単位ベクトル）を設定する。
    カメラの光軸どうしの角度ではなく、頭から見たカメラの間の角度で視点の近さを測るため。"""
    a, b = torch.zeros(3, 3, device="cuda"), torch.zeros(3, device="cuda")
    for v in views:
        d = v.R[2]
        m = torch.eye(3, device="cuda") - torch.outer(d, d)
        a, b = a + m, b + m @ v.C
    center = torch.linalg.solve(a, b)
    for v in views:
        v.dir = F.normalize(v.C - center, dim=0)
    return center


def view_angle(a, b):
    return float(torch.rad2deg(torch.arccos((a.dir @ b.dir).clamp(-1, 1))))


def sample(img, u, v, mode):
    """img (C, H, W) を画素座標 (u, v)（画素の中心が整数）で取る -> (C, N) float。"""
    _, h, w = img.shape
    grid = torch.stack([(u + 0.5) / w * 2 - 1, (v + 0.5) / h * 2 - 1], -1).view(1, 1, -1, 2)
    return F.grid_sample(img[None].float(), grid, mode=mode, align_corners=False)[0, :, 0]


def surface_normals(v, alpha_threshold, sigma):
    """v の深度から求めた面の法線（ワールド座標、カメラ側を向く）-> (H, W, 3) float32 の torch テンソル。
    深度はシルエット内だけで重みを正規化してぼかす（3DGS の深度は細かく波打つため）。"""
    d = v.depth.float().cpu().numpy()
    m = ((d > 0) & (v.alpha_np >= round(alpha_threshold * 255))).astype(np.float32)
    w = ndimage.gaussian_filter(m, sigma)
    ds = ndimage.gaussian_filter(d * m, sigma) / np.maximum(w, 1e-6)
    ys, xs = np.mgrid[0:v.h, 0:v.w].astype(np.float32)
    P = np.stack([(xs - v.cx) / v.fx * ds, (ys - v.cy) / v.fy * ds, ds], -1)
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    n *= -np.sign((n * P).sum(2, keepdims=True) + 1e-12)          # カメラ側（-P の向き）へ
    return torch.from_numpy(n.astype(np.float32)).to(v.depth.device) @ v.R   # R^T n（行ベクトル）


def warp(tgt, sources, args, bg):
    """tgt の clip 内のシルエットの各画素について、同じ面が見えている射影元のうち最も近い向きから
    見たものの色を取る。-> (color (3, H, W) float [0, 1], valid (H, W) bool,
    counts: 射影元ごとに使った画素数のリスト)。"""
    x0, y0, x1, y1 = tgt.clip
    dev = tgt.depth.device
    color = torch.zeros(3, tgt.h, tgt.w, device=dev)
    valid = torch.zeros(tgt.h, tgt.w, dtype=torch.bool, device=dev)
    sel = (tgt.alpha[y0:y1, x0:x1] >= args.alpha_threshold) & (tgt.depth[y0:y1, x0:x1] > 0)
    ys, xs = torch.nonzero(sel, as_tuple=True)
    ys, xs = ys + y0, xs + x0
    if len(ys) == 0:
        return color, valid, [0] * len(sources)
    z = tgt.depth[ys, xs].float()
    xc = torch.stack([(xs - tgt.cx) / tgt.fx * z, (ys - tgt.cy) / tgt.fy * z, z], 1)
    xw = (xc - tgt.t) @ tgt.R                         # R^T (x - t)
    ray_t = F.normalize(xw - tgt.C, dim=1)
    normal = surface_normals(tgt, args.alpha_threshold, args.normal_sigma)[ys, xs] if args.max_incidence > 0 else None
    best = torch.full((len(z),), float(np.cos(np.radians(args.max_angle))), device=dev)
    best_color = torch.zeros(3, len(z), device=dev)
    got = torch.zeros(len(z), dtype=torch.bool, device=dev)
    src = torch.full((len(z),), -1, dtype=torch.long, device=dev)
    bg_t = torch.tensor(bg, dtype=torch.float32, device=dev)[:, None] / 255.0
    for k, s in enumerate(sources):
        xs_ = xw @ s.R.T + s.t
        zs = xs_[:, 2].clamp(min=1e-6)
        u, v = s.fx * xs_[:, 0] / zs + s.cx, s.fy * xs_[:, 1] / zs + s.cy
        sx0, sy0, sx1, sy1 = s.clip
        inb = (xs_[:, 2] > 0) & (u >= sx0) & (u <= sx1 - 1) & (v >= sy0) & (v <= sy1 - 1)
        dz = sample(s.depth[None], u, v, "nearest")[0]
        a = sample(s.alpha_eroded[None], u, v, "nearest")[0]
        cos = (ray_t * F.normalize(xw - s.C, dim=1)).sum(1)
        ok = inb & (a >= args.alpha_threshold) & ((dz - zs).abs() < args.depth_tol * zs)
        if normal is not None:
            ok &= (normal * F.normalize(s.C - xw, dim=1)).sum(1) >= float(np.cos(np.radians(args.max_incidence)))
        c = sample(s.stylized, u, v, "bilinear") / 255.0
        if args.reject_bg > 0:
            ok &= (c - bg_t).abs().amax(0) * 255.0 >= args.reject_bg
        better = ok & (cos >= best)
        if better.any():
            best = torch.where(better, cos, best)
            best_color = torch.where(better[None], c, best_color)
            src = torch.where(better, k, src)
            got |= better
    color[:, ys[got], xs[got]] = best_color[:, got]
    valid[ys[got], xs[got]] = True
    counts = torch.bincount(src[got], minlength=len(sources)).tolist()
    return color, valid, counts


def to_uint8(t):
    return (t.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def depth_control(v, size, blur=0.0):
    """3DGS の深度を MiDaS 形式（近いほど白、背景は黒）の ControlNet 入力にする。
    逆深度をシルエット内の 1〜99 パーセンタイルで 0.15〜1 に正規化する（視点ごと）。
    blur > 0 なら生成解像度でシルエット内だけをガウシアンでぼかす（3DGS の深度の細かいノイズを
    ControlNet が肌の凹凸や木漏れ日のような影として描くのを防ぐ）。"""
    z = v.depth.float().cpu().numpy()
    a = v.alpha_np.astype(np.float32) / 255.0
    inv = np.where(z > 0, 1.0 / np.maximum(z, 1e-6), 0.0)
    m = a > 0.5
    lo, hi = np.percentile(inv[m], 1), np.percentile(inv[m], 99)
    d = np.where(m, np.clip((inv - lo) / max(hi - lo, 1e-6), 0, 1) * 0.85 + 0.15, 0.0)
    d = io.crop_square((d * 255).astype(np.uint8), v.square, 0)
    d = np.asarray(Image.fromarray(d).resize((size, size), Image.BILINEAR)).astype(np.float32) / 255.0
    if blur > 0:
        m = (d > 0).astype(np.float32)
        num = cv2.GaussianBlur(d * m, (0, 0), blur)
        den = cv2.GaussianBlur(m, (0, 0), blur)
        d = np.where(m > 0, num / np.maximum(den, 1e-6), 0.0)
    return Image.fromarray((d * 255).round().clip(0, 255).astype(np.uint8)).convert("RGB")


# 線でつなぐ特徴点（OpenPose の顔 = dlib 68 点 + 瞳 68, 69）: (番号, 閉じた線か, 太さの倍率)
LANDMARK_STROKES = {
    # 写実的な輪郭（下まぶた・唇の外周まで）
    "full": [(range(17, 22), False, 1), (range(22, 27), False, 1), (range(27, 31), False, 1),
             (range(31, 36), False, 1), (range(36, 42), True, 1), (range(42, 48), True, 1),
             (range(48, 60), True, 1), (range(60, 68), True, 1)],
    # アニメの顔の描き方: 眉、太い上まぶた、小さな鼻、1 本線の口（瞳は円で別に描く）
    "anime": [(range(17, 22), False, 1), (range(22, 27), False, 1), (range(36, 40), False, 2),
              (range(42, 46), False, 2), (range(32, 35), False, 1), (range(60, 65), False, 1)],
}
LANDMARK_STROKES["anime_chin"] = LANDMARK_STROKES["anime"]   # + あご先の弧（landmark_control で正面寄りの視点だけ）
CHIN = range(6, 11)


def face_front(points):
    """(顔の正面の向きの単位ベクトル, 鼻先) を 3D の特徴点（目・口・鼻先 30）から求める。"""
    P = {int(k): np.asarray(v) for k, v in points.items()}
    le, re = np.mean([P[k] for k in range(36, 42)], 0), np.mean([P[k] for k in range(42, 48)], 0)
    mouth = np.mean([P[k] for k in range(48, 60)], 0)
    n = np.cross(re - le, mouth - (le + re) / 2)
    n /= np.linalg.norm(n)
    if n @ (P[30] - (le + re + mouth) / 3) < 0:
        n = -n
    return n, P[30]


def angle_from_front(v, points):
    """視点 v のカメラが、顔の正面から何度ずれた方向にあるか。"""
    n, nose = face_front(points)
    C = v.C.cpu().numpy()
    d = (C - nose) / np.linalg.norm(C - nose)
    return float(np.degrees(np.arccos(np.clip(d @ n, -1, 1))))


def eye_line(v, points, size):
    """目の特徴点（36〜47）を v の顔クロップ（size x size）に投影した高さの平均（隠れていても投影する）。"""
    R, t = v.R.cpu().numpy(), v.t.cpu().numpy()
    y0, side = v.square[1], v.square[2]
    ys = []
    for k in range(36, 48):
        x = R @ np.asarray(points[str(k)]) + t
        ys.append((v.fy * x[1] / x[2] + v.cy - y0) * size / side)
    return float(np.mean(ys))


def project_points(v, points, size):
    """3D の特徴点を v の顔クロップ（size x size）に投影する（隠れていても投影する）。{番号: (x, y)}"""
    R, t = v.R.cpu().numpy(), v.t.cpu().numpy()
    x0, y0, side = v.square
    out = {}
    for k, X in points.items():
        x = R @ np.asarray(X) + t
        if x[2] > 0:
            out[int(k)] = ((v.fx * x[0] / x[2] + v.cx - x0) * size / side,
                           (v.fy * x[1] / x[2] + v.cy - y0) * size / side)
    return out


def mouth_height(pts):
    """目の高さを 0、目尻間の距離（36〜45）を 1 としたときの口の中心の高さ（目を結ぶ線に垂直な向きで測る）。
    pts は {特徴点番号: (x, y)}（OpenPose の顔 70 点の番号）。目尻・目・口の点が足りなければ None。"""
    eyes = [pts[k] for k in range(36, 48) if k in pts]
    mouth = [pts[k] for k in range(48, 68) if k in pts]
    if 36 not in pts or 45 not in pts or len(eyes) < 10 or len(mouth) < 16:
        return None
    e = np.subtract(pts[45], pts[36])
    span = float(np.hypot(*e))
    if span < 1e-6:
        return None
    n = np.array([-e[1], e[0]]) / span
    if n[1] < 0:
        n = -n                                       # 画像の下向き
    return float((np.mean(mouth, 0) - np.mean(eyes, 0)) @ n / span)


def detect_face_points(det, img, size=768):
    """生成画像（size に縮めて）から OpenPose で顔の特徴点を検出する。{番号: (x, y)}（0〜1 の正規化座標）。"""
    a = np.asarray(Image.fromarray(np.asarray(img)).resize((size, size), Image.LANCZOS))
    poses = det.detect_poses(a[:, :, ::-1].copy(), include_hand=False, include_face=True)
    faces = [p.face for p in poses if p.face is not None]
    if not faces:
        return {}
    face = max(faces, key=lambda f: sum(k is not None for k in f))
    return {i: (k.x, k.y) for i, k in enumerate(face) if k is not None}


def squash_remap(img, y_eye, s, inverse, border):
    """目の高さ y_eye より下を縦に s 倍に縮める（inverse なら伸ばして戻す）。img は PIL 画像。"""
    a = np.asarray(img)
    h, w = a.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    f = s if inverse else 1.0 / s
    src_y = np.where(ys > y_eye, y_eye + (ys - y_eye) * f, ys).astype(np.float32)
    return Image.fromarray(cv2.remap(a, xs, src_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=border))


def landmark_control(v, points, size, width, depth_tol, style="anime", chin_angle=35.0):
    """3D の特徴点を v に投影し、見えている（3DGS の深度より手前にある）ものを白線で描いた黒画像
    （顔クロップ、size x size）。瞳は目の幅に合わせた円にする。"""
    R, t = v.R.cpu().numpy(), v.t.cpu().numpy()
    depth = v.depth.float().cpu().numpy()
    x0, y0, side = v.square
    proj = {}
    for k, X in points.items():
        x = R @ np.asarray(X) + t
        if x[2] <= 0:
            continue
        u, vv = v.fx * x[0] / x[2] + v.cx, v.fy * x[1] / x[2] + v.cy
        ui, vi = int(round(u)), int(round(vv))
        if not (0 <= vi < v.h and 0 <= ui < v.w) or depth[vi, ui] <= 0 or x[2] > depth[vi, ui] * (1 + depth_tol):
            continue
        proj[int(k)] = ((u - x0) * size / side, (vv - y0) * size / side)
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    strokes = list(LANDMARK_STROKES[style])
    if style == "anime_chin" and all(str(k) in points for k in CHIN) and angle_from_front(v, points) <= chin_angle:
        strokes.append((CHIN, False, 1))
    for idx, closed, mult in strokes:
        idx = list(idx) + ([idx[0]] if closed else [])
        for a, b in zip(idx[:-1], idx[1:]):
            if a in proj and b in proj:
                d.line([proj[a], proj[b]], fill=255, width=width * mult, joint="curve")
    for eye in (range(36, 42), range(42, 48)):
        # 瞳: 目の輪郭の中心に、目の幅の 0.3 倍の円（OpenPose の瞳の点は上まぶた寄りに出やすく、
        # そこに小さな円を描くと上目づかいに描かれる）
        pts = [proj[k] for k in eye if k in proj]
        if len(pts) == 6:
            cx, cy = np.mean(pts, axis=0)
            r = 0.3 * np.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1])
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=width)
    return img.convert("RGB")


def limit_chroma(y, x, gain, sigma=2.0):
    """y（RGB float 0〜255）の各画素の彩度（Lab の a, b の大きさ）を、x を少しぼかした彩度 + gain までに抑える。"""
    lab = lambda a: cv2.cvtColor(np.clip(a / 255.0, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)  # noqa: E731
    ly, lx = lab(y), lab(ndimage.gaussian_filter(x, (sigma, sigma, 0)))
    cy, cx = np.hypot(ly[..., 1], ly[..., 2]), np.hypot(lx[..., 1], lx[..., 2])
    scale = np.minimum(1.0, (cx + gain) / np.maximum(cy, 1e-6))
    ly[..., 1:] *= scale[..., None]
    return cv2.cvtColor(ly, cv2.COLOR_LAB2RGB) * 255.0


def tile_control(v, crop_render, size, blur, margin=12.0):
    """tile ControlNet の入力: レンダリング画像の顔クロップ（size x size）から、周り（中央値）より明るい点や
    色の飛んだ点（髪のつや・照り返し）を周りの色で置き換え、σ = blur でぼかしたもの。"""
    a = np.asarray(crop_render).astype(np.float32) / 255.0
    alpha = np.asarray(Image.fromarray(io.crop_square(v.alpha_np, v.square, 0)).resize((size, size), Image.BILINEAR))
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    small = cv2.resize(lab, (128, 128), interpolation=cv2.INTER_AREA)
    med = np.stack([ndimage.median_filter(small[..., c], size=11) for c in range(3)], -1)
    med = cv2.resize(med, (size, size), interpolation=cv2.INTER_LINEAR)
    spot = (lab[..., 0] > med[..., 0] + margin) | (np.hypot(lab[..., 1] - med[..., 1], lab[..., 2] - med[..., 2]) > 12.0)
    spot = ndimage.binary_dilation(spot & (alpha > 128), iterations=3)
    lab[spot] = med[spot]
    out = cv2.GaussianBlur(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), (0, 0), blur) if blur > 0 else \
        cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray((np.clip(out, 0, 1) * 255).round().astype(np.uint8))


def load_pipe(args):
    """(pipe, control(view, crop_render) -> ControlNet 入力画像（複数なら list）, scales, ends)。
    ControlNet の順: 主（depth / lineart）、--landmarks の特徴点、--tile-scale > 0 の tile。"""
    from diffusers import ControlNetModel, StableDiffusionXLControlNetInpaintPipeline

    load = lambda repo: ControlNetModel.from_pretrained(repo, variant="fp16", dtype=torch.bfloat16)  # noqa: E731
    models = [load(common.DEPTH_CONTROLNET if args.control == "depth" else common.CONTROLNET)]
    scales, ends = [args.cn_scale], [args.cn_end]
    points = None
    if args.landmarks:
        data = json.loads(Path(args.landmarks).read_text())
        if data.get("schema") != "face_landmarks3d/v1":
            raise SystemExit(f"{args.landmarks}: スキーマが {data.get('schema')!r} です")
        points = data["points"]
        models.append(load(common.LANDMARK_CONTROLNET))
        scales.append(args.landmark_scale)
        ends.append(args.landmark_end if args.landmark_end is not None else args.cn_end)
    if args.tile_scale > 0:
        models.append(load(common.TILE_CONTROLNET))
        scales.append(args.tile_scale)
        ends.append(args.tile_end)
    pipe = common.setup_pipe(StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        common.MODEL, controlnet=models[0] if len(models) == 1 else models, dtype=torch.bfloat16).to("cuda"))
    if args.ip_ref:
        common.add_ip_adapter(pipe, args.ip_adapter, args.ip_scale)
    if args.control == "depth":
        main_control = lambda v, crop_render: depth_control(v, args.size, args.depth_blur)  # noqa: E731
    else:
        from controlnet_aux import LineartDetector
        lineart = LineartDetector.from_pretrained(common.ANNOTATORS).to("cuda")
        main_control = lambda v, crop_render: lineart(  # noqa: E731
            crop_render, coarse=False, detect_resolution=1024, image_resolution=args.size).resize(
            crop_render.size, Image.LANCZOS)

    def control(v, crop_render):
        images = [main_control(v, crop_render)]
        if points is not None:
            images.append(landmark_control(v, points, args.size, args.landmark_width, args.depth_tol,
                                           args.landmark_style, args.chin_angle))
        if args.tile_scale > 0:
            images.append(tile_control(v, crop_render, args.size, args.tile_blur))
        return images[0] if len(images) == 1 else images
    return pipe, control, scales, ends


def main():
    args = parse_args()
    run_dir = Path(args.run)
    face_boxes, face_boxes_path = io.load_face_boxes(run_dir)
    geometry = json.loads((run_dir / "renders_depth" / "cameras.json").read_text())
    if geometry.get("schema") != GEOMETRY_SCHEMA:
        raise SystemExit(f"renders_depth/cameras.json: スキーマが {geometry.get('schema')!r} です")
    if args.seed_view not in face_boxes["views"]:
        raise SystemExit(f"--seed-view {args.seed_view} は face_boxes.json の views にありません")
    bg = tuple(face_boxes["bg_color"])
    dev = "cuda"

    cond = args.cond or (f"prop{'_depth' if args.control == 'depth' else ''}_s{args.strength[0]:g}_c{args.cn_scale:g}_r{args.refine_strength:g}"
                         + (f"_b{args.depth_blur:g}" if args.control == "depth" and args.depth_blur > 0 else "")
                         + (f"_lm{args.landmark_scale:g}" if args.landmarks else "")
                         + (f"_tile{args.tile_scale:g}" if args.tile_scale > 0 else "")
                         + (f"_ip{args.ip_scale:g}" if args.ip_ref else ""))
    out_dir = run_dir / args.out_subdir / cond
    if (out_dir / "params.json").exists() and not args.overwrite:
        raise SystemExit(f"{out_dir} は作成済みです（視点が前の視点の結果に依存するので途中から再開できません。"
                         "--overwrite で作り直す）")
    for sub in ("masks", "crops"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    views = {n: View(run_dir, face_boxes, geometry, n, dev, args.drop_floaters) for n in face_boxes["views"]}
    set_directions(list(views.values()))
    seed = views[args.seed_view]
    order = sorted(views, key=lambda n: view_angle(views[n], seed))
    prompt = common.POS + args.prompt
    negative = common.NEG + (", " + args.negative if args.negative else "")
    params = {k: v for k, v in vars(args).items() if k not in ("run", "overwrite", "strength")}
    record = {
        "schema": io.PARAMS_SCHEMA, "created_at": io.now(),
        "producer": {"repo": "3dgs-for-styletransfer", "script": "noobai/scripts/propagate_3dgs.py",
                     "git_commit": os.environ.get("GIT_COMMIT") or None, "command": " ".join(sys.argv)},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "diffusers": __import__("diffusers").__version__, "dtype": "bfloat16"},
        "params": dict(params, strength=args.strength[0], prompt=prompt, negative_prompt=negative),
        "face_boxes": {"path": os.path.relpath(face_boxes_path, out_dir), "sha256": io.sha256(face_boxes_path)},
        "order": order, "views": {},
    }
    io.write_style_config(out_dir, face_boxes_path, face_boxes)
    ip_ref = Image.open(args.ip_ref).convert("RGB") if args.ip_ref else None
    pipe, control, cn_scales, cn_ends = load_pipe(args)
    # プロンプトは 77 トークンを超えても切り捨てずにエンコードする（全視点で同じなので 1 回だけ）
    embeds = common.encode_prompt_long(pipe, prompt, negative)
    # 全体を作り直すとき（シード視点と --refine-strength）は img2img を使う（同じモデルを共有する）。
    # inpainting のパイプラインは strength 1.0 で ControlNet が効かない（diffusers 0.41 で確認）ので、
    # 部分的に描き足すときも strength を INPAINT_MAX_STRENGTH までにする。
    from diffusers import StableDiffusionXLControlNetImg2ImgPipeline
    img2img = StableDiffusionXLControlNetImg2ImgPipeline(**pipe.components)
    img2img.set_progress_bar_config(disable=True)

    points = json.loads(Path(args.landmarks).read_text())["points"] if args.landmarks else None
    auto_squash = args.squash == "auto"
    if (auto_squash or args.squash < 1.0) and points is None:
        raise SystemExit("--squash には --landmarks（目の高さを求めるため）が必要です")
    if auto_squash and not all(0.0 < s <= 1.0 for s in args.squash_candidates + [args.squash_fallback]):
        raise SystemExit("--squash-candidates と --squash-fallback は (0, 1] の数です")
    # 使う倍率。auto ならシード視点で決めてから、描き足しの生成に使う
    squash = {"value": 1.0 if auto_squash else args.squash}

    def squashed(v, x, mask, ctrl, strength):
        """--squash: 目の高さより下を縦に縮めた入力で generate し、結果を伸ばして戻す。"""
        s = squash["value"]
        y_eye = eye_line(v, points, args.size)
        sq = lambda im, border: squash_remap(im, y_eye, s, False, border)  # noqa: E731
        ctrls = ctrl if isinstance(ctrl, list) else [ctrl]
        # tile（3 つ目）の入力は背景色、それ以外（深度・線）は黒で外側を埋める
        ctrls = [sq(c, bg if args.tile_scale > 0 and i == len(ctrls) - 1 else (0, 0, 0)) for i, c in enumerate(ctrls)]
        y = generate(sq(x, bg), None if mask is None else sq(mask, 0),
                     ctrls if isinstance(ctrl, list) else ctrls[0], strength)
        return np.asarray(squash_remap(Image.fromarray(y), y_eye, s, True, bg))

    def use_squash(v):
        return squash["value"] < 1.0 and angle_from_front(v, points) <= args.squash_max_angle

    def generate_seed(v, crop_render, ctrl, sil_soft):
        """シード視点を squash["value"] の倍率で生成する（生成解像度の顔クロップ）。"""
        if not use_squash(v):
            return generate(crop_render, None, ctrl, args.strength[0])
        y = squashed(v, crop_render, None, ctrl, args.strength[0])
        al = np.asarray(to_gen(np.repeat(sil_soft[..., None] * 255, 3, 2).astype(np.uint8), v.square))[..., :1] / 255.0
        y = Image.fromarray((y * al + np.array(bg) * (1 - al)).round().astype(np.uint8))
        return generate(y, None, ctrl, args.squash_refine) if args.squash_refine > 0 else np.asarray(y)

    def choose_squash(v, crop_render, ctrl, sil_soft):
        """--squash auto: シード視点を各候補の倍率で生成し、口の高さ（OpenPose）が 3D の特徴点から求めた本来の
        高さに最も近いものを選ぶ。誤差の差が --squash-tolerance 以内なら縮める量の少ない方。
        (選んだ倍率で生成した画像, params.json に残す記録) を返す。"""
        target = mouth_height(project_points(v, points, args.size))
        if target is None:
            raise SystemExit("--squash auto: 3D の特徴点に目尻・目・口の点が足りません")
        if angle_from_front(v, points) > args.squash_max_angle:
            log("--squash auto: シード視点が顔の正面から --squash-max-angle を超えているので縮めません")
            squash["value"] = 1.0
            return generate_seed(v, crop_render, ctrl, sil_soft), {"target": round(target, 3), "chosen": 1.0,
                                                                    "reason": "seed view beyond --squash-max-angle"}
        from controlnet_aux.open_pose import OpenposeDetector
        det = OpenposeDetector.from_pretrained(common.ANNOTATORS)
        det.to("cuda")
        tried = []
        for s in sorted(set(args.squash_candidates), reverse=True):
            squash["value"] = s
            y = generate_seed(v, crop_render, ctrl, sil_soft)
            h = mouth_height(detect_face_points(det, y))
            tried.append((s, h, y))
            log(f"--squash auto: 倍率 {s:g}  口の高さ {'検出できず' if h is None else f'{h:.3f}'}"
                f"（本来 {target:.3f}）")
        del det
        torch.cuda.empty_cache()
        found = [(s, h, y) for s, h, y in tried if h is not None]
        if found:
            best = min(abs(h - target) for _, h, _ in found)
            s, h, y = max((c for c in found if abs(c[1] - target) <= best + args.squash_tolerance),
                          key=lambda c: c[0])
            reason = "closest mouth height"
        else:
            s, h = args.squash_fallback, None
            y = next((yy for ss, _, yy in tried if ss == s), None)
            if y is None:
                squash["value"] = s
                y = generate_seed(v, crop_render, ctrl, sil_soft)
            reason = "no face detected; --squash-fallback"
        squash["value"] = s
        log(f"--squash auto: 倍率 {s:g} を使う（{reason}）")
        sheet = Image.new("RGB", (384 * len(tried), 384 + 30), "white")
        d = ImageDraw.Draw(sheet)
        for j, (ss, hh, yy) in enumerate(tried):
            sheet.paste(Image.fromarray(yy).resize((384, 384), Image.LANCZOS), (384 * j, 30))
            d.text((384 * j + 6, 8), f"squash {ss:g}  mouth {'-' if hh is None else f'{hh:.2f}'} / {target:.2f}"
                   + ("  <- chosen" if ss == s else ""), fill=(0, 0, 0))
        sheet.save(out_dir / "squash_auto.jpg", quality=90)
        return y, {"target": round(target, 3), "chosen": s, "reason": reason,
                   "candidates": [{"squash": ss, "mouth": None if hh is None else round(hh, 3)} for ss, hh, _ in tried]}

    def generate(x, mask, ctrl, strength):
        """mask が None なら全体を img2img で、そうでなければ mask の白い部分だけを inpainting で作り直す。"""
        multi = isinstance(ctrl, list)
        kw = dict(**embeds, image=x, control_image=ctrl,
                  controlnet_conditioning_scale=cn_scales if multi else cn_scales[0],
                  control_guidance_end=cn_ends if multi else cn_ends[0],
                  guidance_scale=args.cfg, num_inference_steps=args.steps, width=args.size, height=args.size,
                  generator=common.generator(args.seed))
        if ip_ref is not None:
            kw["ip_adapter_image"] = ip_ref
        if mask is None:
            return np.asarray(img2img(strength=strength, **kw).images[0])
        return np.asarray(pipe(mask_image=mask, strength=min(strength, INPAINT_MAX_STRENGTH), **kw).images[0])

    def to_gen(img, sq):
        return Image.fromarray(io.crop_square(img, sq, bg)).resize((args.size, args.size), Image.LANCZOS)

    def from_gen(base, y, sq):
        return io.paste_back(base, np.asarray(Image.fromarray(y).resize((sq[2], sq[2]), Image.LANCZOS)), sq)

    done = []
    hops = {}           # 視点名 -> シード視点（または作り直した視点）からの受け渡し回数
    t0 = time.time()
    for i, name in enumerate(order):
        v = views[name]
        t = time.time()
        sq = v.square
        x0, y0, x1, y1 = v.clip
        render = v.render_np
        sil_soft = io.silhouette_mask(v.alpha_np, args.alpha_threshold, args.dilate_px, args.feather_sigma)
        core = v.alpha_np >= round(args.alpha_threshold * 255)
        region = np.zeros_like(core)
        region[y0:y1, x0:x1] = sil_soft[y0:y1, x0:x1] > 0
        crop_render = to_gen(render, sq)
        ctrl = control(v, crop_render)

        if name == seed.name:
            known = np.zeros_like(core)
            if auto_squash:
                y, record["squash_auto"] = choose_squash(v, crop_render, ctrl, sil_soft)
            else:
                y = generate_seed(v, crop_render, ctrl, sil_soft)
            composed = from_gen(render, y, sq)
            kind, frac, sources = "seed", 1.0, []
            filled = region
            hops[name] = 0.0
        else:
            near = sorted(done, key=lambda k: view_angle(views[k], v))
            if args.source_window > 0:
                limit = view_angle(views[near[0]], v) + args.source_window
                near = sorted((k for k in near if view_angle(views[k], v) <= limit),
                              key=lambda k: (round(hops[k]), view_angle(views[k], v)))
            sources = near[:args.max_sources]
            color, valid, counts = warp(v, [views[k] for k in sources], args, bg)
            hops[name] = 1.0 + (sum(c * hops[k] for c, k in zip(counts, sources)) / sum(counts)
                                if sum(counts) > 0 else 0.0)
            known = valid.cpu().numpy()
            composed = render.copy()
            composed[known] = to_uint8(color)[known]
            unknown = region & ~known
            frac = float((unknown & core).sum()) / max(int((core & region).sum()), 1)
            if frac >= args.inpaint_threshold:
                m = io.crop_square(unknown.astype(np.uint8) * 255, sq, 0)
                m = np.asarray(Image.fromarray(m).resize((args.size, args.size), Image.NEAREST)) > 0
                if args.mask_dilate > 0:
                    m = ndimage.maximum_filter(m, size=2 * args.mask_dilate + 1)
                w = np.maximum(ndimage.gaussian_filter(m.astype(np.float32), args.mask_blur), m)[..., None] \
                    if args.mask_blur > 0 else m[..., None].astype(np.float32)
                x = to_gen(composed, sq)
                mask_img = Image.fromarray(m.astype(np.uint8) * 255)
                y = squashed(v, x, mask_img, ctrl, args.inpaint_strength) if use_squash(v) else \
                    generate(x, mask_img, ctrl, args.inpaint_strength)
                y = np.clip(np.round(w * y + (1 - w) * np.asarray(x, np.float32)), 0, 255).astype(np.uint8)
                w_full = io.paste_back(np.zeros(core.shape, np.uint8),
                                       np.asarray(Image.fromarray((w[..., 0] * 255).astype(np.uint8))
                                                  .resize((sq[2], sq[2]), Image.BILINEAR)), sq)
                gen = from_gen(render, y, sq)
                filled = (w_full >= 128) & region
                composed[filled] = gen[filled]      # 射影した画素は貼り戻しの再サンプリングを通さない
                kind = "inpaint"
            else:
                hole = unknown.astype(np.uint8) * 255
                fill = cv2.inpaint(np.ascontiguousarray(composed[y0:y1, x0:x1]), hole[y0:y1, x0:x1], 5,
                                   cv2.INPAINT_TELEA)
                composed[y0:y1, x0:x1][unknown[y0:y1, x0:x1]] = fill[unknown[y0:y1, x0:x1]]
                filled = unknown
                kind = "warp"
        before = io.composite(composed, sil_soft, bg)
        reanchor = name != seed.name and args.reanchor_hops > 0 and hops[name] >= args.reanchor_hops
        refine = args.reanchor_strength if reanchor else args.refine_strength
        hops_used = hops[name]
        if reanchor:
            hops[name] = 0.0
            kind += "+reanchor"
        if name != seed.name and refine > 0:
            from_render = reanchor and args.reanchor_init == "render"
            x = crop_render if from_render else to_gen(before, sq)
            y = generate(x, None, ctrl, refine).astype(np.float32)
            if args.keep_color_sigma > 0 and not (reanchor and args.reanchor_init != "warped"):
                blur = lambda a: ndimage.gaussian_filter(a, (args.keep_color_sigma, args.keep_color_sigma, 0))
                delta = blur(np.asarray(x, np.float32)) - blur(y)
                if args.keep_color_max > 0:
                    # 作り直しで大きく変わった色（白い穴を髪や肌で塗り直したところなど）は戻さない。
                    # 戻すと、その差が細かい模様として残り、受け渡しのたびに虹色の模様に育つ
                    w = np.clip(1.0 - np.linalg.norm(delta, axis=2, keepdims=True) / args.keep_color_max, 0.0, 1.0)
                    delta = w * delta
                y = y + delta
            if args.max_chroma_gain > 0:
                y = limit_chroma(y, np.asarray(x, np.float32), args.max_chroma_gain)
            composed = from_gen(render, np.clip(np.round(y), 0, 255).astype(np.uint8), sq)

        final = render.copy()
        final[y0:y1, x0:x1] = io.composite(composed, sil_soft, bg)[y0:y1, x0:x1]
        Image.fromarray(final).save(out_dir / v.file)
        v.finish(final)
        done.append(name)

        vis = (before.astype(np.float32) * 0.5).astype(np.uint8)
        vis[known & region] = vis[known & region] // 2 + np.array([0, 110, 0], np.uint8)
        tint = np.array([120, 0, 0] if kind.split("+")[0] in ("seed", "inpaint") else [110, 110, 0], np.uint8)
        vis[filled] = vis[filled] // 2 + tint
        Image.fromarray(io.crop_square(vis, sq, 0)).resize((512, 512)).save(out_dir / "masks" / v.file)
        tiles = [crop_render, to_gen(before, sq), to_gen(final, sq)] + (list(ctrl[1:]) if isinstance(ctrl, list) else [])
        Image.fromarray(np.hstack([np.asarray(im.resize((384, 384), Image.LANCZOS)) for im in tiles])).save(
            out_dir / "crops" / v.file)

        angle = view_angle(v, seed)
        record["views"][name] = {"status": "ok", "kind": kind, "unknown_frac": round(frac, 4),
                                 "angle_from_seed": round(angle, 2), "sources": sources,
                                 "hops": round(hops_used, 2),
                                 "seconds": round(time.time() - t, 2)}
        io.write_json(out_dir / "params.json", dict(record, updated_at=io.now()))
        log(f"[{i + 1}/{len(order)}] {name}  {kind}  unknown {frac:.3f}  angle {angle:.1f}  hops {hops_used:.1f}"
            f"  ({time.time() - t0:.0f}s)")
        if args.stop_after_seed:
            log("--stop-after-seed: シード視点だけで終わります")
            break
    kinds = [r["kind"].split("+")[0] for r in record["views"].values()]
    record["summary"] = {"ok": len(record["views"]), "skipped": len(order) - len(record["views"]), "failed": 0,
                         "inpaint": kinds.count("inpaint"),
                         "warp": kinds.count("warp"),
                         "reanchor": sum("+reanchor" in r["kind"] for r in record["views"].values())}
    io.write_json(out_dir / "params.json", dict(record, updated_at=io.now()))
    log(f"完了: {len(record['views'])} 視点（inpaint {kinds.count('inpaint')}）-> {out_dir}")


if __name__ == "__main__":
    main()
