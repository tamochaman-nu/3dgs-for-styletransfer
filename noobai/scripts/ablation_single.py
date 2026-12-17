"""修論の比較実験: 1 視点の変換（propagate_3dgs.py のシード視点と同じ処理）で、ControlNet の条件・強度・
口の位置の補正・シルエットの切り抜きを 1 つずつ変えて生成し、指標を測る。モデルは 1 回だけ読み込む。

既定値は v2（sample04-prop の v2_orig_s0）と同じ: 深度 1.0（終了 1.0、ぼかし 16）、特徴点の線画 0.4（終了 0.5、
太さ 4、anime_chin）、tile 0.2（終了 1.0、ぼかし 8）、squash 0.8（+ 作り直し 0.3）、強度 1.0。

指標（生成解像度 1024 の顔クロップ、シルエット = renders_alpha >= 0.5）:
  lm_err   OpenPose で検出した顔の特徴点（眉・目・鼻・口 17〜67）と、3D の特徴点を投影した位置との距離の平均
           （目尻間の距離 = 1）。検出できなければ None
  mouth    口の高さ（mouth_height、目尻間の距離 = 1）。本来の高さは mouth_ref
  dE       σ=16 でぼかした生成結果とレンダリング画像の Lab の色差の平均（シルエット内）: 大まかな色が入力に従う度合い
  sharp    ラプラシアンの分散（グレースケール、シルエット内）
  sil_iou  切り抜く前の生成結果の前景（背景色との差 > 30）とシルエットの IoU

  python scripts/ablation_single.py --run /data/3dgs/sample04-prop \
      --views Cam3_frame_00016.jpg Cam1_frame_00019.jpg --seeds 0 1 2 --out /data/3dgs/sample04-prop/review/thesis/single
出力: <out>/<視点>/<条件>_s<seed>.png（切り抜き後）, raw/<条件>_s<seed>.png（切り抜き前）, controls/*.png,
      metrics.json
"""
import common  # noqa: F401  警告フィルタを先に設定する

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import propagate_3dgs as P
import threedgs_io as io

PROMPT = "1boy, solo, portrait, face, simple background, white background"
FULL = dict(strength=1.0, depth=0.6, depth_end=0.5, blur=16.0, lm=0.4, lm_end=0.5, lm_style="anime_chin",
            tile=0.2, tile_end=1.0, squash=0.8)
NOSQ = dict(FULL, squash=1.0)
OFF = dict(depth=0.0, lm=0.0, tile=0.0)
VARIANTS = {
    # ControlNet の組み合わせ（口の位置の補正なし）
    "none": dict(NOSQ, **OFF),
    "depth": dict(NOSQ, lm=0.0, tile=0.0),
    "depth_b0": dict(NOSQ, lm=0.0, tile=0.0, blur=0.0),
    "lm": dict(NOSQ, depth=0.0, tile=0.0),
    "tile": dict(NOSQ, depth=0.0, lm=0.0),
    "depth_lm": dict(NOSQ, tile=0.0),
    "depth_tile": dict(NOSQ, lm=0.0),
    "full_nosq": NOSQ,
    "full": FULL,
    # ControlNet なしの img2img（SDEdit）の強度
    "nocn_s0.4": dict(NOSQ, **OFF, strength=0.4),
    "nocn_s0.6": dict(NOSQ, **OFF, strength=0.6),
    "nocn_s0.8": dict(NOSQ, **OFF, strength=0.8),
    # 3 つの条件ありの強度
    "s0.6": dict(NOSQ, strength=0.6),
    "s0.8": dict(NOSQ, strength=0.8),
    # 各条件の強さ・形式
    "lm0.8": dict(NOSQ, lm=0.8),
    "lm1.2": dict(NOSQ, lm=1.2),
    "lm_end1": dict(NOSQ, lm_end=1.0),
    "lmfull": dict(NOSQ, lm_style="full"),
    "tile0.5": dict(NOSQ, tile=0.5),
    "tile1.0": dict(NOSQ, tile=1.0),
    "depth_b32": dict(NOSQ, blur=32.0),
    "depth0.5": dict(NOSQ, depth=0.5),
    # 深度の条件を強さ 1.0・最後まで効かせた場合（等高線のような線が出る）
    "depth1.0": dict(NOSQ, lm=0.0, tile=0.0, depth=1.0, depth_end=1.0),
    "full_d1.0": dict(FULL, depth=1.0, depth_end=1.0),
    "full_nosq_d1.0": dict(NOSQ, depth=1.0, depth_end=1.0),
    # 口の位置の補正の倍率
    "sq0.9": dict(FULL, squash=0.9),
    "sq0.7": dict(FULL, squash=0.7),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--views", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--cfg", type=float, default=5.5)
    p.add_argument("--drop-floaters", type=int, default=8, help="propagate_3dgs.py の --drop-floaters と同じ")
    a = p.parse_args()
    run, out = Path(a.run), Path(a.out)
    face_boxes, _ = io.load_face_boxes(run)
    geometry = json.loads((run / "renders_depth" / "cameras.json").read_text())
    bg = tuple(face_boxes["bg_color"])
    views = {n: P.View(run, face_boxes, geometry, n, "cuda", a.drop_floaters) for n in face_boxes["views"]}
    P.set_directions(list(views.values()))
    points = json.loads((run / "face_landmarks" / "landmarks3d.json").read_text())["points"]

    largs = argparse.Namespace(control="depth", cn_scale=1.0, cn_end=1.0, depth_blur=16.0, size=1024,
                               landmarks=str(run / "face_landmarks" / "landmarks3d.json"), landmark_scale=0.4,
                               landmark_end=0.5, landmark_width=4, landmark_style="anime_chin", chin_angle=35.0,
                               depth_tol=0.06, tile_scale=0.2, tile_end=1.0, tile_blur=8.0, ip_ref=None)
    pipe, _, _, _ = P.load_pipe(largs)
    from diffusers import StableDiffusionXLControlNetImg2ImgPipeline
    img2img = StableDiffusionXLControlNetImg2ImgPipeline(**pipe.components)
    img2img.set_progress_bar_config(disable=True)
    embeds = common.encode_prompt_long(pipe, common.POS + PROMPT, common.NEG)
    from controlnet_aux.open_pose import OpenposeDetector
    det = OpenposeDetector.from_pretrained(common.ANNOTATORS)
    det.to("cuda")
    S = 1024

    def gen(x, ctrls, cfg, strength, seed):
        return np.asarray(img2img(**embeds, image=x, control_image=ctrls, strength=strength,
                                  controlnet_conditioning_scale=[cfg["depth"], cfg["lm"], cfg["tile"]],
                                  control_guidance_end=[cfg["depth_end"], cfg["lm_end"], cfg["tile_end"]],
                                  guidance_scale=a.cfg, num_inference_steps=a.steps, width=S, height=S,
                                  generator=common.generator(seed)).images[0])

    metrics = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else {}
    for name in a.views:
        v = views[name]
        d = out / name.replace(".jpg", "")
        (d / "raw").mkdir(parents=True, exist_ok=True)
        (d / "controls").mkdir(parents=True, exist_ok=True)
        crop_render = Image.fromarray(io.crop_square(v.render_np, v.square, bg)).resize((S, S), Image.LANCZOS)
        sil_soft = io.silhouette_mask(v.alpha_np, 0.5, 4, 1.5)
        al = np.asarray(Image.fromarray((io.crop_square(sil_soft, v.square, 0) * 255).astype(np.uint8))
                        .resize((S, S), Image.BILINEAR)).astype(np.float32)[..., None] / 255.0
        core = np.asarray(Image.fromarray(io.crop_square(v.alpha_np, v.square, 0)).resize((S, S), Image.BILINEAR)) >= 128
        proj = P.project_points(v, points, S)
        span = float(np.hypot(*np.subtract(proj[45], proj[36])))
        ref = {"mouth_ref": P.mouth_height(proj), "angle_from_front": P.angle_from_front(v, points),
               "angle_from_seed": None}
        crop_render.save(d / "controls" / "render.png")
        lmimg = {st: P.landmark_control(v, points, S, 4, 0.06, st, 35.0) for st in ("anime_chin", "full")}
        lmimg["anime_chin"].save(d / "controls" / "landmarks.png")
        lmimg["full"].save(d / "controls" / "landmarks_full.png")
        tile = P.tile_control(v, crop_render, S, 8.0)
        tile.save(d / "controls" / "tile.png")
        depths = {}
        for b in (0.0, 16.0, 32.0):
            depths[b] = P.depth_control(v, S, b)
            depths[b].save(d / "controls" / f"depth_b{b:g}.png")
        y_eye = P.eye_line(v, points, S)
        lab_r = cv2.cvtColor(cv2.GaussianBlur(np.asarray(crop_render, np.float32) / 255, (0, 0), 16), cv2.COLOR_RGB2LAB)
        rec = metrics.setdefault(name, {"ref": ref, "runs": {}})
        for vn in a.variants:
            cfg = VARIANTS[vn]
            ctrls = [depths[cfg["blur"]], lmimg[cfg["lm_style"]], tile]
            for seed in a.seeds:
                key = f"{vn}_s{seed}"
                t = time.time()
                use_sq = cfg["squash"] < 1.0 and ref["angle_from_front"] <= 45.0
                if use_sq:
                    sq = lambda im, border: P.squash_remap(im, y_eye, cfg["squash"], False, border)  # noqa: E731
                    y = gen(sq(crop_render, bg), [sq(c, (0, 0, 0)) for c in ctrls[:2]] + [sq(ctrls[2], bg)],
                            cfg, cfg["strength"], seed)
                    y = np.asarray(P.squash_remap(Image.fromarray(y), y_eye, cfg["squash"], True, bg))
                    y = Image.fromarray((y * al + np.array(bg) * (1 - al)).round().astype(np.uint8))
                    y = gen(y, ctrls, cfg, 0.3, seed)
                else:
                    y = gen(crop_render, ctrls, cfg, cfg["strength"], seed)
                Image.fromarray(y).save(d / "raw" / f"{key}.png")
                cut = (y * al + np.array(bg) * (1 - al)).round().astype(np.uint8)
                Image.fromarray(cut).save(d / f"{key}.png")
                # 指標
                fg = np.abs(y.astype(np.int16) - np.array(bg)).max(2) > 30
                iou = float((fg & core).sum() / max((fg | core).sum(), 1))
                lab_y = cv2.cvtColor(cv2.GaussianBlur(cut.astype(np.float32) / 255, (0, 0), 16), cv2.COLOR_RGB2LAB)
                dE = float(np.linalg.norm(lab_y - lab_r, axis=2)[core].mean())
                g = cv2.cvtColor(cut, cv2.COLOR_RGB2GRAY)
                sharp = float(cv2.Laplacian(g, cv2.CV_64F)[core].var())
                pts = P.detect_face_points(det, cut)
                pts = {k: (x * S, yy * S) for k, (x, yy) in pts.items()}
                common_k = [k for k in range(17, 68) if k in pts and k in proj]
                lm_err = float(np.mean([np.hypot(pts[k][0] - proj[k][0], pts[k][1] - proj[k][1]) for k in common_k])
                               / span) if len(common_k) >= 20 else None
                rec["runs"][key] = {"lm_err": lm_err, "n_pts": len(common_k), "mouth": P.mouth_height(pts),
                                    "dE": dE, "sharp": sharp, "sil_iou": iou, "seconds": round(time.time() - t, 1)}
                print(name, key, json.dumps(rec["runs"][key]), flush=True)
            (out / "metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
