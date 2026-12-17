"""3DGS のレンダリング画像の顔クロップを、NoobAI-XL + ControlNet(lineart) の img2img でアニメ調に変換する。

--no-controlnet では ControlNet を読み込まず、普通の img2img（SDEdit）で変換する（比較用）。
出力先は s<strength>_nocn/ になり、ControlNet ありの条件とは混ざらない。
--ip-ref では、全視点を 1 枚の参照画像（例: 正面の視点を先に変換したもの）の見た目に IP-Adapter で寄せる。
視点ごとに描き方や色がばらつくのを抑えるため。条件名に _ip<scale>（--ip-adapter が sdxl-plus 以外なら
_ip<scale>-<名前>）が付く。

style_transfer.py --stop_after_render が書いた <run>/renders/face_boxes.json の正方形クロップを
そのまま変換し、レンダリング画像に貼り戻す（クロップを決めるのは 3DGS 側だけ。焼き込みの損失範囲と
変換範囲を必ず一致させるため）。焼き込みではガウシアンの位置が固定されるので、--silhouette render
（既定）では変換結果を元のシルエット（renders_alpha）で切り抜き、外側を背景色に戻す。

例（コンテナ内）:
  python scripts/stylize_3dgs.py --run /data/3dgs/sample03-noobai \\
      --prompt '1boy, solo, portrait, face, simple background, white background'
  python scripts/stylize_3dgs.py --run /data/3dgs/sample03-noobai --every 10 \\
      --strength 0.5 0.7 0.9 --cn-scale 0.3 0.6 0.9 --prompt '...'
  python scripts/stylize_3dgs.py --run /data/3dgs/sample03-noobai --every 10 --no-controlnet \
      --strength 0.3 0.5 0.7 0.9 --prompt '...'
出力: <run>/<out-subdir>/s<strength>_c<cn_scale>/{<image_name>.png, crops/, lineart/, params.json,
      style_config.yml, run_*.log}
"""
import common  # 警告フィルタを先に設定するため最初に import する

import argparse
import fnmatch
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import threedgs_io as io


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="ラン用ディレクトリ（renders/face_boxes.json があること）")
    p.add_argument("--out-subdir", default="noobai", help="出力先 <run>/<NAME>/<cond>/")
    common.add_generation_args(p, strength=0.7)
    p.add_argument("--cn-scale", type=float, nargs="+", default=[0.6],
                   help="線画にどれだけ従わせるか。複数指定するとすべて試す")
    p.add_argument("--cn-end", type=float, default=0.8, help="ControlNet を効かせる工程の割合（終盤は形の自由度を残す）")
    p.add_argument("--ip-ref", default=None,
                   help="IP-Adapter の参照画像。全視点をこの画像の見た目に寄せる（条件名に _ip<scale> が付く）")
    p.add_argument("--ip-scale", type=float, nargs="+", default=[0.5],
                   help="--ip-ref の効き具合。複数指定するとすべて試す")
    p.add_argument("--ip-adapter", choices=sorted(common.IP_ADAPTERS), default="noob",
                   help="noob: NoobAI 向けに追加学習したもの / sdxl-plus: SDXL base 用（NoobAI では崩れる、比較用）")
    p.add_argument("--no-controlnet", action="store_true",
                   help="ControlNet を使わず普通の img2img で変換する（--cn-scale / --cn-end / --save-lineart は無視）")
    p.add_argument("--size", type=int, default=1024, help="クロップを変換する解像度（正方形）")
    p.add_argument("--silhouette", choices=["render", "free"], default="render",
                   help="render: 変換結果を元のシルエットで切り抜く / free: 何もしない（比較用）")
    p.add_argument("--alpha-threshold", type=float, default=0.5)
    p.add_argument("--dilate-px", type=int, default=4, help="シルエットを広げる画素数（輪郭を削らないため）")
    p.add_argument("--feather-sigma", type=float, default=1.5, help="シルエットの境界のぼかし")
    p.add_argument("--views", default=None, help="対象の視点を glob で絞る（例: 'Cam?rev_frame_0000[1-2]*'）")
    p.add_argument("--every", type=int, default=1, help="N 視点ごとに 1 つだけ処理する（パラメータ探索用）")
    p.add_argument("--save-lineart", action="store_true", help="ControlNet に渡した線画も保存する")
    return p.parse_args()


class CondOutput:
    """1 条件分の出力ディレクトリ・ログ・params.json。"""

    def __init__(self, run_dir, args, name, params, face_boxes, face_boxes_path, base_record):
        self.dir = Path(run_dir) / args.out_subdir / name
        (self.dir / "crops").mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
        params_path = self.dir / "params.json"
        old = json.loads(params_path.read_text()) if params_path.exists() else {}
        if old and old.get("params") != params:
            raise SystemExit(f"{params_path} は別の条件で作られています（{old.get('params')}）。"
                             "--out-subdir を変えるか、ディレクトリを消してください")
        self.params_path = params_path
        self.record = dict(base_record, params=params, views=old.get("views", {}))
        self.record["face_boxes"] = {"path": os.path.relpath(face_boxes_path, self.dir),
                                     "sha256": io.sha256(face_boxes_path)}
        for name_, reason in face_boxes["skipped"].items():
            self.record["views"][name_] = {"status": "skipped", "reason": "no_box", "detail": reason}
        io.write_style_config(self.dir, face_boxes_path, face_boxes)

    def log(self, msg):
        print(msg, flush=True)
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")

    def save(self):
        views = self.record["views"]
        ok = [v for v in views.values() if v["status"] == "ok"]
        self.record["summary"] = {
            "ok": len(ok), "skipped": sum(v["status"] == "skipped" for v in views.values()),
            "failed": sum(v["status"] == "failed" for v in views.values()),
            "total_seconds": round(sum(v.get("seconds", 0.0) for v in ok), 1),
        }
        self.record["updated_at"] = io.now()
        io.write_json(self.params_path, self.record)


def main():
    args = parse_args()
    run_dir = Path(args.run)
    face_boxes, face_boxes_path = io.load_face_boxes(run_dir)
    bg = tuple(face_boxes["bg_color"])
    names = sorted(face_boxes["views"])
    if args.views:
        names = [n for n in names if fnmatch.fnmatch(n, args.views)]
    names = names[::args.every]
    if not names:
        raise SystemExit("対象の視点がありません（--views / --every を確認してください）")

    prompt = common.POS + args.prompt
    silhouette = {"mode": args.silhouette, "alpha_threshold": args.alpha_threshold,
                  "dilate_px": args.dilate_px, "feather_sigma": args.feather_sigma}
    base_record = {
        "schema": io.PARAMS_SCHEMA, "created_at": io.now(),
        "producer": {"repo": "3dgs-for-styletransfer", "script": "noobai/scripts/stylize_3dgs.py",
                     "git_commit": os.environ.get("GIT_COMMIT") or None, "command": " ".join(sys.argv)},
        "models": {"base": {"id": common.MODEL, "revision": common.model_revision(common.MODEL)}},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "diffusers": __import__("diffusers").__version__, "dtype": "bfloat16",
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
    }
    if not args.no_controlnet:
        base_record["models"].update({
            "controlnet": {"id": common.CONTROLNET, "revision": common.model_revision(common.CONTROLNET),
                           "variant": "fp16"},
            "annotator": {"id": common.ANNOTATORS, "revision": common.model_revision(common.ANNOTATORS),
                          "file": "sk_model.pth"},
        })
    common_params = {"steps": args.steps, "cfg": args.cfg, "seed": args.seed, "size": args.size,
                     "scheduler": "EulerAncestralDiscreteScheduler", "prompt": prompt, "negative_prompt": common.NEG}
    ip_ref = None
    if args.ip_ref:
        ip_ref = Image.open(args.ip_ref).convert("RGB")
        adapter = common.IP_ADAPTERS[args.ip_adapter]
        base_record["models"]["ip_adapter"] = dict(adapter, name=args.ip_adapter,
                                                   revision=common.model_revision(adapter["repo"]))
        base_record["models"]["ip_image_encoder"] = dict(
            common.IP_IMAGE_ENCODER, revision=common.model_revision(common.IP_IMAGE_ENCODER["repo"]))
    combos = {}
    for s in args.strength:
        if args.no_controlnet:
            bases = {f"s{s:g}_nocn": {"strength": s, "controlnet": False}}
        else:
            bases = {f"s{s:g}_c{c:g}": {"strength": s, "cn_scale": c, "cn_end": args.cn_end,
                                                "lineart": {"coarse": False, "detect_resolution": 1024}}
                     for c in args.cn_scale}
        for name, base in bases.items():
            if ip_ref is None:
                combos[name] = {**base, **common_params, "silhouette": silhouette}
                continue
            tag = "" if args.ip_adapter == "sdxl-plus" else f"-{args.ip_adapter}"
            for ip in args.ip_scale:
                ip_params = {"scale": ip, "ref": os.path.abspath(args.ip_ref), "ref_sha256": io.sha256(args.ip_ref)}
                if args.ip_adapter != "sdxl-plus":
                    ip_params["adapter"] = args.ip_adapter
                combos[f"{name}_ip{ip:g}{tag}"] = {**base, **common_params, "silhouette": silhouette,
                                                   "ip_adapter": ip_params}
    conds = {name: CondOutput(run_dir, args, name, params, face_boxes, face_boxes_path, base_record)
             for name, params in combos.items()}

    jobs = {n: [c for c, out in conds.items() if args.overwrite or not (out.dir / face_boxes["views"][n]["file"]).exists()]
            for n in names}
    jobs = {n: cs for n, cs in jobs.items() if cs}
    total = len(names) * len(conds)
    n_jobs = sum(map(len, jobs.values()))
    print(f"{len(names)} 視点 × {len(conds)} 条件 = {total} 件中 {n_jobs} 件を処理（スキップ {total - n_jobs} 件）", flush=True)
    for out in conds.values():
        out.save()
    if not jobs:
        return

    if args.no_controlnet:
        pipe, lineart = common.load_img2img(), None
    else:
        pipe, lineart = common.load_controlnet_img2img()
    if ip_ref is not None:
        common.add_ip_adapter(pipe, args.ip_adapter, args.ip_scale[0])
    t0, done, failed = time.time(), 0, 0
    for name, cond_names in jobs.items():
        view = face_boxes["views"][name]
        square = view["square"]
        try:
            render, alpha = io.load_view(run_dir, face_boxes, name)
            crop = Image.fromarray(io.crop_square(render, square, bg))
            x = crop.resize((args.size, args.size), Image.LANCZOS)
            crop_a = io.crop_square(alpha, square, 0)
            mask = io.silhouette_mask(np.asarray(Image.fromarray(crop_a).resize((args.size, args.size), Image.BILINEAR)),
                                      args.alpha_threshold, args.dilate_px, args.feather_sigma)
            # 線画は視点ごとに 1 回だけ抽出し、全条件で使い回す
            ctrl = None
            if lineart is not None:
                ctrl = lineart(x, coarse=False, detect_resolution=1024, image_resolution=args.size)
                ctrl = ctrl.resize(x.size, Image.LANCZOS)
            if args.save_lineart and ctrl is not None:
                for c in cond_names:
                    (conds[c].dir / "lineart").mkdir(exist_ok=True)
                    ctrl.save(conds[c].dir / "lineart" / view["file"])
        except Exception:
            for c in cond_names:
                conds[c].record["views"][name] = {"status": "failed", "error": traceback.format_exc(limit=3)}
                conds[c].log(f"[失敗] {name}: 前処理\n{traceback.format_exc()}")
                conds[c].save()
            failed += len(cond_names)
            continue

        for c in cond_names:
            out = conds[c]
            p = out.record["params"]
            t = time.time()
            extra = {}
            if ip_ref is not None:
                pipe.set_ip_adapter_scale(p["ip_adapter"]["scale"])
                extra["ip_adapter_image"] = ip_ref
            try:
                if ctrl is None:
                    y = pipe(prompt=prompt, negative_prompt=common.NEG, image=x, strength=p["strength"],
                             guidance_scale=args.cfg, num_inference_steps=args.steps,
                             generator=common.generator(args.seed), **extra).images[0]
                else:
                    y = pipe(prompt=prompt, negative_prompt=common.NEG, image=x, control_image=ctrl,
                             strength=p["strength"], controlnet_conditioning_scale=p["cn_scale"],
                             control_guidance_end=args.cn_end, guidance_scale=args.cfg,
                             num_inference_steps=args.steps, width=args.size, height=args.size,
                             generator=common.generator(args.seed), **extra).images[0]
                y = np.asarray(y)
                if args.silhouette == "render":
                    y = io.composite(y, mask, bg)
                y_side = np.asarray(Image.fromarray(y).resize((square[2], square[2]), Image.LANCZOS))
                Image.fromarray(io.paste_back(render, y_side, square)).save(out.dir / view["file"])
                preview = Image.new("RGB", (1024, 512))
                preview.paste(x.resize((512, 512), Image.LANCZOS), (0, 0))
                preview.paste(Image.fromarray(y).resize((512, 512), Image.LANCZOS), (512, 0))
                preview.save(out.dir / "crops" / view["file"])
                out.record["views"][name] = {"status": "ok", "seconds": round(time.time() - t, 2)}
            except Exception:
                out.record["views"][name] = {"status": "failed", "error": traceback.format_exc(limit=3)}
                out.log(f"[失敗] {c}/{name}\n{traceback.format_exc()}")
                failed += 1
            out.save()
            done += 1
            el = time.time() - t0
            out.log(f"[{done}/{n_jobs}] {c}/{name}  ({el / done:.1f}s/枚, 残り約 {el / done * (n_jobs - done) / 60:.1f} 分)")

    for c, out in conds.items():
        s = out.record["summary"]
        print(f"{c}: ok {s['ok']} / skipped {s['skipped']} / failed {s['failed']} -> {out.dir}")
    if failed:
        raise SystemExit(f"{failed} 件の変換に失敗しました（各条件の params.json と run_*.log を確認してください）")


if __name__ == "__main__":
    main()
