"""Masked real-eye crops -> anime-style eye decals (RGBA PNG), via the ILVR eye DDPM submodule.

Input: 32x32 eye crops whose outside-the-eye area is masked to white, plus the
eye masks, as written by anime-face-alignment's util/part_crop/crop_parts.py
--mask (--split_eye_sides for the per-side directory layout):
    <in>/eye_l_masked/<name>.png, <in>/eye_l_mask/<name>.png   (--split_eye_sides)
    <in>/eye_masked/<name>_l.png, <in>/eye_mask/<name>_l.png   (default layout)
Pass the directories with "{side}" in place of l/r for the first layout
(e.g. --masked "<in>/eye_{side}_masked"). "l" is the eye on the image's left.

Steps:
  1. ILVR conversion with ilvr-for-anime-faceparts/scripts/ilvr_sample_eye.py,
     run as a subprocess from the submodule root. Defaults: left/right eye DDPMs
     trained on masked anime eyes, CIELAB color transfer restricted to the mask
     (lab_meanstd_l), the anime-eye proxy reference drawn from the mask
     (--proxy ellipse, blend 1.0), down_N=4, range_t=40, 100 steps. That is the
     condition under which nearly every output read as an anime eye in the
     submodule's comparison (docs/20261119_proxy_comparison); its flat skin and
     missing hair do not matter for a decal, which is transparent outside the eye.
  2. Decals: RGB = generated eye, alpha = the input eye mask (--alpha mask), or
     the mask times the sample's distance from the white background
     (--alpha mask_sample). The masked training data have white outside the eye,
     so the edge pixels of a sample are blended with white; --unpremultiply_white
     (default on) removes that white from the RGB so the decal has no white halo.

Output (--out_dir):
  ilvr/            ilvr_sample_eye.py's output (refs/, refs_cond/, samples/, run.json)
  decals/<name>_<side>_seed<S>.png   RGBA decals, same size as the input crops
  decals.json      per decal: input crop, mask, sample, decal, seed, side, and with
                   --parts_jsonl the crop's quad in the source image (where to paste
                   the decal back) and its mask ellipse

Extra arguments after "--" go to ilvr_sample_eye.py unchanged (they override the
defaults above, e.g. -- --down_size 3 --proxy none).
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ILVR_ROOT = os.path.join(HERE, "ilvr-for-anime-faceparts")


def ilvr_args(args):
    """Command line for ilvr_sample_eye.py (paths are absolute; it runs from the submodule root)."""
    if args.model_path:
        models = ["--model_path", args.model_path]
    else:
        models = ["--model_path_l", args.model_path_l, "--model_path_r", args.model_path_r]
    cmd = [sys.executable, "scripts/ilvr_sample_eye.py", *models, "--cfg", args.cfg,
           "--base_samples", args.masked, "--num_refs", "0",
           "--down_N", str(args.down_N), "--range_t", str(args.range_t),
           "--timestep_respacing", str(args.timestep_respacing), "--seeds", args.seeds,
           "--batch_size", str(args.batch_size), "--out_dir", os.path.join(args.out_dir, "ilvr")]
    if args.color_transfer != "none":
        cmd += ["--color_transfer", args.color_transfer, "--color_stats", args.color_stats,
                "--color_mask_dir", args.mask]
    if args.proxy_blend > 0:
        cmd += ["--proxy", "ellipse", "--proxy_mask_dir", args.mask, "--proxy_blend", str(args.proxy_blend)]
    return cmd + args.ilvr_extra


def image_path(data_dir, name):
    """Same rule as the submodule's ilvr_eye.image_path: name is <stem>_l.png; {side} in data_dir picks the folder."""
    if "{side}" not in data_dir:
        return os.path.join(data_dir, name)
    stem, ext = os.path.splitext(name)
    return os.path.join(data_dir.format(side=stem[-1]), stem[:-2] + ext)


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255


def read_mask(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255


def make_decal(sample, mask, alpha_mode, unpremultiply_white, white_scale):
    """sample [H x W x 3], mask [H x W] in [0, 1] -> RGBA [H x W x 4] uint8."""
    alpha = mask
    if alpha_mode == "mask_sample":
        # 0 on the white background, 1 once any channel is white_scale below white
        alpha = alpha * np.clip((1 - sample.min(-1)) / white_scale, 0, 1)
    rgb = sample
    if unpremultiply_white:
        # sample ~ a * color + (1 - a) * white at the edges -> color
        a = alpha[..., None]
        rgb = np.where(a > 1e-3, (sample - (1 - a)) / np.maximum(a, 1e-3), sample)
    rgba = np.concatenate([np.clip(rgb, 0, 1), alpha[..., None]], -1)
    return np.rint(rgba * 255).astype(np.uint8)


def load_parts(path):
    """parts.jsonl (crop_parts.py) -> {(source stem, side): record} for the eyes."""
    parts = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("part") == "eye":
                parts[(os.path.splitext(r["source"])[0], r["side"])] = r
    return parts


def main():
    args = parse_args()
    assert args.model_path or (args.model_path_l and args.model_path_r), \
        "--model_path, or both --model_path_l and --model_path_r"
    args.out_dir = os.path.abspath(args.out_dir)
    ilvr_dir = os.path.join(args.out_dir, "ilvr")
    run_json = os.path.join(ilvr_dir, "run.json")
    if os.path.exists(run_json) and not args.overwrite:
        print(f"[eye_decal] reuse {run_json} (--overwrite to sample again)")
    else:
        cmd = ilvr_args(args)
        print("[eye_decal]", " ".join(cmd), flush=True)
        env = dict(os.environ, PYTHONPATH=args.ilvr_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
        subprocess.run(cmd, cwd=args.ilvr_root, env=env, check=True)

    with open(run_json) as f:
        run = json.load(f)
    parts = load_parts(args.parts_jsonl) if args.parts_jsonl else None
    os.makedirs(os.path.join(args.out_dir, "decals"), exist_ok=True)
    decals = []
    for o in run["outputs"]:
        name = o["ref"]  # <stem>_<side>.png
        stem = os.path.splitext(name)[0]
        side = stem[-1] if stem[-2:] in ("_l", "_r") else None
        mask_path = image_path(args.mask, name)
        sample = read_rgb(os.path.join(ilvr_dir, o["sample"]))
        mask = read_mask(mask_path)
        assert mask.shape == sample.shape[:2], f"{mask_path}: mask {mask.shape} vs sample {sample.shape[:2]}"
        rel = os.path.join("decals", f"{stem}_seed{o['seed']}.png")
        Image.fromarray(make_decal(sample, mask, args.alpha, args.unpremultiply_white, args.white_scale),
                        "RGBA").save(os.path.join(args.out_dir, rel))
        d = {"name": name, "side": side, "seed": o["seed"], "decal": rel,
             "sample": os.path.join("ilvr", o["sample"]), "input": image_path(args.masked, name),
             "mask": mask_path}
        if "cond_png" in o:
            d["cond"] = os.path.join("ilvr", o["cond_png"])
        if parts is not None:
            r = parts.get((stem[:-2] if side else stem, side))
            d["crop"] = None if r is None else {k: v for k, v in r.items() if k not in ("file", "part", "side")}
        decals.append(d)
    with open(os.path.join(args.out_dir, "decals.json"), "w") as f:
        json.dump({"ilvr_run": os.path.relpath(run_json, args.out_dir),
                   "alpha": args.alpha, "unpremultiply_white": args.unpremultiply_white,
                   "decals": decals}, f, indent=2, ensure_ascii=False)
    missing = sum(d.get("crop", 0) is None for d in decals)
    print(f"[eye_decal] {len(decals)} decals -> {os.path.join(args.out_dir, 'decals')}"
          + (f" ({missing} without a parts.jsonl record)" if missing else ""))


def parse_args():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masked", required=True, help="masked eye crops (white outside the eye); may contain {side}")
    p.add_argument("--mask", required=True, help="eye masks (255 = eye) with the same names; may contain {side}")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--parts_jsonl", default="", help="crop_parts.py's parts.jsonl, to record each crop's quad")
    p.add_argument("--ilvr_root", default=os.environ.get("ILVR_ROOT", DEFAULT_ILVR_ROOT),
                   help="ilvr-for-anime-faceparts checkout (default: the submodule next to this script)")
    p.add_argument("--model_path_l", default="", help="left-eye DDPM checkpoint (trained on masked eyes)")
    p.add_argument("--model_path_r", default="", help="right-eye DDPM checkpoint")
    p.add_argument("--model_path", default="", help="a single DDPM for both sides instead of --model_path_l/_r")
    p.add_argument("--cfg", default="", help="the checkpoints' train.cfg (default: <ilvr_root>/ddpm/train.cfg)")
    p.add_argument("--down_N", type=int, default=4)
    p.add_argument("--range_t", type=int, default=40)
    p.add_argument("--timestep_respacing", default="100")
    p.add_argument("--seeds", default="0", help="comma-separated; one decal per input and seed")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--color_transfer", default="lab_meanstd_l",
                   help="ilvr_sample_eye.py --color_transfer, applied inside the mask only (none to skip)")
    p.add_argument("--color_stats", default="", help="default: <ilvr_root>/lists/color_stats_masked.json")
    p.add_argument("--proxy_blend", type=float, default=1.0,
                   help="weight of the anime-eye proxy reference (0 = plain color-transferred crop)")
    p.add_argument("--alpha", choices=("mask", "mask_sample"), default="mask")
    p.add_argument("--white_scale", type=float, default=0.15,
                   help="--alpha mask_sample: darkness below white at which the sample counts as opaque")
    p.add_argument("--unpremultiply_white", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--overwrite", action="store_true", help="sample again even if <out_dir>/ilvr/run.json exists")
    args = p.parse_args(argv)
    args.ilvr_extra = extra
    args.ilvr_root = os.path.abspath(args.ilvr_root)
    args.cfg = os.path.abspath(args.cfg or os.path.join(args.ilvr_root, "ddpm", "train.cfg"))
    args.color_stats = os.path.abspath(args.color_stats or
                                       os.path.join(args.ilvr_root, "lists", "color_stats_masked.json"))
    for k in ("masked", "mask", "parts_jsonl", "model_path_l", "model_path_r", "model_path"):
        if getattr(args, k):
            setattr(args, k, os.path.abspath(getattr(args, k)))
    return args


if __name__ == "__main__":
    main()
