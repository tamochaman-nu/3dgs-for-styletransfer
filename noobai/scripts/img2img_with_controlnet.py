"""img2img + ControlNet(lineart) をディレクトリ内の画像にまとめてかける。

例: python scripts/img2img_with_controlnet.py --input input/renders --output output/i2i_cn \
        --strength 0.5 0.7 0.9 --cn-scale 0.3 0.6 0.9
出力: <output>/s0.7_c0.6/<元のファイル名>
"""
import common  # 警告フィルタを先に設定するため最初に import する

from pathlib import Path

from PIL import Image


def main():
    p = common.base_parser(__doc__.splitlines()[0], strength=0.7)
    p.add_argument("--cn-scale", type=float, nargs="+", default=[0.6],
                   help="線画にどれだけ従わせるか。複数指定するとすべて試す")
    p.add_argument("--cn-end", type=float, default=0.8, help="ControlNet を効かせる工程の割合（終盤は形の自由度を残す）")
    p.add_argument("--save-lineart", action="store_true", help="抽出した線画を <output>/lineart に保存する")
    args = p.parse_args()

    combos = {f"s{s:g}_c{c:g}": dict(strength=s, cn_scale=c)
              for s in args.strength for c in args.cn_scale}
    jobs = common.plan(common.list_images(args.input), args.output, combos, args.overwrite)
    if not jobs:
        return

    pipe, lineart = common.load_controlnet_img2img()
    prompt = common.POS + args.prompt
    la_dir = Path(args.output) / "lineart"

    def prepare(src, path):
        # 線画は画像ごとに 1 回だけ抽出し、全条件で使い回す
        ctrl = lineart(src, coarse=False, detect_resolution=1024, image_resolution=min(src.size))
        ctrl = ctrl.resize(src.size, Image.LANCZOS)
        if args.save_lineart:
            la_dir.mkdir(parents=True, exist_ok=True)
            ctrl.save(la_dir / path.name)
        return {"ctrl": ctrl}

    def generate(src, ctrl, strength, cn_scale):
        return pipe(prompt=prompt, negative_prompt=common.NEG,
                    image=src, control_image=ctrl,
                    strength=strength, controlnet_conditioning_scale=cn_scale,
                    control_guidance_end=args.cn_end,
                    guidance_scale=args.cfg, num_inference_steps=args.steps,
                    width=src.width, height=src.height,
                    generator=common.generator(args.seed)).images[0]

    common.run(jobs, args.output, combos, generate, prepare)


if __name__ == "__main__":
    main()