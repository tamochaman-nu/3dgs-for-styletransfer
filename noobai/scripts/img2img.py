"""img2img（SDEdit）をディレクトリ内の画像にまとめてかける。

例: python scripts/img2img.py --input input/renders --output output/i2i --strength 0.3 0.5 0.7
出力: <output>/s0.5/<元のファイル名>
"""
import common  # 警告フィルタを先に設定するため最初に import する



def main():
    args = common.base_parser(__doc__.splitlines()[0], strength=0.5).parse_args()
    combos = {f"s{s:g}": dict(strength=s) for s in args.strength}
    jobs = common.plan(common.list_images(args.input), args.output, combos, args.overwrite)
    if not jobs:
        return

    pipe = common.load_img2img()
    prompt = common.POS + args.prompt

    def generate(src, strength):
        return pipe(prompt=prompt, negative_prompt=common.NEG, image=src,
                    strength=strength, guidance_scale=args.cfg, num_inference_steps=args.steps,
                    generator=common.generator(args.seed)).images[0]

    common.run(jobs, args.output, combos, generate)


if __name__ == "__main__":
    main()