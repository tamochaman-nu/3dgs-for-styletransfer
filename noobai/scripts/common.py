"""img2img 系スクリプトの共通部分（モデル設定・引数・入出力・バッチ実行）。"""
import warnings
# ライブラリ内部で出る無害な警告だけを、メッセージ指定で非表示にする（controlnet_aux の import より前に必要）
for pat in [r"`torch\.jit\.script` is deprecated", r"The module 'mediapipe' is not installed",
            r"Importing from timm\.", r"Overwriting tiny_vit", r"The `local_dir_use_symlinks`"]:
    warnings.filterwarnings("ignore", message=pat)

import argparse
import math
import os
import time
from pathlib import Path

import torch
from PIL import Image
from diffusers import EulerAncestralDiscreteScheduler

MODEL = "Laxhar/noobai-XL-1.1"
CONTROLNET = "Eugeoter/noob-sdxl-controlnet-lineart_realistic"
# 深度（MiDaS 形式: 近いほど白）。propagate_3dgs.py --control depth で 3DGS の深度を渡す
DEPTH_CONTROLNET = "Eugeoter/noob-sdxl-controlnet-depth_midas-v1-1"
# propagate_3dgs.py --landmarks: 3D の顔の特徴点を投影して描いた線（眉・目・鼻・口）を渡す
LANDMARK_CONTROLNET = "Eugeoter/noob-sdxl-controlnet-lineart_anime"
# propagate_3dgs.py --tile-scale: 3DGS のレンダリング画像（つやを除いてぼかしたもの）で大まかな色と配置を渡す
TILE_CONTROLNET = "Eugeoter/noob-sdxl-controlnet-tile"
ANNOTATORS = "lllyasviel/Annotators"   # LineartDetector の重み（sk_model.pth）
# IP-Adapter（参照画像の見た目に寄せる）。どちらも ViT-H の画像エンコーダー（IP_IMAGE_ENCODER）を使う。
#   noob:      NoobAI 1.1 で追加学習したもの（ip-adapter_sdxl から animagineXL3.1 → NoobAI 1.1）
#   sdxl-plus: SDXL base 用の plus 版。NoobAI では画像が崩れる（色があせてにじむ）ので比較用
IP_ADAPTERS = {
    "noob": {"repo": "kataragi/Noob_ipadapter", "subfolder": "", "weight_name": "ip_adapter_Noobtest_800000.bin"},
    "sdxl-plus": {"repo": "h94/IP-Adapter", "subfolder": "sdxl_models",
                  "weight_name": "ip-adapter-plus_sdxl_vit-h.safetensors"},
}
IP_IMAGE_ENCODER = {"repo": "h94/IP-Adapter", "subfolder": "models/image_encoder"}
POS = "masterpiece, best quality, newest, absurdres, highres, safe, "
NEG = ("nsfw, worst quality, old, early, low quality, lowres, signature, username, logo, "
       "bad hands, mutated hands, mammal, anthro, furry, ambiguous form, feral, semi-anthro")
# 横顔のフレームもあるので "looking at viewer" は入れない
DEFAULT_PROMPT = "1boy, solo, portrait, face, simple background, white background"

# SDXL の学習解像度（約 1MP）。入力の縦横比に最も近いものを選ぶ
BUCKETS = [(1024, 1024), (896, 1152), (832, 1216), (768, 1344), (640, 1536),
           (1152, 896), (1216, 832), (1344, 768), (1536, 640)]
EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def base_parser(description, strength):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--input", required=True, help="入力ディレクトリ（画像 1 枚のパスも可）")
    p.add_argument("--output", required=True, help="出力ディレクトリ")
    add_generation_args(p, strength)
    return p


def add_generation_args(p, strength):
    """生成パラメータの引数（base_parser と stylize_3dgs.py で共通）。"""
    p.add_argument("--strength", type=float, nargs="+", default=[strength],
                   help="元画像をどれだけ作り直すか。複数指定するとすべて試す（例: --strength 0.5 0.7）")
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--cfg", type=float, default=5.5)
    p.add_argument("--seed", type=int, default=0, help="全画像で同じシードを使い、ばらつきを抑える")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="品質タグ（POS）の後ろに付けるプロンプト")
    p.add_argument("--overwrite", action="store_true", help="既に出力がある画像も作り直す")


def list_images(path):
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise SystemExit(f"入力が見つかりません: {path}")
    files = sorted(f for f in path.iterdir() if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"{path} に画像がありません")
    return files


def pick_size(w, h):
    return min(BUCKETS, key=lambda b: abs(math.log((b[0] / b[1]) / (w / h))))


def load_image(path):
    """(元画像, 生成サイズにリサイズした画像) を返す。"""
    orig = Image.open(path).convert("RGB")
    return orig, orig.resize(pick_size(*orig.size), Image.LANCZOS)


def setup_pipe(pipe):
    pipe.vae.register_to_config(force_upcast=False)   # bf16 なので float32 への切り替えは不要
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.vae.enable_tiling()                          # デコード時のメモリのピークを下げる
    pipe.set_progress_bar_config(disable=True)        # 1 枚ごとのバーは出さず、全体の進捗を表示する
    return pipe


def load_img2img():
    """ControlNet なしの SDXL img2img パイプラインを読み込む。"""
    from diffusers import StableDiffusionXLImg2ImgPipeline

    return setup_pipe(StableDiffusionXLImg2ImgPipeline.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda"))


def load_controlnet_img2img():
    """(SDXL ControlNet img2img パイプライン, 線画抽出器) を読み込む。"""
    from diffusers import ControlNetModel, StableDiffusionXLControlNetImg2ImgPipeline
    from controlnet_aux import LineartDetector

    cn = ControlNetModel.from_pretrained(CONTROLNET, variant="fp16", dtype=torch.bfloat16)
    pipe = setup_pipe(StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
        MODEL, controlnet=cn, dtype=torch.bfloat16).to("cuda"))
    lineart = LineartDetector.from_pretrained(ANNOTATORS).to("cuda")
    return pipe, lineart


def add_ip_adapter(pipe, name, scale):
    """pipe に IP-Adapter（IP_ADAPTERS[name]）と ViT-H の画像エンコーダーを読み込み、効き具合を scale にする。
    画像エンコーダーは IP-Adapter と別のリポジトリにあるので、自分で読み込んでから渡す。"""
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    pipe.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        IP_IMAGE_ENCODER["repo"], subfolder=IP_IMAGE_ENCODER["subfolder"], dtype=torch.bfloat16).to("cuda")
    if pipe.feature_extractor is None:
        pipe.feature_extractor = CLIPImageProcessor()
    a = IP_ADAPTERS[name]
    pipe.load_ip_adapter(a["repo"], subfolder=a["subfolder"], weight_name=a["weight_name"], image_encoder_folder=None)
    pipe.set_ip_adapter_scale(scale)
    return pipe


def model_revision(repo_id):
    """HF キャッシュの refs/main が指す snapshot のハッシュ（キャッシュになければ None）。"""
    ref = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / \
        f"models--{repo_id.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def generator(seed):
    return torch.Generator("cuda").manual_seed(seed)


def _chunk_texts(tokenizer, text, size=75):
    """text をカンマ区切りの語のまま、CLIP の 1 回分（75 トークン）に収まるまとまりの文字列に分ける
    （トークン列を文字列に戻すと '3d' が '3 d' になるなどトークンが変わるので、元の文字列を使う）。
    1 語で 75 トークンを超えるものは、そのまとまりの中で切り捨てられる。"""
    count = lambda s: len(tokenizer(s, add_special_tokens=False).input_ids)  # noqa: E731
    if count(text) <= size:
        return [text]
    chunks, cur = [], ""
    for term in (t.strip() for t in text.split(",")):
        if not term:
            continue
        cand = f"{cur}, {term}" if cur else term
        if cur and count(cand) > size:
            chunks.append(cur)
            cand = term
        cur = cand
    return chunks + ([cur] if cur else [])


@torch.no_grad()
def encode_prompt_long(pipe, prompt, negative):
    """SDXL のプロンプトを 77 トークンを超えても切り捨てずにエンコードする（A1111 / ComfyUI と同じ方式）。
    75 トークンずつに分けて 2 つのテキストエンコーダーにそれぞれ通し、系列方向につなげる。
    pooled は最初のまとまりのもの。肯定と否定のまとまりの数は空文字列で揃える。
    -> pipe(...) に渡す prompt_embeds / negative_prompt_embeds / *pooled_prompt_embeds の dict。
    75 トークン以内なら diffusers の通常のエンコードと同じ結果になる。"""
    pos, neg = _chunk_texts(pipe.tokenizer, prompt), _chunk_texts(pipe.tokenizer, negative)
    n = max(len(pos), len(neg))
    pos, neg = pos + [""] * (n - len(pos)), neg + [""] * (n - len(neg))

    def encode(chunks):
        embeds, pooled = [], None
        for text in chunks:
            hidden = []
            for tok, enc in ((pipe.tokenizer, pipe.text_encoder), (pipe.tokenizer_2, pipe.text_encoder_2)):
                ids = tok(text, padding="max_length", max_length=tok.model_max_length, truncation=True,
                          return_tensors="pt").input_ids.to(enc.device)
                out = enc(ids, output_hidden_states=True)
                hidden.append(out.hidden_states[-2])
                if enc is pipe.text_encoder_2 and pooled is None:
                    pooled = out[0]
            embeds.append(torch.cat(hidden, dim=-1))
        return torch.cat(embeds, dim=1).to(pipe.unet.dtype), pooled.to(pipe.unet.dtype)

    pe, pp = encode(pos)
    ne, npool = encode(neg)
    return dict(prompt_embeds=pe, pooled_prompt_embeds=pp, negative_prompt_embeds=ne,
                negative_pooled_prompt_embeds=npool)


def plan(files, out_root, combos, overwrite):
    """未処理の (画像, 条件名) を {画像: [条件名, ...]} で返す。combos は {サブフォルダ名: パラメータ}。"""
    out_root = Path(out_root)
    jobs = {}
    for f in files:
        todo = [n for n in combos if overwrite or not (out_root / n / f.name).exists()]
        if todo:
            jobs[f] = todo
    total, n_jobs = len(files) * len(combos), sum(map(len, jobs.values()))
    print(f"{len(files)} 枚 × {len(combos)} 条件 = {total} 件中 {n_jobs} 件を処理（スキップ {total - n_jobs} 件）", flush=True)
    return jobs


def run(jobs, out_root, combos, generate, prepare=None):
    """jobs を順に処理する。prepare(src, path) は画像ごとに 1 回だけ呼ばれ、戻り値の dict が generate に渡る。"""
    out_root = Path(out_root)
    for n in combos:
        (out_root / n).mkdir(parents=True, exist_ok=True)
    n_jobs = sum(map(len, jobs.values()))
    t0, done = time.time(), 0
    for f, names in jobs.items():
        orig, src = load_image(f)
        extra = prepare(src, f) if prepare else {}
        for n in names:
            out = generate(src, **extra, **combos[n])
            # 元のサイズに戻して元と同じファイル名で保存（3DGS 側のカメラと画素位置を合わせるため）
            out.resize(orig.size, Image.LANCZOS).save(out_root / n / f.name)
            done += 1
            el = time.time() - t0
            print(f"[{done}/{n_jobs}] {n}/{f.name}  ({el / done:.1f}s/枚, 残り約 {el / done * (n_jobs - done) / 60:.1f} 分)", flush=True)
    print(f"完了: {out_root}")