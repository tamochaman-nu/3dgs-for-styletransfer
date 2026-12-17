"""3DGS（style_transfer.py）とのファイル受け渡し。torch や diffusers に依存しない部分だけを置く。

受け取るもの（style_transfer.py --stop_after_render が <run>/ に書く）:
  renders/<image_name>.png        レンダリング画像
  renders_alpha/<image_name>.png  累積不透明度（8bit グレースケール）
  renders/face_boxes.json         顔クロップ（スキーマ face_boxes/v1）
返すもの（<run>/<out-subdir>/<cond>/）:
  <image_name>.png                変換画像（レンダリング画像と同じサイズ）
  params.json                     変換条件の記録（スキーマ noobai_stylize/v1）
  style_config.yml                style_transfer.py の焼き込み（method: external）用の設定

座標の規約は 3DGS 側（style_pipeline/face_crop.py）と同じ: x は右、y は下、範囲は半開区間
[x0, y0, x1, y1]、square は [左上 x, 左上 y, 一辺]（画像からはみ出してよい）。
clip の検証規則も face_crop.validate_face_boxes と同じにしている（別環境なので import できない）。
"""
import datetime
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

FACE_BOXES_SCHEMA = "face_boxes/v1"
PARAMS_SCHEMA = "noobai_stylize/v1"


def clip_square(square, w, h):
    """square と w x h の画像の重なり（半開区間）。3DGS 側の face_crop.clip_square と同じ式。"""
    cx0, cy0, side = square
    return max(cx0, 0), max(cy0, 0), min(cx0 + side, w), min(cy0 + side, h)


def load_face_boxes(run_dir):
    """<run>/renders/face_boxes.json を読み、整合性を確認する。問題があれば ValueError。"""
    run_dir = Path(run_dir)
    path = run_dir / "renders" / "face_boxes.json"
    if not path.exists():
        raise ValueError(f"{path} がありません（style_transfer.py --stop_after_render を先に実行してください）")
    data = json.loads(path.read_text())
    validate_face_boxes(data, run_dir)
    return data, path


def validate_face_boxes(data, run_dir):
    if data.get("schema") != FACE_BOXES_SCHEMA:
        raise ValueError(f"face_boxes: スキーマが {data.get('schema')!r} です（{FACE_BOXES_SCHEMA!r} のみ読めます）")
    views, skipped = data["views"], data["skipped"]
    both = set(views) & set(skipped)
    if both:
        raise ValueError(f"face_boxes: views と skipped の両方にある視点: {sorted(both)}")
    for name, v in views.items():
        w, h = v["image_size"]
        expected = list(clip_square(v["square"], w, h))
        if list(v["clip"]) != expected:
            raise ValueError(f"face_boxes: {name}: clip {v['clip']} が square {v['square']} から求めた {expected} と違います")
    render_dir = Path(run_dir) / data["render_dir"]
    renders = {p.name[:-len(".png")] for p in render_dir.glob("*.png")}
    listed = set(views) | set(skipped)
    if renders != listed:
        raise ValueError(f"face_boxes: views/skipped がレンダリング画像と一致しません"
                         f"（未記載: {sorted(renders - listed)}、画像なし: {sorted(listed - renders)}）")


def load_view(run_dir, data, name):
    """(render RGB uint8 (H, W, 3), alpha uint8 (H, W))。サイズが face_boxes と違えば ValueError。"""
    v = data["views"][name]
    render = np.asarray(Image.open(Path(run_dir) / data["render_dir"] / v["file"]).convert("RGB"))
    alpha = np.asarray(Image.open(Path(run_dir) / data["alpha_dir"] / v["file"]).convert("L"))
    w, h = v["image_size"]
    if render.shape[:2] != (h, w) or alpha.shape != (h, w):
        raise ValueError(f"{name}: 画像のサイズ {render.shape[1]}x{render.shape[0]}（alpha "
                         f"{alpha.shape[1]}x{alpha.shape[0]}）が face_boxes の {w}x{h} と違います")
    return render, alpha


def crop_square(image, square, fill):
    """image (H, W[, C]) から square を切り出す。画像の外は fill で埋める。"""
    cx0, cy0, side = square
    h, w = image.shape[:2]
    x0, y0, x1, y1 = clip_square(square, w, h)
    out = np.empty((side, side) + image.shape[2:], dtype=image.dtype)
    out[...] = fill
    out[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = image[y0:y1, x0:x1]
    return out


def paste_back(render, crop, square):
    """crop（side x side）の clip 範囲を render のコピーに貼り戻す。clip の外はレンダリング画像のまま。"""
    cx0, cy0, side = square
    h, w = render.shape[:2]
    x0, y0, x1, y1 = clip_square(square, w, h)
    out = render.copy()
    out[y0:y1, x0:x1] = crop[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0]
    return out


def silhouette_mask(alpha, threshold, dilate_px, feather_sigma):
    """alpha（uint8 または [0, 1]）>= threshold を dilate_px 膨張し、feather_sigma でぼかした [0, 1] のマスク。
    export_colmap_face.face_mask と同じ処理（正方形の膨張、端は複製でのぼかし）。"""
    a = alpha.astype(np.float32) / (255.0 if alpha.dtype == np.uint8 else 1.0)
    m = (a >= threshold).astype(np.float32)
    if dilate_px > 0:
        m = ndimage.maximum_filter(m, size=2 * dilate_px + 1, mode="constant", cval=0.0)
    if feather_sigma > 0:
        m = ndimage.gaussian_filter(m, feather_sigma, mode="nearest", truncate=np.ceil(3 * feather_sigma) / feather_sigma)
    return np.clip(m, 0.0, 1.0)


def composite(image, mask, bg_color):
    """mask * image + (1 - mask) * bg_color（uint8 RGB）。"""
    m = mask[..., None]
    out = m * image.astype(np.float32) + (1.0 - m) * np.asarray(bg_color, dtype=np.float32)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_style_config(cond_dir, face_boxes_path, data):
    """Stage C（style_transfer.py --style_config <cond_dir>/style_config.yml）用の設定。
    パスはこの yml の場所からの相対パスにする（2 つのコンテナでラン用ディレクトリの絶対パスが違うため）。"""
    rel = os.path.relpath(face_boxes_path, cond_dir)
    text = f"""# 自動生成: scripts/stylize_3dgs.py（手で編集しない）
method: external

face_crop:                        # Stage A の設定の写し。face_boxes.json と一致しなければエラー
  scale: {data["crop_scale"]}
  source: {data["box_source"]}

external:
  stylized_dir: .                 # この yml があるディレクトリからの相対パス
  face_boxes: {rel}
  expected_schema: {FACE_BOXES_SCHEMA}
  verify_renders: true            # 焼き込み時に再レンダリングした画像が renders/ と一致するか確認する
  render_tolerance: 1             # 許容する最大の画素差（8bit の値）
"""
    (Path(cond_dir) / "style_config.yml").write_text(text)
