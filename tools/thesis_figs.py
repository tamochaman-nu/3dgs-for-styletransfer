"""修論の図を sample04-prop の出力から作る（見出しは日本語）。numpy, OpenCV, Pillow だけを使う。

  python3 tools/thesis_figs.py all            # 作れる図をすべて作る
  python3 tools/thesis_figs.py seeds cn_combo # 指定した図だけ
出力: output/sample04-prop/review/thesis/figs/<名前>.jpg

素材:
  noobai/<条件>/           伝播の教師画像（v2_*、比較実験 abl_*）
  bakes/<条件>/final_renders/  焼きこみ後のレンダリング
  review/thesis/single/    noobai/scripts/ablation_single.py（1 視点の変換の比較）
  review/thesis/warp/      noobai/scripts/thesis_warp_figs.py（射影の解析）
  review/thesis/steps/     1 視点の伝播の途中結果のパネル
  review/thesis/plots/     noobai/scripts/thesis_plots.py のグラフ
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "output" / os.environ.get("THESIS_RUN", "sample04-prop")   # 対象の被験者（ラン）
TH = RUN / "review" / "thesis"
OUT = TH / "figs"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FB = json.loads((RUN / "renders" / "face_boxes.json").read_text())["views"]
GEO = json.loads((RUN / "renders_depth" / "cameras.json").read_text())["views"]
LM3D = {int(k): np.asarray(v) for k, v in
        json.loads((RUN / "face_landmarks" / "landmarks3d.json").read_text())["points"].items()}
# 被験者ごとの設定（review/thesis/subject.json）。map は sample04 で選んだ視点名 -> この被験者で同じ向きの視点名。
SUBJ = json.loads((TH / "subject.json").read_text()) if (TH / "subject.json").exists() else {}
MAP = SUBJ.get("map", {})


def M(view):
    return MAP.get(view, view)


SEED = SUBJ.get("seed", "Cam3_frame_00016.jpg")
V2 = json.loads((RUN / "noobai" / "v2_orig_s0" / "params.json").read_text())["views"] if (RUN / "noobai" / "v2_orig_s0" / "params.json").exists() else {}


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size, index=0)


def jp(view):
    """'Cam3_frame_00016.jpg' -> '第3カメラ #16'"""
    cam, _, num = view[:-4].split("_")
    return f"第{cam[3:]}カメラ #{int(num)}"


def ang(view):
    return V2[view]["angle_from_seed"]


# ------------------------------------------------------------------ 画像の読み込み
def crop_full(img, view, size=512, fill=255):
    """全体画像（H, W[, 3]）から view の顔の切り出し範囲を取り、size に縮める。"""
    x0, y0, side = FB[view]["square"]
    a = np.asarray(img)
    h, w = a.shape[:2]
    out = np.full((side, side) + a.shape[2:], fill, a.dtype)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    out[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = a[cy0:cy1, cx0:cx1]
    return Image.fromarray(out).resize((size, size), Image.LANCZOS)


def render(view, size=512):
    return crop_full(Image.open(RUN / "renders" / FB[view]["file"]).convert("RGB"), view, size)


def target(cond, view, size=512):
    return crop_full(Image.open(RUN / "noobai" / cond / FB[view]["file"]).convert("RGB"), view, size)


def baked(cond, view, size=512):
    return crop_full(Image.open(RUN / "bakes" / cond / "final_renders" / FB[view]["file"]).convert("RGB"), view, size)


def alpha(view):
    return np.asarray(Image.open(RUN / "renders_alpha" / FB[view]["file"]).convert("L"))


def single(view, key, raw=False):
    d = TH / "single" / view.replace(".jpg", "")
    return Image.open((d / "raw" if raw else d) / f"{key}.png").convert("RGB")


def control(view, name):
    return Image.open(TH / "single" / view.replace(".jpg", "") / "controls" / f"{name}.png").convert("RGB")


def project(view, size):
    """3D の特徴点を view の切り出し範囲（size x size）へ投影 -> {番号: (x, y)}。"""
    g = GEO[view]
    R, t = np.asarray(g["R"]), np.asarray(g["t"])
    x0, y0, side = FB[view]["square"]
    out = {}
    for k, X in LM3D.items():
        x = R @ X + t
        out[k] = ((g["fx"] * x[0] / x[2] + g["cx"] - x0) * size / side, (g["fy"] * x[1] / x[2] + g["cy"] - y0) * size / side)
    return out


# ------------------------------------------------------------------ 並べる
def grid(cells, labels=None, col_labels=None, row_labels=None, cell=300, gap=10, fsize=24, row_w=None,
         label_lines=None, top_h=None):
    """cells: 行のリスト（各要素は PIL 画像か None）。labels: 各画像の下の見出し（cells と同じ形、None 可）。
    col_labels: 上の見出し（列ごと）。row_labels: 左の見出し（行ごと、改行可）。"""
    nr, nc = len(cells), max(len(r) for r in cells)
    f = font(fsize)
    lines = label_lines or (max((len(l.split("\n")) for r in labels for l in r if l), default=0) if labels else 0)
    lh = lines * (fsize + 8) + (8 if lines else 0)
    th = top_h if top_h is not None else ((max(len(c.split("\n")) for c in col_labels) * (fsize + 8) + 8) if col_labels else 0)
    rw = row_w if row_w is not None else (int(max(max(f.getlength(s) for s in r.split("\n")) for r in row_labels)) + 24
                                          if row_labels else 0)
    W = rw + nc * cell + (nc - 1) * gap
    H = th + nr * (cell + lh) + (nr - 1) * gap
    out = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(out)

    def text_c(cx, y, s):
        for k, line in enumerate(s.split("\n")):
            d.text((cx - f.getlength(line) / 2, y + k * (fsize + 8)), line, fill="black", font=f)

    if col_labels:
        for j, s in enumerate(col_labels):
            n = len(s.split("\n"))
            text_c(rw + j * (cell + gap) + cell / 2, th - n * (fsize + 8) - 4, s)
    for i, r in enumerate(cells):
        y = th + i * (cell + lh + gap)
        if row_labels:
            ls = row_labels[i].split("\n")
            y0 = y + cell / 2 - len(ls) * (fsize + 8) / 2
            for k, line in enumerate(ls):
                d.text((rw - 14 - f.getlength(line), y0 + k * (fsize + 8)), line, fill="black", font=f)
        for j, im in enumerate(r):
            x = rw + j * (cell + gap)
            if im is not None:
                out.paste(im.resize((cell, cell), Image.LANCZOS) if im.size != (cell, cell) else im, (x, y))
                d.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(200, 200, 200), width=1)
            if labels and labels[i][j]:
                text_c(x + cell / 2, y + cell + 6, labels[i][j])
    return out


def save(img, name):
    OUT.mkdir(parents=True, exist_ok=True)
    img.save(OUT / f"{name}.jpg", quality=92)
    print("wrote", OUT / f"{name}.jpg", img.size)


def contour(img, view, color=(0, 200, 0), width=3):
    """img（view の切り出し範囲）にシルエット（不透明度 0.5）の輪郭を描く。"""
    a = np.asarray(crop_full(alpha(view), view, img.size[0], 0))
    cs, _ = cv2.findContours((a >= 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.asarray(img).copy()
    cv2.drawContours(out, cs, -1, color, width)
    return Image.fromarray(out)


def depth_vis(view, size=512):
    z = np.load(RUN / "renders_depth" / GEO[view]["file"])
    m = (z > 0) & (alpha(view) >= 128)
    inv = np.where(z > 0, 1 / np.maximum(z, 1e-6), 0)
    lo, hi = np.percentile(inv[m], 1), np.percentile(inv[m], 99)
    v = np.clip((inv - lo) / (hi - lo), 0, 1)
    c = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].copy()
    c[~m] = 255
    return crop_full(c, view, size)


# ------------------------------------------------------------------ 3 章: 1 視点の変換
VIEWS3 = [M("Cam3_frame_00016.jpg"), M("Cam1_frame_00019.jpg"), M("Cam3_frame_00024.jpg")]


def view_label(v):
    return f"{jp(v)}\n（{ang(v):.0f}°）" if v != SEED else f"{jp(v)}\n（シード視点）"


def fig_seeds():
    rows, labs = [], []
    for p, name in (("orig", "標準"), ("anime", "アニメ塗り")):
        rows.append([render(SEED) if p == "orig" else None] + [target(f"v2_{p}_s{k}", SEED) for k in range(5)])
        labs.append(["入力" if p == "orig" else ""] + [f"乱数のシード{k}" for k in range(5)])
    save(grid(rows, labs, row_labels=["標準の\nプロンプト", "アニメ塗りの\nプロンプト"], cell=300), "seeds")


def fig_controls():
    rows, labs = [], None
    names = [("render", "(a) レンダリング画像"), ("depth_b0", "(b) 深度\n（ぼかしなし）"), ("depth_b16", "(c) 深度\n（σ=16）"),
             ("landmarks", "(d) 特徴点の線画\n（アニメ調）"), ("landmarks_full", "(e) 特徴点の線画\n（写実的な輪郭）"),
             ("tile", "(f) タイルの入力")]
    for v in VIEWS3:
        rows.append([control(v, n) for n, _ in names])
    labs = [[""] * len(names) for _ in VIEWS3]
    labs[-1] = [s for _, s in names]
    save(grid(rows, labs, row_labels=[view_label(v) for v in VIEWS3], cell=260), "controls")


CN_COLS = [("none", "(b) 条件なし"), ("depth", "(c) 深度"), ("lm", "(d) 線画"), ("tile", "(e) タイル"),
           ("depth_lm", "(f) 深度\n＋線画"), ("depth_tile", "(g) 深度\n＋タイル"), ("full_nosq", "(h) 3つすべて"),
           ("full", "(i) 3つすべて\n＋口の補正")]


def fig_cn_combo():
    rows = [[render(v)] + [single(v, f"{k}_s0") for k, _ in CN_COLS] for v in VIEWS3]
    labs = [[""] * (len(CN_COLS) + 1) for _ in VIEWS3]
    labs[-1] = ["(a) 入力"] + [s for _, s in CN_COLS]
    save(grid(rows, labs, row_labels=[view_label(v) for v in VIEWS3], cell=220, fsize=22), "cn_combo")
    rows = [[render(SEED) if s == 0 else None] + [single(SEED, f"{k}_s{s}") for k, _ in CN_COLS] for s in range(3)]
    labs = [[""] * (len(CN_COLS) + 1) for _ in range(3)]
    labs[-1] = ["(a) 入力"] + [s for _, s in CN_COLS]
    save(grid(rows, labs, row_labels=[f"乱数の\nシード{s}" for s in range(3)], cell=220, fsize=22), "cn_combo_seeds")


def fig_strength():
    v = SEED
    r1 = [render(v)] + [single(v, k) for k in ("nocn_s0.4_s0", "nocn_s0.6_s0", "nocn_s0.8_s0", "none_s0")]
    r2 = [None, None] + [single(v, k) for k in ("s0.6_s0", "s0.8_s0", "full_nosq_s0")]
    labs = [["入力", "強度0.4", "強度0.6", "強度0.8", "強度1.0"], ["", "", "強度0.6", "強度0.8", "強度1.0"]]
    save(grid([r1, r2], labs, row_labels=["ControlNet\nなし", "3つの条件\nあり"], cell=280), "strength")


def fig_depth():
    v = SEED
    rows = [[control(v, "depth_b0"), control(v, "depth_b16"), control(v, "depth_b32")],
            [single(v, "depth_b0_s0"), single(v, "depth_s0"), None],
            [None, single(v, "full_nosq_s0"), single(v, "depth_b32_s0")]]
    labs = [["σ=0（ぼかしなし）", "σ=16（本研究）", "σ=32"], ["", "", ""], ["", "", ""]]
    save(grid(rows, labs, row_labels=["深度の入力", "深度のみ", "3つの条件"], cell=300), "depth_blur")


def fig_landmarks():
    v = SEED
    rows = [[control(v, "landmarks"), single(v, "depth_tile_s0"), single(v, "full_nosq_s0"), single(v, "lm0.8_s0"),
             single(v, "lm1.2_s0")],
            [control(v, "landmarks_full"), single(v, "lm_end1_s0"), single(v, "lmfull_s0"), None, None]]
    labs = [["(a) 線画（アニメ調）", "(b) 強さ0", "(c) 強さ0.4（本研究）", "(d) 強さ0.8", "(e) 強さ1.2"],
            ["(f) 線画（写実的な輪郭）", "(g) 強さ0.4，\n生成の終わりまで", "(h) 写実的な輪郭の線画，\n強さ0.4", "", ""]]
    save(grid(rows, labs, cell=280, fsize=22), "landmarks")


def fig_tile():
    v = SEED
    rows = [[control(v, "tile"), single(v, "depth_lm_s0"), single(v, "full_nosq_s0"), single(v, "tile0.5_s0"),
             single(v, "tile1.0_s0")]]
    labs = [["(a) タイルの入力", "(b) 強さ0", "(c) 強さ0.2（本研究）", "(d) 強さ0.5", "(e) 強さ1.0"]]
    save(grid(rows, labs, cell=290), "tile")


def fig_squash():
    v = SEED
    S = 1024
    pts = project(v, S)
    y_mouth = float(np.mean([pts[k][1] for k in range(48, 68)]))
    y_eye = float(np.mean([pts[k][1] for k in range(36, 48)]))
    m = json.loads((TH / "single" / "metrics.json").read_text())[v]
    ref = m["ref"]["mouth_ref"]
    cells, labs = [], []
    for key, s in (("full_nosq", 1.0), ("sq0.9", 0.9), ("full", 0.8), ("sq0.7", 0.7)):
        im = single(v, f"{key}_s0").copy()
        d = ImageDraw.Draw(im)
        for yy, c in ((y_eye, (40, 120, 255)), (y_mouth, (255, 40, 40))):
            for x in range(0, S, 24):
                d.line([(x, yy), (x + 12, yy)], fill=c, width=4)
        cells.append(im.crop((192, 128, 832, 896)))
        hs = [m["runs"].get(f"{key}_s{k}", {}).get("mouth") for k in range(3)]
        hs = [h for h in hs if h is not None]
        labs.append(f"倍率{s:g}\n口の高さ {np.mean(hs):.2f}（本来 {ref:.2f}）" if hs else f"倍率{s:g}")
    cells = [c.resize((300, 360), Image.LANCZOS) for c in cells]
    # 縦長のセル
    W = 4 * 300 + 3 * 10
    out = Image.new("RGB", (W, 360 + 70), "white")
    d = ImageDraw.Draw(out)
    f = font(22)
    for j, (c, l) in enumerate(zip(cells, labs)):
        out.paste(c, (j * 310, 0))
        for k, line in enumerate(l.split("\n")):
            d.text((j * 310 + 150 - f.getlength(line) / 2, 366 + k * 30), line, fill="black", font=f)
    save(out, "squash")


def fig_silhouette():
    v = SEED
    rows = [[contour(render(v, 512), v), contour(single(v, "none_s0", raw=True).resize((512, 512)), v),
             single(v, "none_s0").resize((512, 512)), contour(single(v, "full_s0", raw=True).resize((512, 512)), v),
             single(v, "full_s0").resize((512, 512))]]
    labs = [["(a) 入力とシルエット", "(b) 条件なし\n（切り抜く前）", "(c) 条件なし\n（切り抜いた後）",
             "(d) 3つの条件＋口の補正\n（切り抜く前）", "(e) 3つの条件＋口の補正\n（切り抜いた後）"]]
    save(grid(rows, labs, cell=290, fsize=22), "silhouette")


def single_table():
    """1 視点の比較の指標（3 視点 × 乱数のシード 3 の平均）を表示する（論文の表の元）。"""
    m = json.loads((TH / "single" / "metrics.json").read_text())
    rows = {}
    for v, r in m.items():
        for k, x in r["runs"].items():
            rows.setdefault(k.rsplit("_s", 1)[0], {}).setdefault(v, []).append(x)
    out = {}
    for name, per in rows.items():
        e = {}
        for v, xs in per.items():
            det = [x["lm_err"] for x in xs if x["lm_err"] is not None]
            e[v] = {"lm_err": float(np.mean(det)) if det else None, "detected": f"{len(det)}/{len(xs)}",
                    "mouth": float(np.mean([x["mouth"] for x in xs if x["mouth"] is not None])) if any(
                        x["mouth"] is not None for x in xs) else None,
                    "dE": float(np.mean([x["dE"] for x in xs])), "sharp": float(np.mean([x["sharp"] for x in xs])),
                    "sil_iou": float(np.mean([x["sil_iou"] for x in xs]))}
        out[name] = e
    (TH / "single_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for name, e in out.items():
        print(f"{name:12s}", " | ".join(
            f"{v[:16]} lm {x['lm_err'] if x['lm_err'] is None else round(x['lm_err'], 3)} ({x['detected']}) "
            f"mouth {x['mouth'] if x['mouth'] is None else round(x['mouth'], 2)} dE {x['dE']:.1f} "
            f"sh {x['sharp']:.0f} iou {x['sil_iou']:.3f}" for v, x in e.items()))


# ------------------------------------------------------------------ 3 章: 伝播
def steps_panel(view, key):
    return Image.open(TH / "steps" / view.replace(".jpg", "") / f"{key}.png").convert("RGB")


def fig_prop_steps():
    v = M("Cam4_frame_00028.jpg")
    rows = [[Image.open(TH / "steps" / "seed_render.png"), Image.open(TH / "steps" / "seed_final.png"),
             steps_panel(v, "render"), steps_panel(v, "warp")],
            [steps_panel(v, "srcmap"), steps_panel(v, "mask"), steps_panel(v, "before"), steps_panel(v, "final")]]
    labs = [["(a) シード視点の\nレンダリング画像", "(b) シード視点の\n変換結果", "(c) 対象視点の\nレンダリング画像", "(d) 射影した結果"],
            ["(e) 色を取った射影元", "(f) 描き足しの範囲", "(g) 描き足した結果", "(h) 作り直した結果\n（教師画像）"]]
    save(grid(rows, labs, cell=400, fsize=28), "prop_steps")


def fig_prop_views():
    views = [(M("Cam1_frame_00019.jpg"), "描き足しあり"), (M("Cam4_frame_00022.jpg"), "射影のみ"), (M("Cam2_frame_00002.jpg"), "射影のみ")]
    rows = [[steps_panel(n, k) for k in ("render", "warp", "srcmap", "before", "final")] for n, _ in views]
    labs = [[""] * 5 for _ in views]
    labs[-1] = ["(a) レンダリング画像", "(b) 射影した結果", "(c) 色を取った射影元", "(d) 描き足した結果", "(e) 作り直した結果"]
    rl = [f"{ang(n):.0f}°\n{k}\n受け渡し{V2[n]['hops']:.0f}回" for n, k in views]
    save(grid(rows, labs, row_labels=rl, cell=330, fsize=26), "prop_views")


def fig_prop_sweep():
    sweep = [M("Cam3_frame_00002.jpg"), M("Cam3_frame_00006.jpg"), M("Cam3_frame_00010.jpg"), M("Cam3_frame_00013.jpg"), SEED,
             M("Cam3_frame_00020.jpg"), M("Cam3_frame_00024.jpg"), M("Cam3_frame_00027.jpg")]
    rows = [[render(n) for n in sweep], [target("v2_orig_s0", n) for n in sweep]]
    labs = [[""] * len(sweep), [f"{ang(n):.0f}°" + ("（シード）" if n == SEED else "") for n in sweep]]
    save(grid(rows, labs, row_labels=["レンダリング\n画像", "教師画像"], cell=280, gap=8, fsize=26), "prop_sweep")


def reasons_dir(t, s):
    return TH / "warp" / "reasons" / f"{t[:-4]}__{s[:-4]}"


def fig_proj_area():
    pairs = [(M("Cam4_frame_00028.jpg"), SEED), (M("Cam4_frame_00022.jpg"), SEED), (M("Cam2_frame_00002.jpg"), SEED),
             (M("Cam2_frame_00002.jpg"), M("Cam2_frame_00004.jpg"))]
    st = json.loads((TH / "warp" / "reasons" / "stats.json").read_text())
    rows, rl = [], []
    for t, s in pairs:
        d = reasons_dir(t, s)
        rows.append([Image.open(d / "source_target.png"), Image.open(d / "target_render.png"),
                     Image.open(d / "reasons.png"), Image.open(d / "warp_full.png")])
        ok = st[f"{t}:{s}"]["ok"]
        rl.append(f"{'シード視点' if s == SEED else jp(s)}\n→ {ang(t):.0f}°の視点\n色を取れた画素 {ok * 100:.0f}%")
    labs = [[""] * 4 for _ in pairs]
    labs[-1] = ["(a) 射影元の教師画像", "(b) 対象視点の\nレンダリング画像", "(c) 判定の結果", "(d) 射影した結果"]
    img = grid(rows, labs, row_labels=rl, cell=300, fsize=24)
    # 凡例
    leg = [((60, 170, 60), "色を取れた"), ((70, 110, 220), "射影元のシルエット外"), ((220, 50, 50), "深度が不一致（隠れている）"),
           ((240, 160, 30), "見る向きの角度が45°超"), ((190, 70, 200), "背景色に近い")]
    f = font(24)
    W = img.size[0]
    out = Image.new("RGB", (W, img.size[1] + 56), "white")
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    x = 40
    for c, s in leg:
        d.rectangle([x, img.size[1] + 16, x + 28, img.size[1] + 44], fill=c)
        d.text((x + 36, img.size[1] + 14), s, fill="black", font=f)
        x += 36 + int(f.getlength(s)) + 40
    save(out, "proj_area")


def fig_proj_conditions():
    pairs = [(M("Cam4_frame_00022.jpg"), SEED), (M("Cam2_frame_00002.jpg"), SEED)]
    rows, rl = [], []
    for t, s in pairs:
        d = reasons_dir(t, s)
        rows.append([Image.open(d / "target_render.png")] +
                    [Image.open(d / f"warp_{k}.png") for k in ("full", "noangle", "nodepth_noangle")])
        rl.append(f"シード視点\n→ {ang(t):.0f}°の視点")
    labs = [[""] * 4, ["(a) レンダリング画像", "(b) すべての判定あり", "(c) 角度の判定なし", "(d) 角度と深度の\n判定なし"]]
    save(grid(rows, labs, row_labels=rl, cell=320, fsize=24), "proj_conditions")


# ------------------------------------------------------------------ 4 章
def fig_bake_cmp(prompt="orig"):
    views = [M("Cam2_frame_00002.jpg"), M("Cam4_frame_00018.jpg"), SEED, M("Cam5_frame_00013.jpg"), M("Cam5_frame_00025.jpg")]
    rows = []
    for v in views:
        rows.append([render(v)] + [f(f"v2_{prompt}_s{k}", v) for k in (0, 1) for f in (target, baked)])
    labs = [[""] * 5 for _ in views]
    labs[-1] = ["実写のレンダリング画像", "シード0：教師画像", "シード0：焼きこみ後", "シード1：教師画像", "シード1：焼きこみ後"]
    rl = [f"{jp(v)}\n（{ang(v):.0f}°）" if v != SEED else f"{jp(v)}\n（シード視点）" for v in views]
    save(grid(rows, labs, row_labels=rl, cell=260, fsize=22), f"bake_cmp_{prompt}")


def fig_data_prep():
    v = M("Cam4_frame_00022.jpg")
    frame = Image.open(RUN / "video_frames" / v).convert("RGB")
    bgr = Image.open(RUN / "bg_removed" / v).convert("RGB")
    ren = Image.open(RUN / "renders" / FB[v]["file"]).convert("RGB")
    al = Image.open(RUN / "renders_alpha" / FB[v]["file"]).convert("RGB")
    x0, y0, side = FB[v]["square"]
    box = ren.copy()
    ImageDraw.Draw(box).rectangle([x0, y0, x0 + side, y0 + side], outline=(255, 0, 0), width=8)
    h = 420
    ims = [frame, bgr, box, al]
    ims = [im.resize((int(im.size[0] * h / im.size[1]), h), Image.LANCZOS) for im in ims]
    z = depth_vis(v, 512)
    cells = ims + [z.resize((h, h)), crop_full(Image.open(RUN / "noobai" / "v2_orig_s0" / FB[v]["file"]).convert("RGB"),
                                                v, h) if False else render(v, h)]
    labs = ["(a) 入力フレーム", "(b) 背景の除去", "(c) 3DGSのレンダリング\nと切り出し範囲", "(d) 不透明度", "(e) 深度\n（切り出し範囲）",
            "(f) レンダリング画像\n（切り出し範囲）"]
    W = sum(c.size[0] for c in cells) + 12 * (len(cells) - 1)
    out = Image.new("RGB", (W, h + 80), "white")
    d = ImageDraw.Draw(out)
    f = font(24)
    x = 0
    for c, l in zip(cells, labs):
        out.paste(c, (x, 0))
        for k, line in enumerate(l.split("\n")):
            d.text((x + c.size[0] / 2 - f.getlength(line) / 2, h + 8 + k * 32), line, fill="black", font=f)
        x += c.size[0] + 12
    save(out, "data_prep")


def fig_depth_strength(box=(0.28, 0.42, 0.72, 0.86)):
    """深度の ControlNet の強さ・終了割合によるシード視点の違い（single/ の full_d1.0 と full）。右に頬〜口元の拡大。"""
    rows, rl = [], []
    for s in range(3):
        a, b = single(SEED, f"full_d1.0_s{s}"), single(SEED, f"full_s{s}")
        rows.append([boxed(a, box), zoom(a, box, 512), boxed(b, box), zoom(b, box, 512)])
        rl.append(f"乱数の\nシード{s}")
    labs = [[""] * 4 for _ in rows]
    labs[-1] = ["(a) 強さ1.0，\n終了割合1.0", "(a) の拡大", "(b) 強さ0.6，終了割合0.5\n（本研究）", "(b) の拡大"]
    save(grid(rows, labs, row_labels=rl, cell=300, fsize=22), "depth_strength")


def fig_abl_artifacts():
    """深度の条件を強めた場合と浮遊物を除かない場合の伝播の教師画像（3.4 節の比較実験）。"""
    views = SUBJ.get("artifact_views", ["Cam5_frame_00021.jpg", "Cam5_frame_00015.jpg", "Cam5_frame_00025.jpg",
                                        "Cam5_frame_00030.jpg", "Cam5_frame_00032.jpg"])
    conds = [("v2_orig_s0", "(a) 本研究"), ("abl_oldcn", "(b) 深度の条件\nを強める"), ("abl_floaters", "(c) 浮遊物を\n除かない")]
    rows = [[render(n) for n in views]] + [[target(c, n) for n in views] for c, _ in conds]
    labs = [[""] * len(views) for _ in rows]
    labs[-1] = [f"{ang(n):.0f}°" for n in views]
    save(grid(rows, labs, row_labels=["レンダリング\n画像"] + [l for _, l in conds], cell=270, fsize=22), "abl_artifacts")


FIGS = {k[4:]: v for k, v in dict(globals()).items() if k.startswith("fig_")}

# ------------------------------------------------------------------ 流れ図
def _arrow(d, p0, p1, w=5, color=(60, 60, 60)):
    d.line([p0, p1], fill=color, width=w)
    v = np.subtract(p1, p0).astype(float)
    v /= np.linalg.norm(v) + 1e-9
    n = np.array([-v[1], v[0]])
    tip = np.array(p1, float)
    d.polygon([tuple(tip), tuple(tip - 22 * v + 11 * n), tuple(tip - 22 * v - 11 * n)], fill=color)


def _box(d, xy, text, f, fill=(235, 242, 252), outline=(70, 110, 180)):
    d.rounded_rectangle(xy, radius=14, fill=fill, outline=outline, width=3)
    lines = text.split("\n")
    lh = f.size + 8
    y = (xy[1] + xy[3]) / 2 - len(lines) * lh / 2
    for k, line in enumerate(lines):
        d.text(((xy[0] + xy[2]) / 2 - f.getlength(line) / 2, y + k * lh), line, fill="black", font=f)


def _thumb(out, d, im, x, y, s, label, f, border=(180, 180, 180)):
    out.paste(im.resize((s, s), Image.LANCZOS), (int(x), int(y)))
    d.rectangle([x, y, x + s - 1, y + s - 1], outline=border, width=2)
    for k, line in enumerate(label.split("\n")):
        d.text((x + s / 2 - f.getlength(line) / 2, y + s + 6 + k * (f.size + 6)), line, fill="black", font=f)


def fig_overview3():
    v, t = SEED, M("Cam4_frame_00028.jpg")
    W, H = 2300, 1280
    out = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(out)
    f, fb, fs = font(26), font(30, True), font(22)
    d.text((20, 10), "(a) 1視点の変換（3.3節）", fill="black", font=fb)
    s = 230
    _thumb(out, d, control(v, "render"), 30, 90, s, "レンダリング画像\n（内容画像）", fs)
    cy = [60, 330, 600 - 270]  # placeholder
    xs = 400
    for k, (name, lab) in enumerate((("depth_b16", "深度（3.3.3節）"), ("landmarks", "特徴点の線画（3.3.4節）"),
                                    ("tile", "タイル（3.3.5節）"))):
        _thumb(out, d, control(v, name), xs + k * (170 + 30), 90, 170, lab.replace("（", "\n（"), fs)
    _arrow(d, (30 + s + 10, 90 + s / 2), (390, 90 + s / 2))
    _box(d, (1020, 70, 1420, 330), "NoobAI-XL\n＋ControlNet 3つ\nimg2img（強度1.0）\n口の位置の補正\n（3.3.6節）", f)
    _arrow(d, (xs + 3 * 200 - 20, 175), (1015, 175))
    _thumb(out, d, single(v, "full_s0", raw=True), 1490, 90, s, "生成結果", fs)
    _arrow(d, (1425, 200), (1485, 200))
    _box(d, (1760, 120, 2000, 280), "シルエットで\n切り抜く\n（3.3.7節）", f)
    _arrow(d, (1490 + s + 8, 200), (1755, 200))
    _thumb(out, d, single(v, "full_s0"), 2040, 90, s - 10, "シード視点の\n変換結果", fs)
    _arrow(d, (2005, 200), (2035, 200))

    y0 = 470
    d.line([(20, y0 - 20), (W - 20, y0 - 20)], fill=(200, 200, 200), width=2)
    d.text((20, y0), "(b) 他の視点への伝播（3.4節）。シード視点に近い順に，各視点で次の処理を繰り返す", fill="black", font=fb)
    y = y0 + 80
    s2 = 250
    items = [(steps_panel(t, "render"), "対象視点の\nレンダリング画像"), (steps_panel(t, "warp"), "射影した結果\n（3.4.4節）"),
             (steps_panel(t, "mask"), "未知の部分\n（緑：射影，赤：描き足し）"), (steps_panel(t, "before"), "描き足した結果\n（3.4.6節）"),
             (steps_panel(t, "final"), "作り直した結果\n（3.4.7節）＝教師画像")]
    gaps = [(260, "深度で処理済みの\n視点から色を取る"), (230, "3%以上なら\nインペイント，\n未満ならOpenCV"),
            (200, ""), (250, "強度0.4で作り直し，\n大まかな色を戻す")]
    x = 30
    for k, (im, lab) in enumerate(items):
        _thumb(out, d, im, x, y, s2, lab, fs)
        if k < len(gaps):
            gw, gl = gaps[k]
            _arrow(d, (x + s2 + 10, y + s2 / 2), (x + s2 + gw - 10, y + s2 / 2))
            for j, line in enumerate(gl.split("\n")):
                d.text((x + s2 + gw / 2 - fs.getlength(line) / 2, y + s2 / 2 + 14 + j * 28), line, fill=(60, 60, 60), font=fs)
            x += s2 + gw
    # 射影元（シード視点）から射影へ
    _thumb(out, d, single(v, "full_s0"), 330, y + s2 + 100, 170, "射影元（処理済みの視点，\n最大4つ。3.4.5節）", fs)
    _arrow(d, (505, y + s2 + 150), (548, y + s2 - 8))
    _box(d, (1720, y + s2 + 110, 2260, y + s2 + 280), "教師画像を保存し，\n以降の視点の射影元に加える", f,
         fill=(240, 248, 236), outline=(80, 150, 80))
    _arrow(d, (x + s2 / 2, y + s2 + 70), (2000, y + s2 + 105))
    save(out.crop((0, 0, W, y + s2 + 370)), "overview3")


def fig_pipeline4():
    v = M("Cam4_frame_00022.jpg")
    W = 2300
    out = Image.new("RGB", (W, 760), "white")
    d = ImageDraw.Draw(out)
    f, fs, fb = font(26), font(22), font(28, True)
    s = 220
    frame = Image.open(RUN / "video_frames" / v).convert("RGB")
    fw = int(frame.size[0] * s / frame.size[1])
    # (1) 再構成
    d.text((20, 10), "(1) 再構成（4.1.1節）", fill="black", font=fb)
    out.paste(frame.resize((fw, s)), (30, 70))
    d.text((30 + fw / 2 - fs.getlength("動画のフレーム") / 2, 70 + s + 6), "動画のフレーム", fill="black", font=fs)
    bgr = Image.open(RUN / "bg_removed" / v).convert("RGB").resize((fw, s))
    out.paste(bgr, (30 + fw + 60, 70))
    d.text((30 + fw + 60 + fw / 2 - fs.getlength("背景の除去") / 2, 70 + s + 6), "背景の除去", fill="black", font=fs)
    _arrow(d, (30 + fw + 8, 70 + s / 2), (30 + fw + 55, 70 + s / 2))
    x = 30 + 2 * fw + 60 + 20
    _box(d, (x + 30, 90, x + 330, 270), "COLMAP\n3DGSの最適化\n顔領域への限定", f)
    _arrow(d, (x - 10, 180), (x + 25, 180))
    # (2) データ作成
    x2 = x + 400
    d.text((x2, 10), "(2) 変換用データの作成（4.1.2〜4.1.4節）", fill="black", font=fb)
    _arrow(d, (x + 335, 180), (x2 - 10, 180))
    for k, (im, lab) in enumerate(((render(v), "レンダリング画像"), (depth_vis(v), "深度"),
                                   (crop_full(alpha(v), v, 512, 0).convert("RGB"), "不透明度"),
                                   (control(SEED, "landmarks") if False else _lm_overlay(v), "特徴点の\n3次元位置"))):
        _thumb(out, d, im, x2 + k * (s - 30 + 14), 70, s - 30, lab, fs)
    # (3) 変換と伝播
    y3 = 420
    d.text((20, y3 - 40), "(3) 変換と伝播（3章）", fill="black", font=fb)
    tv = [M("Cam3_frame_00002.jpg"), M("Cam3_frame_00010.jpg"), SEED, M("Cam3_frame_00024.jpg")]
    for k, n in enumerate(tv):
        _thumb(out, d, target("v2_orig_s0", n), 30 + k * 200, y3 + 20, 180, f"{ang(n):.0f}°" + ("（シード）" if n == SEED else ""), fs)
    _arrow(d, (x2 + 300, 330), (500, y3 + 10))
    d.text((30, y3 + 250), f"教師画像（全{len(FB)}視点）", fill="black", font=fs)
    # (4) 焼きこみ
    x4 = 1000
    d.text((x4, y3 - 40), "(4) 焼きこみ（4.2節）", fill="black", font=fb)
    _box(d, (x4, y3 + 40, x4 + 380, y3 + 180), "位置と高次SHを固定し，\n拡散色・スケール・回転・\n不透明度を最適化", f)
    _arrow(d, (30 + 4 * 200 - 10, y3 + 110), (x4 - 8, y3 + 110))
    for k, n in enumerate(tv):
        _thumb(out, d, baked("v2_orig_s0", n), x4 + 450 + k * 200, y3 + 20, 180, f"{ang(n):.0f}°", fs)
    _arrow(d, (x4 + 385, y3 + 110), (x4 + 445, y3 + 110))
    d.text((x4 + 450, y3 + 250), "焼きこみ後のアニメ調の3DGSのレンダリング画像", fill="black", font=fs)
    save(out, "pipeline4")


def _lm_overlay(v):
    im = render(v, 512)
    d = ImageDraw.Draw(im)
    for k, (x, y) in project(v, 512).items():
        if k >= 17:
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 40, 40))
    return im


FIGS.update({"overview3": fig_overview3, "pipeline4": fig_pipeline4})


def _tree():
    return json.loads((TH / "warp" / "tree_v2_orig_s0.json").read_text())


def fig_renders():
    t = _tree()
    cols = [-75, -50, -25, 0, 25, 50]
    rows, labs, rl = [], [], []
    for k in range(1, 6):
        vs = {n: r for n, r in t.items() if n.startswith(f"Cam{k}_")}
        el = np.median([r["el"] for r in vs.values()])
        row, lab = [], []
        for c in cols:
            n = min(vs, key=lambda n: abs(vs[n]["az"] - c))
            row.append(render(n))
            lab.append(f"{vs[n]['az']:+.0f}°")
        rows.append(row); labs.append(lab); rl.append(f"第{k}カメラ\n（仰角{el:+.0f}°）")
    save(grid(rows, labs, row_labels=rl, cell=230, fsize=22), "renders")


def fig_landmarks3d():
    views = [M("Cam3_frame_00002.jpg"), M("Cam3_frame_00010.jpg"), SEED, M("Cam3_frame_00024.jpg"), M("Cam1_frame_00019.jpg"),
             M("Cam5_frame_00013.jpg")]
    cells, labs = [], []
    for v in views:
        g = GEO[v]
        z = np.load(RUN / "renders_depth" / g["file"])
        R, tt = np.asarray(g["R"]), np.asarray(g["t"])
        x0, y0, side = FB[v]["square"]
        im = render(v, 512)
        d = ImageDraw.Draw(im)
        for k, X in LM3D.items():
            x = R @ X + tt
            u, w = g["fx"] * x[0] / x[2] + g["cx"], g["fy"] * x[1] / x[2] + g["cy"]
            ui, wi = int(round(u)), int(round(w))
            vis = 0 <= wi < z.shape[0] and 0 <= ui < z.shape[1] and z[wi, ui] > 0 and x[2] <= z[wi, ui] * 1.06
            px, py = (u - x0) * 512 / side, (w - y0) * 512 / side
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(230, 30, 30) if vis else (150, 150, 150))
        cells.append(im)
        labs.append(view_label(v).replace("\n", " "))
    save(grid([cells], [labs], cell=260, fsize=20), "landmarks3d")


FIGS.update({"renders": fig_renders, "landmarks3d": fig_landmarks3d})


# ------------------------------------------------------------------ 3 章: 伝播の比較実験
def mask_panel(cond, view, size=512):
    return Image.open(RUN / "noobai" / cond / "masks" / FB[view]["file"]).convert("RGB").resize((size, size), Image.LANCZOS)


def fig_indep():
    views = [M("Cam3_frame_00012.jpg"), M("Cam3_frame_00014.jpg"), SEED, M("Cam3_frame_00018.jpg"), M("Cam3_frame_00020.jpg"),
             M("Cam3_frame_00022.jpg")]
    rows = [[render(n) for n in views], [target("abl_indep", n) for n in views], [target("v2_orig_s0", n) for n in views]]
    labs = [[""] * len(views), [""] * len(views), [f"{ang(n):.0f}°" + ("（シード）" if n == SEED else "") for n in views]]
    save(grid(rows, labs, row_labels=["レンダリング\n画像", "各視点を\n独立に変換", "伝播\n（本研究）"], cell=270, fsize=24),
         "indep_vs_prop")


ABL = [("v2_orig_s0", "(a) 本研究"), ("abl_norefine", "(b) 作り直し\nなし"), ("abl_nokeep", "(c) 色の保持\nなし"),
       ("abl_keepall", "(d) 色の差が大きい\n画素も戻す"), ("abl_nochroma", "(e) 彩度の制限\nなし")]


def fig_abl_refine():
    views = [M("Cam3_frame_00020.jpg"), M("Cam4_frame_00022.jpg"), M("Cam3_frame_00005.jpg"), M("Cam2_frame_00002.jpg")]
    rows = [[render(n)] + [target(c, n) for c, _ in ABL] for n in views]
    labs = [[""] * (len(ABL) + 1) for _ in views]
    labs[-1] = ["レンダリング画像"] + [l for _, l in ABL]
    save(grid(rows, labs, row_labels=[f"{ang(n):.0f}°" for n in views], cell=260, fsize=22), "abl_refine")


def fig_abl_window():
    views = [M("Cam3_frame_00027.jpg"), M("Cam3_frame_00005.jpg"), M("Cam2_frame_00002.jpg"), M("Cam5_frame_00005.jpg")]
    tw = json.loads((TH / "warp" / "tree_abl_nowindow.json").read_text())
    rows = [[render(n), target("abl_nowindow", n), target("v2_orig_s0", n)] for n in views]
    labs = [["", f"受け渡し{tw[n]['hops']:.0f}回", f"受け渡し{V2[n]['hops']:.0f}回"] for n in views]
    labs[-1][0] = "レンダリング画像"
    save(grid(rows, labs, col_labels=["", "(a) 角度だけで選ぶ", "(b) 本研究（受け渡し\n回数の少ない順）"],
              row_labels=[f"{ang(n):.0f}°" for n in views], cell=280, fsize=22), "abl_window")


def fig_abl_inpaint():
    views = [M("Cam4_frame_00028.jpg"), M("Cam1_frame_00028.jpg"), M("Cam3_frame_00024.jpg")]
    conds = [("abl_inpaint_none", "常にOpenCV"), ("v2_orig_s0", "本研究（3%で切替）"), ("abl_inpaint_all", "常にインペイント")]
    rows, labs = [], []
    for n in views:
        r, l = [render(n)], [""]
        for c, lab in conds:
            r += [mask_panel(c, n), target(c, n)]
            l += ["", ""]
        rows.append(r); labs.append(l)
    labs[-1] = ["レンダリング画像"] + sum([["範囲", "結果"] for _ in conds], [])
    img = grid(rows, labs, row_labels=[f"{ang(n):.0f}°\n未知の部分\n{V2[n]['unknown_frac'] * 100:.1f}%" for n in views],
               cell=220, fsize=20, col_labels=["", "常にOpenCV", "", "本研究（3%で切替）", "", "常にインペイント", ""])
    save(img, "abl_inpaint")


def fig_abl_rejectbg(view=None):
    view = view or json.loads((TH / "pick.json").read_text())["rejectbg"]
    rows = [[render(view), mask_panel("abl_norejectbg", view), target("abl_norejectbg", view),
             mask_panel("v2_orig_s0", view), target("v2_orig_s0", view)]]
    labs = [["レンダリング画像", "(a) 範囲", "(a) 結果", "(b) 範囲", "(b) 結果"]]
    save(grid(rows, labs, col_labels=["", "(a) 背景色も射影する", "", "(b) 本研究", ""], cell=260, fsize=22,
              row_labels=[f"{ang(view):.0f}°"]), "abl_rejectbg")


def fig_abl_maxinc():
    views = [M("Cam1_frame_00019.jpg"), M("Cam1_frame_00028.jpg"), M("Cam2_frame_00028.jpg"), M("Cam4_frame_00022.jpg"),
             M("Cam2_frame_00002.jpg")]
    rows = [[render(n), target("v2_orig_s0", n), mask_panel("abl_maxinc70", n), target("abl_maxinc70", n)] for n in views]
    labs = [[""] * 4 for _ in views]
    labs[-1] = ["レンダリング画像", "(a) 本研究", "(b) 範囲", "(b) 結果"]
    save(grid(rows, labs, col_labels=["", "", "(b) 浅い角度で見た面を射影しない", ""], row_labels=[f"{ang(n):.0f}°" for n in views],
              cell=260, fsize=22), "abl_maxinc")


def pick_rejectbg():
    """背景色の除外の有無で、シルエット内の白に近い画素の割合が最も変わる視点を選ぶ。"""
    best = None
    for n in V2:
        a = alpha(n) >= 200
        def white(c):
            t = np.asarray(Image.open(RUN / "noobai" / c / FB[n]["file"]).convert("RGB")).astype(int)
            return float(((t.min(2) > 225) & a).sum() / max(a.sum(), 1))
        d = white("abl_norejectbg") - white("v2_orig_s0")
        if best is None or d > best[0]:
            best = (d, n)
    print("rejectbg pick", best)
    pk = TH / "pick.json"
    data = json.loads(pk.read_text()) if pk.exists() else {}
    data["rejectbg"] = best[1]
    data["rejectbg_diff"] = best[0]
    pk.write_text(json.dumps(data, indent=1))


FIGS.update({"indep": fig_indep, "abl_refine": fig_abl_refine, "abl_window": fig_abl_window, "abl_inpaint": fig_abl_inpaint,
             "abl_rejectbg": fig_abl_rejectbg, "abl_maxinc": fig_abl_maxinc, "pick_rejectbg": pick_rejectbg})


def fig_inpaint_zoom(view=M("Cam4_frame_00028.jpg")):
    """未知の部分（顎の下と首）の埋め方の拡大図。"""
    cells = []
    for c in ("abl_inpaint_none", "v2_orig_s0", "abl_inpaint_all"):
        im = target(c, view)
        w, h = im.size
        bx = SUBJ.get("inpaint_zoom_box", (.3, .5, .75, .95))
        cells.append(im.crop((int(w * bx[0]), int(h * bx[1]), int(w * bx[2]), int(h * bx[3]))).resize((450, 400), Image.LANCZOS))
    save(grid([cells], [["(a) OpenCVで修復", "(b) インペイントで描き足し（本研究）", "(c) 常にインペイント"]], cell=400,
              fsize=22), "inpaint_zoom")


FIGS.update({"inpaint_zoom": fig_inpaint_zoom})



# ------------------------------------------------------------------ 4 章: 再構成の流れ・焼きこみ
FACE_C = np.array(SUBJ.get("face_c", [-2.5660583, -0.08699265, 1.17280272]))   # run_noobai.log の [face_only] の行
FACE_R = SUBJ.get("face_r", 2.2019)


def load_gaussians(path):
    """3DGS の ply -> (xyz, rgb(0-1), opacity(0-1))。"""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    names = [l.split()[-1] for l in raw[:end].decode().splitlines() if l.startswith("property")]
    a = np.frombuffer(raw[end:], np.float32).reshape(-1, len(names))
    col = {n: a[:, k] for k, n in enumerate(names)}
    xyz = np.stack([col["x"], col["y"], col["z"]], 1)
    rgb = np.clip(0.5 + 0.28209479 * np.stack([col[f"f_dc_{k}"] for k in range(3)], 1), 0, 1)
    op = 1 / (1 + np.exp(-col["opacity"]))
    return xyz, rgb, op


def splat_points(view, xyz, rgb, op, r=3):
    """ガウス分布の中心を view のカメラへ投影して点で描く（奥から順に）。全体画像の大きさで返す。"""
    g = GEO[view]
    R, t = np.asarray(g["R"]), np.asarray(g["t"])
    x = xyz @ R.T + t
    keep = (x[:, 2] > 0.05) & (op > 0.05)
    x, c = x[keep], rgb[keep]
    u = g["fx"] * x[:, 0] / x[:, 2] + g["cx"]
    v = g["fy"] * x[:, 1] / x[:, 2] + g["cy"]
    order = np.argsort(-x[:, 2])
    img = np.full((g["height"], g["width"], 3), 255, np.uint8)
    for k in order:
        cv2.circle(img, (int(u[k]), int(v[k])), r, tuple(int(255 * q) for q in c[k]), -1)
    return img


def sphere_circle(img, view, color=(220, 0, 0), width=6):
    g = GEO[view]
    x = np.asarray(g["R"]) @ FACE_C + np.asarray(g["t"])
    cx, cy = g["fx"] * x[0] / x[2] + g["cx"], g["fy"] * x[1] / x[2] + g["cy"]
    rp = g["fx"] * FACE_R / x[2]
    out = np.ascontiguousarray(img).copy()
    cv2.circle(out, (int(cx), int(cy)), int(rp), color, width)
    return out


def fig_recon_flow(v=M("Cam4_frame_00022.jpg")):
    xyz, rgb, op = load_gaussians(RUN / "point_cloud" / "iteration_30000" / "point_cloud.ply")
    inside = np.linalg.norm(xyz - FACE_C, axis=1) <= FACE_R
    h = 400
    full = sphere_circle(splat_points(v, xyz, rgb, op), v)
    face = sphere_circle(splat_points(v, xyz[inside], rgb[inside], op[inside]), v)
    frames = []
    for k in range(1, 6):   # 各カメラの先頭付近のフレーム
        n = sorted(p for p in FB if p.startswith(f"Cam{k}_"))[len([p for p in FB if p.startswith(f"Cam{k}_")]) // 2]
        frames.append(Image.open(RUN / "video_frames" / n).convert("RGB"))
    fw = int(frames[0].size[0] * h / frames[0].size[1])
    mosaic = Image.new("RGB", (fw + 4 * 18, h + 4 * 18), "white")
    for k, im in enumerate(frames):
        mosaic.paste(im.resize((fw, h)), (k * 18, k * 18))
        ImageDraw.Draw(mosaic).rectangle([k * 18, k * 18, k * 18 + fw - 1, k * 18 + h - 1], outline=(120, 120, 120), width=2)
    mosaic = mosaic.resize((int(mosaic.size[0] * h / mosaic.size[1]), h))

    def fit(im):
        im = im if isinstance(im, Image.Image) else Image.fromarray(im)
        return im.resize((int(im.size[0] * h / im.size[1]), h), Image.LANCZOS)

    colm = Image.open(TH / "plots" / "colmap.png").convert("RGB")
    ren = Image.open(RUN / "renders" / FB[v]["file"]).convert("RGB")
    rc = SUBJ.get("recon", dict(frames=158, registered=158, sparse=50540, gaussians=122217, face_gaussians=20995))
    panels = [(mosaic, f"(a) フレームの抽出\n5台のカメラ，毎秒2フレーム\n計{rc['frames']}枚"),
              (colm, f"(b) COLMAPによる\nカメラ姿勢の推定\n{rc['registered']}枚を登録，疎な点{rc['sparse']:,}点"),
              (Image.open(RUN / "bg_removed" / v).convert("RGB"), "(c) 背景の除去\n（rembg，白で塗り替え）"),
              (full, f"(d) 3DGSの最適化\n30,000反復，{rc['gaussians']:,}個\n（中心を点で表示，赤：顔の球）"),
              (face, f"(e) 顔領域への限定\n球の外を削除し{rc['face_gaussians']:,}個"),
              (ren, "(f) レンダリング\n（4.1.2節）")]
    ims = [fit(p) for p, _ in panels]
    f = font(22)
    slots = [max(im.size[0], max(f.getlength(l) for l in lab.split("\n")) + 10) for im, (_, lab) in zip(ims, panels)]
    gap = 60
    W = int(sum(slots) + gap * (len(ims) - 1) + 20)
    out = Image.new("RGB", (W, h + 130), "white")
    d = ImageDraw.Draw(out)
    x = 10
    for k, (im, sw, (_, lab)) in enumerate(zip(ims, slots, panels)):
        xi = int(x + (sw - im.size[0]) / 2)
        out.paste(im, (xi, 0))
        d.rectangle([xi, 0, xi + im.size[0] - 1, h - 1], outline=(200, 200, 200), width=1)
        for j, line in enumerate(lab.split("\n")):
            d.text((x + sw / 2 - f.getlength(line) / 2, h + 8 + j * 30), line, fill="black", font=f)
        if k < len(ims) - 1:
            _arrow(d, (xi + im.size[0] + 8, h / 2), (x + sw + gap + (slots[k + 1] - ims[k + 1].size[0]) / 2 - 8, h / 2))
        x += sw + gap
    save(out, "recon_flow")


FIGS.update({"recon_flow": fig_recon_flow})



def splat_crop(view, xyz, rgb, op, box, size, r=2, min_op=0.05, depth_tol=0.03):
    """box=(x0, y0, side)（全体画像の座標）の範囲だけを size x size に拡大して、ガウス分布の中心を点で描く。
    実写の 3DGS の深度より depth_tol 以上奥にある（隠れている）点は描かない。"""
    g = GEO[view]
    x = xyz @ np.asarray(g["R"]).T + np.asarray(g["t"])
    u = g["fx"] * x[:, 0] / x[:, 2] + g["cx"]
    v = g["fy"] * x[:, 1] / x[:, 2] + g["cy"]
    x0, y0, side = box
    s = size / side
    keep = (x[:, 2] > 0.05) & (op > min_op) & (u >= x0) & (u < x0 + side) & (v >= y0) & (v < y0 + side)
    D = np.load(RUN / "renders_depth" / g["file"])
    ui, vi = np.clip(u.astype(int), 0, D.shape[1] - 1), np.clip(v.astype(int), 0, D.shape[0] - 1)
    keep &= (D[vi, ui] > 0) & (x[:, 2] <= D[vi, ui] * (1 + depth_tol))
    u, v, z, c = (u[keep] - x0) * s, (v[keep] - y0) * s, x[keep, 2], rgb[keep]
    img = np.full((size, size, 3), 255, np.uint8)
    for k in np.argsort(-z):
        cv2.circle(img, (int(u[k]), int(v[k])), r, tuple(int(255 * q) for q in c[k]), -1)
    return Image.fromarray(img), int(keep.sum())


def eye_box(view, margin=0.6):
    """view の全体画像で、両目と鼻（OpenPose 27〜47 番）を囲む正方形。"""
    g = GEO[view]
    pts = []
    for k in list(range(27, 48)):
        if k in LM3D:
            x = np.asarray(g["R"]) @ LM3D[k] + np.asarray(g["t"])
            pts.append((g["fx"] * x[0] / x[2] + g["cx"], g["fy"] * x[1] / x[2] + g["cy"]))
    pts = np.asarray(pts)
    (ax, ay), (bx, by) = pts.min(0), pts.max(0)
    side = max(bx - ax, by - ay) * (1 + margin)
    return int((ax + bx) / 2 - side / 2), int((ay + by) / 2 - side / 2), int(side)


def full_crop(path, box, size):
    x0, y0, side = box
    return Image.open(path).convert("RGB").crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.LANCZOS)


def fig_bake_params(cond="v2_orig_s0"):
    W = 2200
    out = Image.new("RGB", (W, 1330), "white")
    d = ImageDraw.Draw(out)
    f, fb, fs = font(28), font(30, True), font(24)
    d.text((20, 10), "(a) 各ガウス分布のパラメータの扱い", fill="black", font=fb)
    gray, green, amber = ((238, 238, 238), (130, 130, 130)), ((232, 244, 234), (60, 140, 70)), ((246, 238, 220), (170, 120, 40))
    d.text((60, 70), "固定するパラメータ", fill=(90, 90, 90), font=fb)
    _box(d, (40, 120, 700, 230), "位置 μ（3）", f, *gray)
    _box(d, (40, 250, 700, 380), "球面調和関数の1〜3次の係数（45）\n0にして固定（視点依存の色をなくす）", f, *gray)
    d.line([(760, 70), (760, 440)], fill=(180, 180, 180), width=3)
    d.text((820, 70), "最適化するパラメータ（Adam，学習率は一定）", fill=(40, 110, 50), font=fb)
    _box(d, (800, 120, 1460, 230), "拡散色（0次の係数，3）\n学習率 0.01", f, *green)
    _box(d, (800, 250, 1460, 380), "スケール（3），回転（4），不透明度（1）\n学習率は再構成時の0.1倍\n（0.0005，0.0001，0.0025）", f, *amber)
    _box(d, (1520, 120, 2170, 380), "密度制御（最初の15,000反復）\n100反復ごとに，画面上の勾配が\n0.0002を超えたものを複製・分割，\n不透明度0.005未満を削除\n（位置は分割の規則でのみ変わる）", f,
         fill=(236, 242, 252), outline=(70, 110, 180))
    d.text((40, 400), "最適化する自由度：11／点（再構成時は59／点）", fill="black", font=f)
    # (b) 実際のガウス分布
    y0 = 470
    d.line([(20, y0 - 15), (W - 20, y0 - 15)], fill=(200, 200, 200), width=2)
    d.text((20, y0), "(b) シード視点の顔の中央部のガウス分布（見えている点の中心を表示。点の色は拡散色）", fill="black", font=fb)
    v = SEED
    box = eye_box(v)
    s = 420
    x_in, c_in, o_in = load_gaussians(RUN / "point_cloud" / "iteration_30000" / "point_cloud.ply")
    inside = np.linalg.norm(x_in - FACE_C, axis=1) <= FACE_R
    x_b, c_b, o_b = load_gaussians(RUN / "bakes" / cond / "point_cloud_stylized" / "point_cloud.ply")
    p0, n0 = splat_crop(v, x_in[inside], c_in[inside], o_in[inside], box, s, r=3)
    p1, n1 = splat_crop(v, x_b, c_b, o_b, box, s, r=2)
    tgt = full_crop(RUN / "noobai" / cond / FB[v]["file"], box, s)
    bk = full_crop(RUN / "bakes" / cond / "final_renders" / FB[v]["file"], box, s)
    ren = full_crop(RUN / "renders" / FB[v]["file"], box, s)
    nt, nb = len(x_in[inside]), len(x_b)
    cells = [(ren, "実写のレンダリング画像"), (p0, f"焼きこみ前（全体{nt:,}個）\nこの範囲で見える点{n0:,}個"), (tgt, "教師画像"),
             (p1, f"焼きこみ後（全体{nb:,}個）\nこの範囲で見える点{n1:,}個"), (bk, "焼きこみ後のレンダリング画像")]
    x = 40
    for k, (im, lab) in enumerate(cells):
        _thumb(out, d, im, x, y0 + 70, s, lab, fs)
        x += s + 10
    save(out.crop((0, 0, W, y0 + 70 + s + 90)), "bake_params")
    print("points in eye box", n0, n1)


FIGS.update({"recon_flow": fig_recon_flow, "bake_params": fig_bake_params})


AVG_PTS = [tuple(p) for p in SUBJ.get("avg_pts", [("頬", (0.40, 0.60)), ("前髪", (0.50, 0.42)), ("髪", (0.60, 0.27))])]   # シード視点の切り出し範囲での位置（比率）


def surface_point(view, rx, ry):
    """view の切り出し範囲の (rx, ry) の画素を深度で 3 次元へ戻す。"""
    g = GEO[view]
    x0, y0, side = FB[view]["square"]
    u, v = x0 + rx * side, y0 + ry * side
    D = np.load(RUN / "renders_depth" / g["file"])
    z = float(np.median(D[int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3]))
    xc = np.array([(u - g["cx"]) / g["fx"] * z, (v - g["cy"]) / g["fy"] * z, z])
    return np.asarray(g["R"]).T @ (xc - np.asarray(g["t"]))


def sample_views(X, cond, tol=0.03, r=3):
    """3 次元の点 X が見えている（深度が tol 以内で一致する）視点ごとに、教師画像と焼きこみ後の色を取る。"""
    rows = []
    for n, g in GEO.items():
        x = np.asarray(g["R"]) @ X + np.asarray(g["t"])
        u, v = g["fx"] * x[0] / x[2] + g["cx"], g["fy"] * x[1] / x[2] + g["cy"]
        ui, vi = int(round(u)), int(round(v))
        if not (r <= ui < g["width"] - r and r <= vi < g["height"] - r):
            continue
        D = np.load(RUN / "renders_depth" / g["file"])
        if D[vi, ui] <= 0 or abs(x[2] - D[vi, ui]) > tol * D[vi, ui]:
            continue
        if alpha(n)[vi, ui] < 128:
            continue
        def col(path):
            a = np.asarray(Image.open(path).convert("RGB"))[vi - r:vi + r + 1, ui - r:ui + r + 1]
            return a.reshape(-1, 3).mean(0)
        rows.append((ang(n), n, col(RUN / "noobai" / cond / FB[n]["file"]),
                     col(RUN / "bakes" / cond / "final_renders" / FB[n]["file"])))
    return sorted(rows)


def lab_spread(cols):
    lab = cv2.cvtColor(np.asarray(cols, np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    lab[:, 0] *= 100 / 255
    lab[:, 1:] -= 128
    return float(np.median(np.linalg.norm(lab - np.median(lab, 0), axis=1)))


def fig_avg_concept(cond="v2_orig_s0", summary=SUBJ.get("avg_summary", "表面上の598点の中央値：教師画像3.97，焼きこみ後2.92（91%の点で減少）")):
    W = 2200
    out = Image.new("RGB", (W, 1800), "white")
    d = ImageDraw.Draw(out)
    f, fb, fs = font(26), font(30, True), font(22)
    # (a) 概念図
    d.text((20, 10), "(a) 仕組み", fill="black", font=fb)
    red = [((246, 210, 210), (150, 50, 50)), ((236, 170, 170), (150, 50, 50)), ((222, 120, 120), (150, 50, 50))]
    for k in range(3):
        x = 120 + k * 700
        _box(d, (x, 70, x + 560, 190), f"視点{k + 1}の教師画像での色", f, *red[k])
        _arrow(d, (x + 280, 195), (1100 + (k - 1) * 160, 330), color=(150, 50, 50))
    d.text((1080 - fs.getlength("伝播後も残る視点間の食い違い（3.4節）"), 235), "伝播後も残る視点間の食い違い（3.4節）",
           fill=(120, 40, 40), font=fs)
    _box(d, (760, 335, 1440, 455), "あるガウス分布の拡散色（視点に依存しない1つの値）", f, fill=(246, 238, 220), outline=(170, 120, 40))
    _arrow(d, (1100, 460), (1100, 540))
    d.text((1120, 480), "ランダムに選んだ視点の損失を順に下げる", fill=(60, 60, 60), font=fs)
    _box(d, (660, 545, 1540, 650), "各視点の目標値を寄与で重み付けして均した色", f, fill=(232, 244, 234), outline=(60, 140, 70))
    _box(d, (40, 335, 640, 650), "（対照）高次SHや位置も可変にすると，\n視点ごとの違いを個別に表せてしまい，\n視点を動かすと色が切り替わる，\nフローターが現れるといった\n矛盾した外観が残る", fs,
         fill=(244, 244, 244), outline=(150, 150, 150))
    _box(d, (1560, 335, 2160, 650), "（注）スケール・回転・不透明度の\n最適化と密度制御は線の再現を助けるが，\n細長い・半透明のガウス分布は\n見る向きで見え方が変わるため，\n一貫性とのトレードオフがある", fs,
         fill=(244, 244, 244), outline=(150, 150, 150))
    # (b) 実例
    y0 = 700
    d.line([(20, y0 - 15), (W - 20, y0 - 15)], fill=(200, 200, 200), width=2)
    d.text((20, y0), "(b) 被験者Aでの実例：表面上の3点が見える全視点での教師画像の色（上段）と焼きこみ後の色（下段）", fill="black", font=fb)
    seed = target(cond, SEED, 380)
    dd = ImageDraw.Draw(seed)
    for name, (rx, ry) in AVG_PTS:
        cx, cy = rx * 380, ry * 380
        dd.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], outline=(255, 0, 0), width=4)
        dd.text((cx + 12, cy - 16), name, fill=(255, 0, 0), font=font(26, True))
    out.paste(seed, (30, y0 + 70))
    d.text((30 + 190 - fs.getlength("シード視点の教師画像") / 2, y0 + 460), "シード視点の教師画像", fill="black", font=fs)
    x0, sw = 480, 1620
    y = y0 + 70
    stats = []
    for name, (rx, ry) in AVG_PTS:
        rows = sample_views(surface_point(SEED, rx, ry), cond)
        n = len(rows)
        w = sw / n
        d.text((x0, y), f"{name}：{n}視点（シード視点からの角度 {rows[0][0]:.0f}°〜{rows[-1][0]:.0f}°の順）", fill="black", font=fs)
        for k, (a, nm, t, b) in enumerate(rows):
            xx = x0 + k * w
            d.rectangle([xx, y + 34, xx + w, y + 104], fill=tuple(int(q) for q in t))
            d.rectangle([xx, y + 112, xx + w, y + 182], fill=tuple(int(q) for q in b))
        st, sb = lab_spread([r[2] for r in rows]), lab_spread([r[3] for r in rows])
        stats.append((name, n, st, sb))
        d.text((x0 + sw + 10, y + 52), f"{st:.1f}", fill="black", font=fs)
        d.text((x0 + sw + 10, y + 130), f"{sb:.1f}", fill="black", font=fs)
        y += 230
    d.text((x0 + sw - 160, y0 + 40), "ばらつき（ΔE中央値）", fill=(60, 60, 60), font=font(20))
    d.text((x0, y + 4), "ばらつき：各視点の色と，全視点の色の中央値とのΔE（Lab）の中央値。" + summary, fill="black", font=fs)
    save(out.crop((0, 0, W, y + 50)), "avg_concept")
    for s_ in stats:
        print("avg", s_)


FIGS.update({"avg_concept": fig_avg_concept})


def boxed(im, box, color=(230, 0, 0), width=4):
    im = im.copy()
    w, h = im.size
    ImageDraw.Draw(im).rectangle([box[0] * w, box[1] * h, box[2] * w, box[3] * h], outline=color, width=width)
    return im


def zoom(im, box, size):
    w, h = im.size
    return im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))).resize((size, size), Image.LANCZOS)


def fig_recon_limit(cond="v2_orig_s0"):
    items = [tuple(x) for x in SUBJ.get("recon_limit", [(M("Cam5_frame_00005.jpg"), (0.02, 0.18, 0.42, 0.58)),
                                                         (M("Cam4_frame_00018.jpg"), (0.02, 0.14, 0.42, 0.54))])]
    rows, labs = [], []
    for v, b in items:
        r, t, k = render(v), target(cond, v), baked(cond, v)
        rows.append([boxed(r, b), boxed(t, b), boxed(k, b), zoom(r, b, 512), zoom(t, b, 512), zoom(k, b, 512)])
        labs.append([""] * 6)
    labs[-1] = ["(a) 実写の3DGS", "(b) 教師画像", "(c) 焼きこみ後", "(d) (a)の拡大", "(e) (b)の拡大", "(f) (c)の拡大"]
    save(grid(rows, labs, row_labels=[view_label(v) for v, _ in items], cell=250, fsize=22), "recon_limit")


FIGS.update({"recon_limit": fig_recon_limit})


NOVEL = TH / "novel"   # tools/orbit_stills.py の出力（新しい視点からのレンダリング）


def novel(label, key, size=512, box=None):
    im = Image.open(NOVEL / f"{label}_{key}.png").convert("RGB")
    if box:
        w, h = im.size
        im = im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    return im.resize((size, size), Image.LANCZOS)


def fig_bake_lr(conds=(("bk_color", "(b) 色のみ"), ("bk_base", "(c) 形状も最適化\n学習率0.1倍（本研究）"),
                       ("bk_lr10", "(d) 形状も最適化\n学習率1.0倍")), train=(M("Cam2_frame_00002.jpg"), M("Cam5_frame_00013.jpg")),
                novel_keys=("-60_+25", "+60_-25"), box=None):
    info = json.loads((NOVEL / "stills.json").read_text())
    rows, rl = [], []
    for v in train:
        rows.append([target("v2_orig_s0", v)] + [baked(c, v) for c, _ in conds])
        rl.append(f"{jp(v)}\n（学習視点，{ang(v):.0f}°）")
    for k in novel_keys:
        n = info[k]["nearest_train"]
        rows.append([target("v2_orig_s0", n)] + [novel(c, k, box=box) for c, _ in conds])
        rl.append(f"新しい視点\n（正面から{info[k]['from_front_deg']:.0f}°，\n最も近い学習視点\nから{info[k]['nearest_train_deg']:.0f}°）")
    cl = ["(a) 教師画像\n（新しい視点では最も\n近い学習視点のもの）"] + [l for _, l in conds]
    save(grid(rows, col_labels=cl, row_labels=rl, cell=300, fsize=22), "bake_lr")


FIGS.update({"bake_lr": fig_bake_lr})


def fig_bake_detail(conds=(("bk_base", "(b) 本研究"), ("bk_noedge", "(c) 輪郭の項なし"),
                           ("bk_dens1500", "(d) 密度制御を\n1,500反復まで"), ("bk_color", "(e) 色のみ")),
                    views=(SEED, M("Cam4_frame_00028.jpg"), M("Cam5_frame_00013.jpg"))):
    rows, rl = [], []
    for v in views:
        box = eye_box(v, margin=0.5)
        rows.append([full_crop(RUN / "noobai" / "v2_orig_s0" / FB[v]["file"], box, 360)] +
                    [full_crop(RUN / "bakes" / c / "final_renders" / FB[v]["file"], box, 360) for c, _ in conds])
        rl.append(view_label(v))
    save(grid(rows, col_labels=["(a) 教師画像"] + [l for _, l in conds], row_labels=rl, cell=300, fsize=22), "bake_detail")


FIGS.update({"bake_detail": fig_bake_detail})

OLDM = TH / "old"
OLD_VIEWS = (SEED, M("Cam1_frame_00019.jpg"), M("Cam3_frame_00024.jpg"))
OLD_REFS = ("27243460", "12119910", "28602580")


def old_img(*parts):
    return Image.open(OLDM.joinpath(*parts)).convert("RGB")


def fig_old_cycle(views=OLD_VIEWS):
    rows, rl = [], []
    for v in views:
        f = v.replace(".jpg", ".png")
        rows.append([old_img("fig_in", f), old_img("cycle", f), old_img("styleid_fig", OLD_REFS[0], f)])
        rl.append(view_label(v))
    save(grid(rows, col_labels=["(a) 実写の\nレンダリング画像", "(b) CycleDiffusion\n（参照画像なし）",
                                "(c) StyleID\n（参照画像1を使用）"],
              row_labels=rl, cell=300, fsize=22), "old_cycle")


def fig_old_styleid(views=OLD_VIEWS):
    rows = [[None] + [Image.open(ROOT / "data" / "style_refs" / f"{r}.jpg").convert("RGB") for r in OLD_REFS]]
    rl = ["参照画像"]
    for v in views:
        f = v.replace(".jpg", ".png")
        rows.append([old_img("fig_in", f)] + [old_img("styleid_fig", r, f) for r in OLD_REFS])
        rl.append(view_label(v))
    save(grid(rows, col_labels=["内容画像", "参照画像1", "参照画像2", "参照画像3"], row_labels=rl, cell=300,
              fsize=22), "old_styleid")


FIGS.update({"old_cycle": fig_old_cycle, "old_styleid": fig_old_styleid})

if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = list(FIGS)
    if "table" in names:
        single_table()
        names.remove("table")
    for n in names:
        try:
            FIGS[n]() if n != "bake_cmp" else (fig_bake_cmp("orig"), fig_bake_cmp("anime"))
        except FileNotFoundError as e:
            print("skip", n, "(missing:", e.filename, ")")
