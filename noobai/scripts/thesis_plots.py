"""修論の図: 伝播の経路（thesis_warp_figs.py tree の JSON）と比較実験の指標のグラフ（matplotlib）。
日本語フォントは /fonts/NotoSansCJK-Regular.ttc（ホストの /usr/share/fonts/opentype/noto をマウント）。

  python scripts/thesis_plots.py tree v2_orig_s0:sw20 abl_nowindow:角度のみ
  python scripts/thesis_plots.py metrics
"""
import os
import sys
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

font_manager.fontManager.addfont("/fonts/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10, "axes.unicode_minus": False})
RUN_NAME = os.environ.get("THESIS_RUN", "sample04-prop")
OUT = Path(f"/data/3dgs/{RUN_NAME}/review/thesis")


def tree(conds):
    data = [(c.split(":")[0], c.split(":")[1], json.loads((OUT / "warp" / f"tree_{c.split(':')[0]}.json").read_text()))
            for c in conds]
    vmax = max(max(r["hops"] for r in t.values()) for _, _, t in data)
    suffix = "" if len(data) == 1 else "_cmp"     # 1 条件: tree.png，複数: tree_cmp.png
    fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 4.4), squeeze=False)
    for ax, (cond, label, t) in zip(axes[0], data):
        for n, r in t.items():
            if not r["counts"] or sum(r["counts"]) == 0:
                continue
            s = r["sources"][int(np.argmax(r["counts"]))]
            a, b = t[s], r
            ax.annotate("", xy=(b["az"], b["el"]), xytext=(a["az"], a["el"]),
                        arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.45", shrinkA=2, shrinkB=2, mutation_scale=6))
        az = np.array([r["az"] for r in t.values()])
        el = np.array([r["el"] for r in t.values()])
        h = np.array([r["hops"] for r in t.values()])
        sc = ax.scatter(az, el, c=h, cmap="viridis", vmin=0, vmax=vmax, s=22, zorder=3, edgecolors="k", linewidths=0.3)
        inp = np.array([r["kind"].startswith("inpaint") for r in t.values()])
        ax.scatter(az[inp], el[inp], s=70, facecolors="none", edgecolors="red", linewidths=1.0, zorder=4)
        seed = [r for r in t.values() if r["kind"] == "seed"][0]
        ax.scatter([seed["az"]], [seed["el"]], marker="*", s=220, c="red", zorder=5)
        ax.set_title(f"{label}（受け渡し回数 最大 {h.max():.1f}，中央値 {np.median(h):.1f}）", fontsize=10)
        ax.set_xlabel("シード視点からの方位角 [°]（右が正）")
        ax.set_ylabel("仰角 [°]（上が正）")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    cb = fig.colorbar(sc, ax=axes[0].tolist(), shrink=0.85)
    cb.set_label("受け渡し回数")
    fig.savefig(OUT / "plots" / f"tree{suffix}.png", dpi=220, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for (cond, label, t), m in zip(data, ["o", "x", "s", "^"]):
        ang = [r["angle"] for r in t.values()]
        ax.scatter(ang, [r["hops"] for r in t.values()], s=14, marker=m, label=label)
    ax.set_xlabel("シード視点からの角度 [°]")
    ax.set_ylabel("受け渡し回数")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(OUT / "plots" / f"hops_vs_angle{suffix}.png", dpi=220, bbox_inches="tight")


def metrics(only=None):
    """single/metrics.json と prop_metrics.json（tools/thesis_metrics.py）があれば、それぞれのグラフ。"""
    p = OUT / "prop_metrics.json"
    if p.exists():
        m = json.loads(p.read_text())
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        for cond, r in m.items():
            if "per_view" not in r or (only and cond not in only):
                continue
            ang = [x["angle"] for x in r["per_view"]]
            ch = [x["chroma"] for x in r["per_view"]]
            ang, ch = np.array(ang), np.array(ch)
            edges = np.arange(0, 100, 10)
            cx, cy = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = (ang >= lo) & (ang < hi)
                if sel.any():
                    cx.append((lo + hi) / 2)
                    cy.append(ch[sel].mean())
            ax.plot(cx, cy, marker="o", ms=3, label=r.get("label", cond), lw=1.2)
        ax.set_xlabel("シード視点からの角度 [°]（10°ごとの平均）")
        ax.set_ylabel("シルエット内の平均彩度（Lab）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.savefig(OUT / "plots" / "chroma_vs_angle.png", dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "tree":
        tree(sys.argv[2:])
    elif sys.argv[1] == "metrics":
        metrics(sys.argv[2:] or None)


def colmap():
    """疎な点群（input.ply）と推定したカメラの位置・向き（cameras.json）の 3D 図。"""
    run = Path(f"/data/3dgs/{RUN_NAME}")
    raw = (run / "input.ply").read_bytes()
    head, body = raw.split(b"end_header\n", 1)
    n = int([l for l in head.decode().splitlines() if l.startswith("element vertex")][0].split()[-1])
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    v = np.frombuffer(body[:n * dt.itemsize], dt)
    P = np.stack([v["x"], v["y"], v["z"]], 1)
    C = np.stack([v["r"], v["g"], v["b"]], 1) / 255.0
    cams = json.loads((run / "cameras.json").read_text())
    pos = np.array([c["position"] for c in cams])
    ctr = np.median(pos, 0)
    keep = np.linalg.norm(P - ctr, axis=1) < 2.5 * np.median(np.linalg.norm(pos - ctr, axis=1))
    fig = plt.figure(figsize=(6.4, 5.2))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*(P[keep][:, [0, 2, 1]].T), c=C[keep], s=0.6, depthshade=False)
    colors = plt.cm.tab10(np.arange(5))
    for k in range(1, 6):
        sel = [i for i, c in enumerate(cams) if c["img_name"].startswith(f"Cam{k}_")]
        p = pos[sel]
        ax.scatter(p[:, 0], p[:, 2], p[:, 1], color=colors[k - 1], s=10, label=f"第{k}カメラ（{len(sel)}枚）")
        for i in sel[::3]:
            R = np.asarray(cams[i]["rotation"])
            d = R[:, 2] * 0.6
            ax.plot([pos[i, 0], pos[i, 0] + d[0]], [pos[i, 2], pos[i, 2] + d[2]], [pos[i, 1], pos[i, 1] + d[1]],
                    color=colors[k - 1], lw=0.6)
    ax.invert_zaxis()
    ax.set_box_aspect(np.ptp(np.r_[pos, P[keep]][:, [0, 2, 1]], 0))
    ax.view_init(elev=50, azim=-100)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.legend(loc="upper left", fontsize=8, markerscale=2)
    fig.savefig(OUT / "plots" / "colmap.png", dpi=220, bbox_inches="tight")


if __name__ == "__main__" and sys.argv[1] == "colmap":
    colmap()


def bake_curve(specs):
    """焼きこみ中のガウス分布の数と損失（bakes/<条件>/bake_log.json）。specs: 条件:見出し。"""
    run = Path(f"/data/3dgs/{RUN_NAME}")
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for k, s in enumerate(specs):
        cond, label = s.split(":", 1)
        log = json.loads((run / "bakes" / cond / "bake_log.json").read_text())["log"]
        it = np.array([e["iteration"] for e in log])
        n = np.array([e["gaussians"] for e in log])
        loss = np.array([e["ema_loss"] for e in log])
        col = plt.cm.tab10(k)
        axs[0].plot(it, n / 1e4, color=col, lw=1.4, label=label)
        if "輪郭の項なし" not in label:   # 損失の定義が異なるため除く
            w = 50                         # 500 反復の移動平均
            sm = np.convolve(loss, np.ones(w) / w, mode="valid")
            axs[1].plot(it[w - 1:], sm, color=col, lw=1.2, label=label)
    axs[0].set_xlabel("反復回数"); axs[0].set_ylabel("ガウス分布の数［万個］")
    axs[1].set_xlabel("反復回数"); axs[1].set_ylabel("損失（500反復の移動平均）")
    axs[1].set_ylim(0, None)
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.axvline(15000, color="gray", ls=":", lw=1)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "bake_curve.png", dpi=220, bbox_inches="tight")


if __name__ == "__main__" and sys.argv[1] == "bake_curve":
    bake_curve(sys.argv[2:])
