"""修論の比較実験の指標: output/sample04-prop/noobai/<条件>/ の教師画像（焼きこみ前）について
  M4       隣の視点との一貫性（tools/eval_bake.py の target_consistency と同じ。PSNR の中央値）
  sharp    鮮鋭度（ラプラシアンの分散、シルエット内、視点ごとの中央値）
  chroma   シルエット内の平均彩度（Lab の √(a²+b²)）。視点ごとの値も per_view に残す
  hops     受け渡し回数の最大・中央値、描き足しの視点数、所要時間（params.json）
を求めて output/sample04-prop/review/thesis/prop_metrics.json に書く。numpy と OpenCV だけを使う。

  python3 tools/thesis_metrics.py v2_orig_s0:本手法 abl_norefine:作り直しなし ...
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_bake  # noqa: E402

RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", os.environ.get("THESIS_RUN", "sample04-prop"))
OUT = os.path.join(RUN, "review", "thesis", "prop_metrics.json")


def main():
    boxes = json.load(open(os.path.join(RUN, "renders", "face_boxes.json")))
    result = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for arg in sys.argv[1:]:
        cond, label = arg.split(":")
        d = os.path.join(RUN, "noobai", cond)
        rec = json.load(open(os.path.join(d, "params.json")))
        m4 = eval_bake.target_consistency(boxes, d, os.path.join(RUN, "renders"), os.path.join(RUN, "renders_depth"),
                                          2, 0.06, 3.0, 30.0)
        per_view, sharp = [], []
        for n, r in rec["views"].items():
            v = boxes["views"][n]
            t = cv2.imread(os.path.join(d, v["file"]))
            a = cv2.imread(os.path.join(RUN, "renders_alpha", v["file"]), cv2.IMREAD_GRAYSCALE) >= 128
            lab = cv2.cvtColor(t.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
            c = np.hypot(lab[..., 1], lab[..., 2])[a]
            s = float(cv2.Laplacian(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), cv2.CV_64F)[a].var())
            sharp.append(s)
            per_view.append({"view": n, "angle": r["angle_from_seed"], "hops": r["hops"], "kind": r["kind"],
                             "chroma": float(c.mean()), "sharp": s})
        kinds = [x["kind"].split("+")[0] for x in per_view]
        hops = [x["hops"] for x in per_view]
        far = [x["chroma"] for x in per_view if x["angle"] >= 45]
        result[cond] = {
            "label": label, "views": len(per_view),
            "M4_target_psnr": m4["target"]["psnr"]["median"], "M4_photoreal_psnr": m4["photoreal"]["psnr"]["median"],
            "sharp_median": float(np.median(sharp)), "chroma_mean": float(np.mean([x["chroma"] for x in per_view])),
            "chroma_far_mean": float(np.mean(far)) if far else None,
            "hops_max": max(hops), "hops_median": float(np.median(hops)),
            "inpaint": kinds.count("inpaint"), "warp": kinds.count("warp"),
            "seconds": round(sum(r.get("seconds", 0) for r in rec["views"].values())),
            "per_view": per_view}
        print(f"{cond:18s} {label:14s} M4 {result[cond]['M4_target_psnr']:.2f} (floor {result[cond]['M4_photoreal_psnr']:.2f})"
              f"  sharp {result[cond]['sharp_median']:.1f}  chroma {result[cond]['chroma_mean']:.1f}"
              f"/{result[cond]['chroma_far_mean'] or 0:.1f}  hops {max(hops):.1f}/{np.median(hops):.1f}"
              f"  inpaint {kinds.count('inpaint')}  {result[cond]['seconds']}s", flush=True)
        json.dump(result, open(OUT, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
