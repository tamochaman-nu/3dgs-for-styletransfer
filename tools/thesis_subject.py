"""修論の図を別の被験者で作り直すための視点の対応づけ（numpy のみ）。

  python3 tools/thesis_subject.py front RUN
      各視点のカメラが顔の正面（face_landmarks/landmarks3d.json）から何度ずれているかを小さい順に表示する
      （シード視点の候補。propagate_3dgs.angle_from_front と同じ計算）。
  python3 tools/thesis_subject.py map RUN SEED [--ref sample04-prop --ref-seed Cam3_frame_00016.jpg]
      ref の被験者で図に使った視点（tools/thesis_figs.py の M("...") の引数）のそれぞれについて、
      シード視点のカメラ座標で見た向き（頭の中心からカメラへの向き）が最も近い RUN の視点を選び、
      output/RUN/review/thesis/subject.json の seed と map を書く（他のキーは残す）。

頭の中心は全カメラの光軸に最も近い点（propagate_3dgs.set_directions と同じ）。
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def cams(run):
    g = json.loads((ROOT / "output" / run / "renders_depth" / "cameras.json").read_text())["views"]
    out = {}
    for n, v in g.items():
        R, t = np.asarray(v["R"]), np.asarray(v["t"])
        out[n] = (R, -R.T @ t)          # (R, カメラ中心)
    return out


def directions(c):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for R, C in c.values():
        d = R[2]
        m = np.eye(3) - np.outer(d, d)
        A, b = A + m, b + m @ C
    center = np.linalg.solve(A, b)
    return {n: (C - center) / np.linalg.norm(C - center) for n, (R, C) in c.items()}, center


def in_seed_frame(c, dirs, seed):
    Rs = c[seed][0]
    out = {}
    for n, d in dirs.items():
        e = Rs @ d
        out[n] = e
    return out


def az_el(e):
    return float(np.degrees(np.arctan2(e[0], -e[2]))), float(np.degrees(np.arcsin(np.clip(-e[1], -1, 1))))


def face_front(run):
    P = {int(k): np.asarray(v) for k, v in
         json.loads((ROOT / "output" / run / "face_landmarks" / "landmarks3d.json").read_text())["points"].items()}
    le, re_ = np.mean([P[k] for k in range(36, 42)], 0), np.mean([P[k] for k in range(42, 48)], 0)
    mouth = np.mean([P[k] for k in range(48, 60)], 0)
    n = np.cross(re_ - le, mouth - (le + re_) / 2)
    n /= np.linalg.norm(n)
    if n @ (P[30] - (le + re_ + mouth) / 3) < 0:
        n = -n
    return n, P[30]


def cmd_front(a):
    c = cams(a.run)
    n, nose = face_front(a.run)
    rows = []
    for k, (R, C) in c.items():
        d = (C - nose) / np.linalg.norm(C - nose)
        rows.append((float(np.degrees(np.arccos(np.clip(d @ n, -1, 1)))), k))
    for ang, k in sorted(rows)[:a.top]:
        print(f"{ang:6.2f}  {k}")


def cmd_map(a):
    names = sorted(set(re.findall(r'M\("(Cam\d_frame_\d{5}\.jpg)"\)', (ROOT / "tools" / "thesis_figs.py").read_text())))
    cr, ct = cams(a.ref), cams(a.run)
    er = in_seed_frame(cr, directions(cr)[0], a.ref_seed)
    et = in_seed_frame(ct, directions(ct)[0], a.seed)
    mp = {a.ref_seed: a.seed}
    used = {}
    for n in names:
        if n == a.ref_seed:
            continue
        best = min(et, key=lambda k: np.arccos(np.clip(et[k] @ er[n], -1, 1)))
        mp[n] = best
        d = float(np.degrees(np.arccos(np.clip(et[best] @ er[n], -1, 1))))
        used.setdefault(best, []).append(n)
        print(f"{n} az/el {az_el(er[n])[0]:+6.1f} {az_el(er[n])[1]:+6.1f} -> {best} "
              f"az/el {az_el(et[best])[0]:+6.1f} {az_el(et[best])[1]:+6.1f}  (差 {d:.1f}°)")
    for k, v in used.items():
        if len(v) > 1:
            print("同じ視点に対応:", k, v)
    p = ROOT / "output" / a.run / "review" / "thesis" / "subject.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    s = json.loads(p.read_text()) if p.exists() else {}
    s.update(seed=a.seed, map=mp)
    p.write_text(json.dumps(s, indent=1, ensure_ascii=False))
    print("wrote", p)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("front")
    f.add_argument("run")
    f.add_argument("--top", type=int, default=10)
    m = sub.add_parser("map")
    m.add_argument("run")
    m.add_argument("seed")
    m.add_argument("--ref", default="sample04-prop")
    m.add_argument("--ref-seed", default="Cam3_frame_00016.jpg")
    a = p.parse_args()
    {"front": cmd_front, "map": cmd_map}[a.cmd](a)


if __name__ == "__main__":
    main()
