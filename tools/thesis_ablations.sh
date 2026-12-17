#!/usr/bin/env bash
# 修論の比較実験: v2_orig_s0（sample04-prop）の伝播から処理を 1 つずつ外した条件を作る。
# 各条件は noobai/scripts/propagate_3dgs.py を v2 と同じ引数で実行し、末尾の引数だけ上書きする
# （argparse は後に書いた値を使う）。出力: output/sample04-prop/noobai/abl_<名前>/
#
#   tools/thesis_ablations.sh GPU 名前...      例: tools/thesis_ablations.sh 1 norefine nokeep
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=$1; shift
RUN=/data/3dgs/sample04-prop
BASE=(--run "$RUN" --seed 0 --seed-view Cam3_frame_00016.jpg --control depth --cn-scale 1.0 --cn-end 1.0
      --depth-blur 16 --strength 1.0 --inpaint-strength 0.8 --refine-strength 0.4 --max-angle 45 --reject-bg 30
      --keep-color-max 60 --max-chroma-gain 6 --source-window 20
      --landmarks "$RUN/face_landmarks/landmarks3d.json" --landmark-scale 0.4 --landmark-end 0.5
      --landmark-width 4 --landmark-style anime_chin --squash 0.8 --tile-scale 0.2 --tile-end 1.0 --tile-blur 8
      --prompt '1boy, solo, portrait, face, simple background, white background')

declare -A EXTRA=(
  [indep]="--max-sources 0 --inpaint-strength 1.0 --refine-strength 0"   # 射影しない = 各視点を独立に変換
  [norefine]="--refine-strength 0"
  [nokeep]="--keep-color-sigma 0"
  [keepall]="--keep-color-max 0"
  [nochroma]="--max-chroma-gain 0"
  [nowindow]="--source-window 0"
  [norejectbg]="--reject-bg 0"
  [inpaint_all]="--inpaint-threshold 0"
  [inpaint_none]="--inpaint-threshold 1.01"
  [maxinc70]="--max-incidence 70"
)

for name in "$@"; do
  [[ -n "${EXTRA[$name]+x}" ]] || { echo "unknown: $name"; exit 1; }
  [[ -f "output/sample04-prop/noobai/abl_$name/params.json" ]] && { echo "skip $name (exists)"; continue; }
  echo "=== $(date +%T) abl_$name on GPU $GPU: ${EXTRA[$name]}"
  # shellcheck disable=SC2086
  docker run --rm --gpus "\"device=$GPU\"" --shm-size 16g \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e GIT_COMMIT="$(git rev-parse --short HEAD)-dirty" \
    -v "$PWD/noobai:/workspace" -v "${HF_CACHE_DIR:-$HOME/hf_cache}:/cache/huggingface" -v "$PWD/output:/data/3dgs" \
    noobai:cu126 python scripts/propagate_3dgs.py "${BASE[@]}" --cond "abl_$name" ${EXTRA[$name]} \
    2>&1 | grep -v -i "warn" | tail -4
done
echo "=== $(date +%T) done: $*"
