#!/usr/bin/env bash
# Evaluate one in2n-bake output (same steps as the evaluation of in2n/run_loop.sh):
#   sheet of all views, crops with the photo quads + detect-eyes + stroke-eval (sdedit-for-animeface),
#   export-bench --add_3d + avatar-bench eval.
# Usage (from this repo):  in2n/eval_bake.sh BAKE_DIR METHOD [MARK_VIEWS]
#   BAKE_DIR    in2n-bake --out_dir, relative to IN2N_WORK_DIR (e.g. p38/bake_color)
#   METHOD      avatar-bench method name (e.g. SD3D-p38-color); also the stroke-eval run name
#   MARK_VIEWS  views framed in red on the sheet (comma separated)
# Writes BAKE_DIR/../sheet_<basename>.jpg, BAKE_DIR_align/, BAKE_DIR/eval_stroke_metrics.json,
# BAKE_DIR/bench_eval.log. Paths from .env (or the environment) as in in2n/run_loop.sh.
set -euo pipefail
(( $# >= 2 )) || { echo "usage: $0 BAKE_DIR METHOD [MARK_VIEWS]" >&2; exit 1; }
R=$1; M=$2; MARK=${3:-}

HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
envval() {
  local v="${!1:-}"
  if [[ -z "$v" && -f .env ]]; then v=$(grep -E "^$1=" .env | tail -1 | cut -d= -f2-); fi
  printf '%s' "$v"
}
W=$(envval IN2N_WORK_DIR); SD=$(envval SDEDIT_REPO); AB=$(envval AVATAR_BENCH_REPO); B2D=$(envval BENCH_2D_DIR)
EXP=$(envval BENCH_EXP); SUBJ=$(envval BENCH_SUBJECT)
for v in W SD AB B2D EXP SUBJ; do [[ -n "${!v:-}" ]] || { echo "eval_bake: $v is not set" >&2; exit 1; }; done
W=$(realpath "$W"); SD=$(realpath "$SD")
sd_out=$(cd "$SD" && realpath "$(grep -E '^HOST_OUTPUT_DIR=' .env | tail -1 | cut -d= -f2-)")
SW=/data/output/$(realpath --relative-to="$sd_out" "$W"); XW=/data/2d/$(realpath --relative-to="$(realpath "$B2D")" "$W")
[[ -f "$W/$R/point_cloud_stylized/point_cloud.ply" ]] || { echo "eval_bake: no $W/$R/point_cloud_stylized" >&2; exit 1; }

sdc() { (cd "$SD" && docker compose run --rm "$@"); }
sdc --entrypoint python shell diagnostics/in2n_sheet.py --frames_dir "$SW/$R/renders" \
    --out "$SW/$(dirname "$R")/sheet_$(basename "$R").jpg" --mark "$MARK" > /dev/null 2>&1
sdc --entrypoint python shell scripts/align_with_quads.py --frames_dir "$SW/$R/renders" \
    --quads /data/output/aligned/quads.json --mask_parse_dir /data/output/parse --ref_dir /data/output/aligned \
    --out_dir "$SW/${R}_align" 2>&1 | grep 枚
sdc detect-eyes --input_dir "$SW/${R}_align/aligned" --out "$SW/${R}_align/anime_eyes.json" > /dev/null 2>&1
sdc stroke-eval --runs "$M=$SW/${R}_align" --out "$SW/$R/eval_stroke" --per_image 2>&1 | grep -E "^$M " | cut -c1-120
(
  flock 9
  docker compose run --rm export-bench --overwrite \
      --add_3d "$M=$XW/$R/point_cloud_stylized/point_cloud.ply:$XW/$R/targets" 2>&1 | grep "export-ref\] $M"
  (cd "$AB" && docker compose run --rm metrics eval --config "configs/experiments/$EXP.yaml" \
      --metrics geo_warp,delta_e_lowpass,sharpness,arcface,bake_residual --methods "$M" --subjects "$SUBJ") \
      > "$W/$R/bench_eval.log" 2>&1
) 9> "$W/.bench.lock"
echo "[eval_bake] $M done"
