#!/usr/bin/env bash
# Iterative dataset update (Instruct-NeRF2NeRF style) for the stroke-baking experiment C3.
# One series = ROUNDS rounds; round k (k = 1..ROUNDS):
#   1. sdedit-for-animeface: crop the previous round's renders with the photo quads (scripts/align_with_quads.py)
#      for the views edited this round: the views of schedule rounds 1..k (+ the seed views G if REEDIT_G=1)
#   2. SDEdit them (convert --cond_pt: no strokes / colour mapping; STROKE_R1=1 applies them in round 1)
#   3. paste back onto the previous renders (paste, with the crops' quads.json)
#   4. targets = G (r0/targets, or this round's paste if REEDIT_G=1) + the edited views
#   5. bake onto the previous round's Gaussians (in2n-bake; colour only, geometry in the last round)
#   6. evaluate: sheet, crop + detect-eyes + stroke-eval (sdedit), export-bench --add_3d + avatar-bench eval
#
# Usage (from this repo):  [VAR=value ...] in2n/run_loop.sh
#   RUN        series name, a directory under IN2N_WORK_DIR (required)
#   T0         SDEdit t0_ratio (required)
#   REEDIT_G   1: also re-edit G from the renders every round (default 0: keep r0/targets for G)
#   STROKE_R1  1: round 1 converts with strokes + colour mapping (convert defaults) (default 0)
#   ITERS      bake iterations per round (default 1500);  ROUNDS (default 4; at most the schedule's rounds)
#   START      directory of the round-0 model (point_cloud_stylized/, renders/) under IN2N_WORK_DIR
#              (default r0/bake_coloronly)
#   FROM_ROUND first round to run (default 1; earlier rounds must already exist)
#   SKIP_BENCH 1: skip export-bench + avatar-bench eval
#   G_TARGETS  directory of G's fixed targets under IN2N_WORK_DIR (default r0/targets)
#   EYE_KEEP   1: before pasting, put the eye regions of the SDEdit outputs back to their inputs
#              (detect-eyes on the outputs + sdedit-for-animeface scripts/eye_keep_input.py), so that the
#              per-view anime eyes are not baked; EYE_KEEP_OPTS: extra options of eye_keep_input.py
# Paths come from .env (or the environment): IN2N_WORK_DIR, SDEDIT_REPO, AVATAR_BENCH_REPO, BENCH_2D_DIR,
# BENCH_EXP / BENCH_SUBJECT (avatar-bench configs/experiments/$BENCH_EXP.yaml).
# IN2N_WORK_DIR must lie inside sdedit-for-animeface's HOST_OUTPUT_DIR (/data/output there) and inside
# BENCH_2D_DIR (/data/2d for export-bench). Needs IN2N_WORK_DIR/schedule.json (in2n-bake --schedule_out),
# r0/targets/ (G's targets) and r0/align/masks/ (bake boxes).
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
envval() {  # value from the environment, else from .env
  local v="${!1:-}"
  if [[ -z "$v" && -f .env ]]; then v=$(grep -E "^$1=" .env | tail -1 | cut -d= -f2-); fi
  printf '%s' "$v"
}
W=$(envval IN2N_WORK_DIR); SD=$(envval SDEDIT_REPO); AB=$(envval AVATAR_BENCH_REPO); B2D=$(envval BENCH_2D_DIR)
EXP=$(envval BENCH_EXP); SUBJ=$(envval BENCH_SUBJECT)
for v in W SD AB B2D EXP SUBJ RUN T0; do [[ -n "${!v:-}" ]] || { echo "run_loop: $v is not set" >&2; exit 1; }; done
REEDIT_G=${REEDIT_G:-0}; STROKE_R1=${STROKE_R1:-0}; ITERS=${ITERS:-1500}; ROUNDS=${ROUNDS:-4}
START=${START:-r0/bake_coloronly}; FROM_ROUND=${FROM_ROUND:-1}; SKIP_BENCH=${SKIP_BENCH:-0}
G_TARGETS=${G_TARGETS:-r0/targets}; EYE_KEEP=${EYE_KEEP:-0}; EYE_KEEP_OPTS=${EYE_KEEP_OPTS:-}

W=$(realpath "$W"); SD=$(realpath "$SD")
sd_out=$(cd "$SD" && realpath "$(grep -E '^HOST_OUTPUT_DIR=' .env | tail -1 | cut -d= -f2-)")
rel_sd=$(realpath --relative-to="$sd_out" "$W"); rel_2d=$(realpath --relative-to="$(realpath "$B2D")" "$W")
[[ "$rel_sd" != ..* && "$rel_2d" != ..* ]] || { echo "run_loop: $W is outside $sd_out or $B2D" >&2; exit 1; }
SW=/data/output/$rel_sd   # IN2N_WORK_DIR seen by sdedit-for-animeface
XW=/data/2d/$rel_2d       # ... by export-bench;  /work by in2n-bake

mapfile -t SCHED < <(python3 - "$W/schedule.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(",".join(d["seed"]))
for r in d["rounds"]:
    print(",".join(r))
EOF
)
G=${SCHED[0]}
(( ROUNDS <= ${#SCHED[@]} - 1 )) || { echo "run_loop: schedule.json has only $(( ${#SCHED[@]} - 1 )) rounds" >&2; exit 1; }

sdc() { (cd "$SD" && docker compose run --rm "$@"); }
abc() { (cd "$AB" && docker compose run --rm "$@"); }
log() { echo "[run_loop $RUN $(date +%H:%M:%S)] $*"; }
LOCK="$W/.bench.lock"   # export-bench / avatar-bench eval write shared files; one series at a time

mkdir -p "$W/$RUN"
cat > "$W/$RUN/run.json" <<EOF
{"run": "$RUN", "t0": $T0, "reedit_g": $REEDIT_G, "stroke_r1": $STROKE_R1, "iters": $ITERS, "rounds": $ROUNDS,
 "start": "$START", "seed_views": "$G", "g_targets": "$G_TARGETS", "eye_keep": $EYE_KEEP,
 "eye_keep_opts": "$EYE_KEEP_OPTS"}
EOF

edited=""
for (( k = 1; k <= ROUNDS; k++ )); do
  edited=${edited:+$edited,}${SCHED[$k]}
  (( k < FROM_ROUND )) && continue
  R=$RUN/r$k
  if (( k == 1 )); then P=$START; else P=$RUN/r$((k - 1))/bake; fi
  names=$edited; (( REEDIT_G )) && names=$G,$names
  log "round $k: edit $(tr ',' '\n' <<<"$names" | wc -l) views from $P"
  rm -rf "${W:?}/$R"; mkdir -p "$W/$R"

  # 1-3. crop, SDEdit, paste back (sdedit-for-animeface)
  sdc --entrypoint python shell scripts/align_with_quads.py --frames_dir "$SW/$P/renders" \
      --quads /data/output/aligned/quads.json --names "$names" --out_dir "$SW/$R/align" 2>&1 | grep 枚
  if (( k == 1 && STROKE_R1 )); then
    conv=(--base_samples "$SW/$R/align/aligned" --stroke_parse_dir /data/output/parse)
  else
    conv=(--cond_pt "$SW/$R/align/cond.pt" --color_transfer none)
  fi
  sdc convert "${conv[@]}" --t0_ratio "$T0" --out_dir "$SW/$R/convert" > "$W/$R/convert.log" 2>&1
  run=convert
  if (( EYE_KEEP )); then
    sdc detect-eyes --input_dir "$SW/$R/convert/samples" --out "$SW/$R/convert/anime_eyes.json" \
        > "$W/$R/detect_eyes_convert.log" 2>&1
    # shellcheck disable=SC2086
    sdc --entrypoint python shell scripts/eye_keep_input.py --run_dir "$SW/$R/convert" \
        --input_dir "$SW/$R/align/aligned" --eyes_json "$SW/$R/convert/anime_eyes.json" \
        --out_dir "$SW/$R/eyekeep" $EYE_KEEP_OPTS 2>&1 | grep 枚
    run=eyekeep
  fi
  sdc paste --run_dir "$SW/$R/$run" --frames_dir "$SW/$P/renders" --quads "$SW/$R/align/quads.json" \
      --out_dir "$SW/$R/pasted" > "$W/$R/paste.log" 2>&1

  # 4. targets
  mkdir -p "$W/$R/targets"
  for v in ${G//,/ }; do
    if (( REEDIT_G )); then cp "$W/$R/pasted/$v.png" "$W/$R/targets/"; else cp "$W/$G_TARGETS/$v.png" "$W/$R/targets/"; fi
  done
  for v in ${edited//,/ }; do cp "$W/$R/pasted/$v.png" "$W/$R/targets/"; done

  # 5. bake (colour only until the last round)
  geo=(--no-bake_geometry); (( k == ROUNDS )) && geo=()
  docker compose run --rm in2n-bake --init_ply "/work/$P/point_cloud_stylized/point_cloud.ply" \
      --out_dir "/work/$R/bake" --targets_dir "/work/$R/targets" --masks_dir /work/r0/align/masks \
      --views "$G,$edited" --style_iterations "$ITERS" "${geo[@]}" 2>&1 | tr '\r' '\n' > "$W/$R/bake.log"
  grep -q "wrote" "$W/$R/bake.log" || { log "bake failed (see $W/$R/bake.log)"; exit 1; }

  # 6. evaluation
  sdc --entrypoint python shell diagnostics/in2n_sheet.py --frames_dir "$SW/$R/bake/renders" \
      --out "$SW/$RUN/sheet_r$k.jpg" --mark "$G,$edited" > /dev/null
  sdc --entrypoint python shell scripts/align_with_quads.py --frames_dir "$SW/$R/bake/renders" \
      --quads /data/output/aligned/quads.json --mask_parse_dir /data/output/parse --ref_dir /data/output/aligned \
      --out_dir "$SW/$R/bake_align" 2>&1 | grep 枚
  sdc detect-eyes --input_dir "$SW/$R/bake_align/aligned" --out "$SW/$R/bake_align/anime_eyes.json" \
      > "$W/$R/detect_eyes.log" 2>&1
  sdc stroke-eval --runs "$RUN-r$k=$SW/$R/bake_align" --out "$SW/$R/eval_stroke" --per_image \
      > "$W/$R/stroke_eval.log" 2>&1
  if (( ! SKIP_BENCH )); then
    m=SD3D-$RUN-r$k
    (
      flock 9
      docker compose run --rm export-bench --overwrite \
          --add_3d "$m=$XW/$R/bake/point_cloud_stylized/point_cloud.ply:$XW/$R/bake/targets" 2>&1 | grep export-ref
      abc metrics eval --config "configs/experiments/$EXP.yaml" \
          --metrics geo_warp,delta_e_lowpass,sharpness,arcface,bake_residual --methods "$m" --subjects "$SUBJ" \
          > "$W/$R/bench_eval.log" 2>&1
    ) 9> "$LOCK"
  fi
  log "round $k done"
done
log "finished"
