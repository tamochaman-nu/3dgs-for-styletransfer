#!/usr/bin/env bash
# Entry point of the `eye-decal` service (see eye_decal.py).
#
#   docker compose run --rm eye-decal [NAME] [extra eye_decal.py options] [-- extra ilvr_sample_eye.py options]
#
# Input: $EYE_DECAL_INPUT_DIR (mounted at /data/eye_in), a crop_parts.py --mask
#        --split_eye_sides output: eye_{l,r}_masked/<name>.png and eye_{l,r}_mask/<name>.png,
#        and optionally parts.jsonl (recorded into decals.json when present).
#        For the default (non-split) layout, give --masked /data/eye_in/eye_masked
#        --mask /data/eye_in/eye_mask as extra options.
# Output: ./output/eye_decal/NAME (default NAME: $EYE_DECAL_NAME).
# Checkpoints: $EYE_DDPM_DIR (mounted at /ckpt); file names $EYE_DDPM_L / $EYE_DDPM_R.
# Extra options given here are appended and override the defaults.
set -euo pipefail

name="${EYE_DECAL_NAME:-default}"
if [[ $# -gt 0 && "$1" != -* ]]; then name="$1"; shift; fi

parts=()
if [[ -f /data/eye_in/parts.jsonl ]]; then parts=(--parts_jsonl /data/eye_in/parts.jsonl); fi

for f in "${EYE_DDPM_L}" "${EYE_DDPM_R}"; do
    if [[ ! -f "/ckpt/${f}" ]]; then
        echo "[eye-decal] /ckpt/${f} not found: set EYE_DDPM_DIR (and EYE_DDPM_L / EYE_DDPM_R) in .env." >&2
        exit 1
    fi
done

exec python /workspace/eye_decal.py \
    --ilvr_root /app \
    --model_path_l "/ckpt/${EYE_DDPM_L}" \
    --model_path_r "/ckpt/${EYE_DDPM_R}" \
    --masked "/data/eye_in/eye_{side}_masked" \
    --mask "/data/eye_in/eye_{side}_mask" \
    --out_dir "/workspace/output/eye_decal/${name}" \
    --seeds "${EYE_DECAL_SEEDS}" \
    "${parts[@]}" \
    "$@"
