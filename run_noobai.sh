#!/usr/bin/env bash
# NoobAI-XL でアニメ調に変換した各視点を 3DGS に焼き込む（STYLE_TRANSFER.md「NoobAI」）。
#
#   Stage A  style-transfer: レンダリング → renders/, renders_alpha/, renders/face_boxes.json
#   Stage B  noobai:         顔クロップを変換 → noobai/<cond>/（条件ごと）
#   Stage C  style-transfer: 条件ごとに焼き込み → bakes/<cond>/、評価 → bakes/<cond>/eval.json
#
# 例:
#   ./run_noobai.sh -r sample03-noobai -f sample03-27243460 \
#       -p '1girl, solo, portrait, face, simple background, white background'
#   ./run_noobai.sh -r sample03-noobai -s render,stylize -p '...' -- \
#       --every 10 --strength 0.5 0.7 0.9 --cn-scale 0.3 0.6 0.9
#   # 反復更新: 前回の焼き込み結果をレンダリングして、低い strength で変換・焼き込みし直す
#   ./run_noobai.sh -r sample03-iter2 -f sample03-iter1 -k 's0.4_c0.9' -p '...' \
#       -i ../sample03-iter1/bakes/s0.4_c0.9/point_cloud_stylized/point_cloud.ply -- --strength 0.4 --cn-scale 0.9
set -euo pipefail
cd "$(dirname "$0")"

RUN=""
FROM_RUN=""
STAGES="render,stylize,bake"
PROMPT=""
STAGE_A_CONFIG="configs/style_transfer/noobai.yml"
# 再構成に関わる引数。Stage A と C で同じ値を使う（違うと Stage C の verify_renders で止まる）。
RECON_ARGS="--skip_colmap --skip_training --face_only"
BAKE_ARGS=""
BAKE_CONDS="*"
INIT_PLY=""

usage() {
  cat <<EOF
Usage: $(basename "$0") -r RUN [-f FROM_RUN] [-s STAGES] [-p PROMPT] [options] [-- stylize_3dgs.py への追加引数]
  -r RUN         出力するラン名（output/RUN）
  -f FROM_RUN    再構成を流用する既存のラン。colmap/ point_cloud/ cameras.json cfg_args exposure.json を
                 output/RUN にコピーする（RUN がまだないときだけ）
  -s STAGES      render,stylize,bake の組み合わせ（既定: ${STAGES}）
  -p PROMPT      NoobAI のプロンプト（stylize のとき必須。被写体に合わせて 1boy / 1girl を指定）
  -c CONFIG      Stage A の style config（既定: ${STAGE_A_CONFIG}）
  -a ARGS        Stage A・C 共通の再構成の引数（既定: '${RECON_ARGS}'）
  -B ARGS        Stage C だけに渡す引数（例: '--style_iterations 5000'）
  -k GLOB        焼き込む条件を絞る（noobai/ 以下のディレクトリ名、既定: '${BAKE_CONDS}'）
  -i PLY         Stage A・C で読み込むガウシアンをこの点群に置き換える（output/RUN からの相対パス。
                 前回の焼き込み結果を渡すと反復更新になる。style_transfer.py --init_ply）
  -h             このヘルプ
EOF
}

while getopts "r:f:s:p:c:a:B:k:i:h" opt; do
  case "$opt" in
    r) RUN="$OPTARG" ;;
    f) FROM_RUN="$OPTARG" ;;
    s) STAGES="$OPTARG" ;;
    p) PROMPT="$OPTARG" ;;
    c) STAGE_A_CONFIG="$OPTARG" ;;
    a) RECON_ARGS="$OPTARG" ;;
    B) BAKE_ARGS="$OPTARG" ;;
    k) BAKE_CONDS="$OPTARG" ;;
    i) INIT_PLY="$OPTARG" ;;
    h) usage; exit 0 ;;
    *) usage >&2; exit 1 ;;
  esac
done
shift $((OPTIND - 1))

[[ -n "$RUN" ]] || { usage >&2; exit 1; }
for s in ${STAGES//,/ }; do
  [[ "$s" =~ ^(render|stylize|bake)$ ]] || { echo "エラー: -s に不明なステージ: $s" >&2; exit 1; }
done
has_stage() { [[ ",$STAGES," == *",$1,"* ]]; }
if has_stage stylize && [[ -z "$PROMPT" ]]; then
  echo "エラー: stylize には -p でプロンプトを指定してください（1boy / 1girl の付け間違いを防ぐため必須）" >&2
  exit 1
fi

RUN_DIR="output/$RUN"
LOG="$RUN_DIR/run_noobai.log"
# noobai コンテナはホストのユーザーで動かし、ホストのユーザーが作ったラン用ディレクトリに書き込む。
export HOST_UID HOST_GID GIT_COMMIT
HOST_UID=$(id -u)
HOST_GID=$(id -g)
GIT_COMMIT=$(git describe --always --dirty 2>/dev/null || true)

# ---- 0. 準備（ホストのユーザーで作るので、noobai コンテナから書き込める） ----
if [[ ! -d "$RUN_DIR" ]]; then
  mkdir -p "$RUN_DIR"
  if [[ -n "$FROM_RUN" ]]; then
    for item in colmap point_cloud cameras.json cfg_args exposure.json; do
      [[ -e "output/$FROM_RUN/$item" ]] && cp -r "output/$FROM_RUN/$item" "$RUN_DIR/"
    done
  fi
elif [[ -n "$FROM_RUN" ]]; then
  echo "注意: $RUN_DIR は既にあるので -f $FROM_RUN からはコピーしません"
fi
if [[ -n "$INIT_PLY" ]]; then
  [[ -f "$RUN_DIR/$INIT_PLY" ]] || { echo "エラー: $RUN_DIR/$INIT_PLY がありません" >&2; exit 1; }
  RECON_ARGS="$RECON_ARGS --init_ply $INIT_PLY"
fi
if has_stage stylize && [[ ! -w "$RUN_DIR" ]]; then
  echo "エラー: $RUN_DIR に書き込めません（所有者: $(stat -c %U "$RUN_DIR")）。noobai コンテナは $(id -un) として" \
       "noobai/ を作るので、ラン用ディレクトリはホストのユーザーの所有にしてください" >&2
  exit 1
fi

stage() {  # stage NAME command...
  local name="$1"; shift
  echo "[$(date '+%F %T')] $name 開始: $*" | tee -a "$LOG"
  local t0=$SECONDS
  "$@" 2>&1 | tee -a "$LOG"
  echo "[$(date '+%F %T')] $name 終了（$((SECONDS - t0)) 秒）" | tee -a "$LOG"
}

# shellcheck disable=SC2086  # RECON_ARGS / BAKE_ARGS は意図的に単語分割する
if has_stage render; then
  stage "Stage A (render)" docker compose run --rm -T style-transfer \
    --output_dir "/workspace/output/$RUN" $RECON_ARGS \
    --style_config "/workspace/$STAGE_A_CONFIG" --stop_after_render
fi

if has_stage stylize; then
  stage "Stage B (stylize)" docker compose run --rm -T noobai \
    python scripts/stylize_3dgs.py --run "/data/3dgs/$RUN" --prompt "$PROMPT" "$@"
fi

if has_stage bake; then
  shopt -s nullglob
  configs=("$RUN_DIR"/noobai/$BAKE_CONDS/style_config.yml)
  shopt -u nullglob
  (( ${#configs[@]} > 0 )) || { echo "エラー: $RUN_DIR/noobai/$BAKE_CONDS/style_config.yml がありません" >&2; exit 1; }
  for cfg in "${configs[@]}"; do
    cond=$(basename "$(dirname "$cfg")")
    stage "Stage C (bake $cond)" docker compose run --rm -T style-transfer \
      --output_dir "/workspace/output/$RUN" $RECON_ARGS \
      --style_config "/workspace/output/$RUN/noobai/$cond/style_config.yml" \
      --bake_out_subdir "$cond" $BAKE_ARGS
    stage "評価 ($cond)" docker compose run --rm -T --entrypoint python3 style-transfer \
      tools/eval_bake.py --run "/workspace/output/$RUN" --cond "$cond"
  done
fi
echo "完了: $RUN_DIR（ログ: $LOG）"
