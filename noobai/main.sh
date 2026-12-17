#!/usr/bin/env bash
# img2img / img2img + ControlNet をディレクトリ単位でまとめて実行する
#
# 使い方（コンテナ内の /workspace で）:
#   bash main.sh -i input/renders -o output/i2i              # ControlNet なし
#   bash main.sh -i input/renders -o output/i2i_cn -c on     # ControlNet あり
#   bash main.sh -i input/renders -o output/x -c on -- --strength 0.9   # -- 以降は Python にそのまま渡す
set -euo pipefail

INPUT_DIR="input/renders"
OUTPUT_DIR="output"
CONTROLNET="off"

usage() {
  cat <<EOF
Usage: $(basename "$0") [-i INPUT_DIR] [-o OUTPUT_DIR] [-c on|off] [-- Python への追加引数]
  -i  入力ディレクトリ       (default: ${INPUT_DIR})
  -o  出力ディレクトリ       (default: ${OUTPUT_DIR})
  -c  ControlNet を使うか    on / off (default: ${CONTROLNET})
  -h  このヘルプを表示
EOF
}

# ---- オプション解析 ----
while getopts "i:o:c:h" opt; do
  case "$opt" in
    i) INPUT_DIR="$OPTARG" ;;
    o) OUTPUT_DIR="$OPTARG" ;;
    c) CONTROLNET="$OPTARG" ;;
    h) usage; exit 0 ;;
    *) usage >&2; exit 1 ;;
  esac
done
shift $((OPTIND - 1))          # 残り（-- 以降）は Python に渡す

# ---- ControlNet の有無で実行スクリプトを切り替え ----
case "$CONTROLNET" in
  on)  SCRIPT="scripts/img2img_with_controlnet.py" ;;
  off) SCRIPT="scripts/img2img.py" ;;
  *)   echo "エラー: -c には on か off を指定してください（指定値: $CONTROLNET）" >&2; exit 1 ;;
esac

# ---- 入力チェック ----
[[ -d "$INPUT_DIR" ]] || { echo "エラー: 入力ディレクトリがありません: $INPUT_DIR" >&2; exit 1; }

shopt -s nullglob nocaseglob
images=("$INPUT_DIR"/*.{png,jpg,jpeg,webp})
shopt -u nullglob nocaseglob
(( ${#images[@]} > 0 )) || { echo "エラー: $INPUT_DIR に画像がありません" >&2; exit 1; }

mkdir -p "$OUTPUT_DIR"
LOG="$OUTPUT_DIR/run_$(date +%Y%m%d_%H%M%S).log"

# ---- 実行 ----
echo "スクリプト : $SCRIPT"
echo "ControlNet : $CONTROLNET"
echo "入力       : $INPUT_DIR (${#images[@]} 枚)"
echo "出力       : $OUTPUT_DIR"
echo "ログ       : $LOG"

python "$SCRIPT" --input "$INPUT_DIR" --output "$OUTPUT_DIR" "$@" 2>&1 | tee "$LOG"