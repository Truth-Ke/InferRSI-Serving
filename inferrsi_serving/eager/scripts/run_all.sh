#!/usr/bin/env bash
# End-to-end driver: launch eager server -> capture prefill+decode -> parse ->
# optional A/B diff -> optional env-gate scan -> report.
#
# Everything is parameterised; nothing here is model-specific.
#
# Required:
#   MODEL=/path/to/model OUT=/path/to/run_dir
# Optional:
#   PYTHON=python3              interpreter that can run sglang.launch_server
#   GPU=0                       CUDA_VISIBLE_DEVICES
#   PORT=30000                  baseline port
#   TP=1 MEM_FRACTION=0.85
#   NUM_STEPS=4                 steps captured per stage
#   PROMPT_REPS=120 MAX_NEW_TOKENS=8
#   BASE_ENV="K=V K2=V2"        env overrides for the baseline server
#   VARIANT_ENV="K=V"           env overrides for the A/B server (enables diff)
#   VARIANT_PORT=30001
#   ENV_VAR=SGLANG_FOO ENV_IDS="1 2"          env var to scan statically
#   SRC_ROOT=/path/to/sglang    source tree to scan
#   DEFAULTS_FILE=$SRC_ROOT/srt/environ.py
#   SKIP_VARIANT=1              only capture the baseline
#
# Example:
#   MODEL=/model2/Qwen3-8B OUT=runs/qwen3 GPU=0 PORT=30000 \
#   VARIANT_ENV="SGLANG_FORCE_FUSED_OP_BACKEND=torch" \
#   ENV_VAR=SGLANG_FORCE_FUSED_OP_BACKEND ENV_IDS="1" SRC_ROOT=/opt/conda/.../sglang \
#   bash scripts/run_all.sh
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python3}
MODEL=${MODEL:?set MODEL}
OUT=${OUT:?set OUT}
GPU=${GPU:-0}
PORT=${PORT:-30000}
VARIANT_PORT=${VARIANT_PORT:-$((PORT + 1))}
TP=${TP:-1}
MEM_FRACTION=${MEM_FRACTION:-0.85}
NUM_STEPS=${NUM_STEPS:-4}
PROMPT_REPS=${PROMPT_REPS:-120}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-8}
PARSE_RANK=${PARSE_RANK-0}   # rank-0 trace is representative; set empty to merge all
BASE_ENV=${BASE_ENV:-}
VARIANT_ENV=${VARIANT_ENV:-}
SKIP_VARIANT=${SKIP_VARIANT:-0}
RANK_ARG=()
if [ -n "$PARSE_RANK" ]; then RANK_ARG=(--rank "$PARSE_RANK"); fi

mkdir -p "$OUT"
BASE_DIR="$OUT/base"; VAR_DIR="$OUT/variant"
# Each run gets a fresh directory; only paths inside OUT are touched.
mkdir "$BASE_DIR" "$VAR_DIR"

launch() { # dir port extra_env
  local dir=$1 port=$2 extra=$3
  local env_args=()
  for kv in $extra; do env_args+=(--env "$kv"); done
  "$PYTHON" "$HERE/launch_eager.py" --model-path "$MODEL" --gpu "$GPU" \
    --port "$port" --tp "$TP" --mem-fraction-static "$MEM_FRACTION" \
    --out-dir "$dir" "${env_args[@]}" --wait 900
}

capture() { # dir port pid
  "$PYTHON" "$HERE/capture_eager.py" --base-url "http://127.0.0.1:$2" \
    --out-dir "$1/traces" --profile-id "$3" --num-steps "$NUM_STEPS" \
    --prompt-reps "$PROMPT_REPS" --max-new-tokens "$MAX_NEW_TOKENS" --wait-ready 60
}

active_dir=""
cleanup() {
  if [ -n "$active_dir" ]; then
    "$PYTHON" "$HERE/launch_eager.py" --out-dir "$active_dir" --stop
  fi
}
trap cleanup EXIT
echo "== baseline: $MODEL on GPU $GPU port $PORT =="
active_dir="$BASE_DIR"
launch "$BASE_DIR" "$PORT" "$BASE_ENV"
capture "$BASE_DIR" "$PORT" base
cleanup
active_dir=""
sleep 5  # let the GPU allocator release before the variant starts

"$PYTHON" "$HERE/parse_trace.py" "$BASE_DIR"/traces/*.trace.json.gz "${RANK_ARG[@]}" --out-dir "$BASE_DIR/inventory"

DIFF_ARG=()
if [ "$SKIP_VARIANT" != "1" ] && [ -n "$VARIANT_ENV" ]; then
  echo "== variant: $VARIANT_ENV on port $VARIANT_PORT =="
  active_dir="$VAR_DIR"
  launch "$VAR_DIR" "$VARIANT_PORT" "$VARIANT_ENV"
  capture "$VAR_DIR" "$VARIANT_PORT" variant
  cleanup
  active_dir=""
  "$PYTHON" "$HERE/parse_trace.py" "$VAR_DIR"/traces/*.trace.json.gz "${RANK_ARG[@]}" --out-dir "$VAR_DIR/inventory"
  "$PYTHON" "$HERE/diff_inventory.py" --baseline "$BASE_DIR/inventory/op_inventory.csv" \
    --variant "$VAR_DIR/inventory/op_inventory.csv" --level code --out "$OUT/diff"
  DIFF_ARG=(--diff "$OUT/diff/diff.json")
fi

ENV_ARG=()
if [ -n "${ENV_VAR:-}" ] && [ -n "${SRC_ROOT:-}" ]; then
  read -ra ids <<< "${ENV_IDS:?set ENV_IDS to observed baseline IDs}"
  "$PYTHON" "$HERE/scan_env_gates.py" --inventory "$BASE_DIR/inventory/op_inventory.json" --ids "${ids[@]}" \
    --env-var "$ENV_VAR" --source-root "$SRC_ROOT" \
    --defaults-file "${DEFAULTS_FILE:-}" --out "$OUT/env_gates"
  ENV_ARG=(--env-report "$OUT/env_gates/env_gates.json")
fi

"$PYTHON" "$HERE/make_report.py" --inventory "$BASE_DIR/inventory/op_inventory.json" \
  "${DIFF_ARG[@]}" "${ENV_ARG[@]}" --title "Eager op inventory: $(basename "$MODEL")" \
  --out "$OUT/REPORT.md"
echo "done: $OUT/REPORT.md"