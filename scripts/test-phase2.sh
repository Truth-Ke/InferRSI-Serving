#!/usr/bin/env bash
# Local regression, optional saved traces and optional live capture in the target container.
set -euo pipefail
python_bin=${PYTHON:-python3}
"$python_bin" -m unittest discover -s tests
case ${1:-} in
  replay)
    shift
    output=$1
    shift
    "$python_bin" -m inferrsi_serving.eager.scripts.parse_trace "$@" --out-dir "$output" --top 0
    "$python_bin" -m inferrsi_serving.eager.scripts.make_report \
      --inventory "$output/op_inventory.json" --out "$output/REPORT.md"
    ;;
  live)
    shift
    "$python_bin" -m inferrsi_serving profile "$@"
    ;;
  "") ;;
  *) echo "Use replay OUTPUT TRACE... or live --task TASK --candidate CANDIDATE --output DIR" >&2; exit 2 ;;
esac
