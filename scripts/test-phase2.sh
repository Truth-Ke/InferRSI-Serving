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
  peer)
    worker=$2
    "$python_bin" -m inferrsi_serving.eager.scripts.make_report \
      --inventory "$worker/op_inventory.json" --attribution "$worker"/attribution/*.json \
      --peer-review "$worker/peer.json" --out "$worker/PEER.md"
    ;;
  review)
    worker=$2
    "$python_bin" -m inferrsi_serving.eager.scripts.make_report \
      --inventory "$worker/op_inventory.json" --attribution "$worker"/attribution/*.json \
      --peer-review "$3" --lead-review "$4" --out "$worker/REPORT.md"
    ;;
  live)
    shift
    "$python_bin" -m inferrsi_serving profile "$@"
    ;;
  "") ;;
  *) echo "Use replay OUTPUT TRACE..., peer WORKER, review WORKER PEER LEAD or live --task TASK --candidate CANDIDATE --output DIR" >&2; exit 2 ;;
esac
