#!/usr/bin/env bash
# Usage: bash check_rollout_parity.sh REFERENCE_EVALUATOR PARQUET MODEL NEW_OUTPUT [eval flags...]
set -euo pipefail
ref=$1 dataset=$2 model=$3 out=$4
shift 4
mkdir "$out"
args=(--dataset "$dataset" --model-name "$model" --start 33 --end 34 "$@")
python "$ref" "${args[@]}" --output "$out/reference"
for mode in unrecorded recorded; do
  flags=()
  if [[ $mode == unrecorded ]]; then flags+=(--unrecorded); fi
  python -m minisgl_examples.training.image_steering.rollout "${args[@]}" "${flags[@]}" --output "$out/$mode"
  for baseline in "$out/reference/"*.json; do
    name=${baseline##*/}
    case $name in config.json|summary.json) continue ;; esac
    python -m minisgl_examples.training.image_steering.compare_rollouts "$baseline" "$out/$mode/$name"
  done
done
