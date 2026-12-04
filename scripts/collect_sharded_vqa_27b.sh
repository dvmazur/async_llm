#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/collect_sharded_vqa_27b.sh OUTPUT_DIR [rollout options]

Record seven Qwen3.5-27B rollouts per sharded VQA row across the selected CUDA GPUs.
Each position K (0, 16, 32, 64, 128, 256, 512) gets OUTPUT_DIR/k_K/<sample-id>.json.
K counts generated thinker tokens. At K=0 generation starts with the corrected image.
OUTPUT_DIR must be new. With an explicit --k-steps K, record just that position
and write <sample-id>.json directly to OUTPUT_DIR.

  CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/collect_sharded_vqa_27b.sh training_runs/27b
  CUDA_VISIBLE_DEVICES=0 scripts/collect_sharded_vqa_27b.sh training_runs/smoke --end 1
  CUDA_VISIBLE_DEVICES=0 scripts/collect_sharded_vqa_27b.sh training_runs/smoke64 --end 1 --k-steps 64

Choose GPUs on one machine with CUDA_VISIBLE_DEVICES (default: 0). Each GPU
loads a full model and pulls jobs until the shared work list is exhausted.
--distributed-port sets the first port; each worker uses the next port.

Set DATASET to a local copy of the pinned Parquet and MODEL_PATH to a local
model snapshot to reuse existing files. Otherwise the pinned artifacts are
resolved through the Hugging Face cache. PYTHON selects the project interpreter.
Rollout options include --start (inclusive), --end (exclusive), --k-steps,
--budget (per stream), --kv-tokens, --seed and --distributed-port.
EOF
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi
if [[ $# == 0 || -z $1 || $1 == -* ]]; then
  usage >&2
  exit 2
fi
output=$1
shift
if [[ -e "$output" || -L "$output" ]]; then
  echo "Output already exists: $output" >&2
  exit 1
fi

root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/scripts:$root/python${PYTHONPATH:+:$PYTHONPATH}"
python=${PYTHON:-"$root/.venv/bin/python"}
if [[ -z ${PYTHON:-} && ! -x "$python" ]]; then
  python=python3
fi

dataset=${DATASET:-}
if [[ -z "$dataset" ]]; then
  dataset=$("$python" - <<'PY'
from huggingface_hub import hf_hub_download
from minisgl_examples.training.image_steering.dataset import DATASET_FILE, DATASET_REPO, DATASET_REVISION

print(hf_hub_download(DATASET_REPO, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION))
PY
)
fi
if [[ ! -f "$dataset" ]]; then
  echo "Parquet file does not exist: $dataset" >&2
  exit 1
fi

model=${MODEL_PATH:-}
if [[ -z "$model" ]]; then
  model=$("$python" - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download("Qwen/Qwen3.5-27B", revision="81a287ca484a5e71148f5beb7f367bb5286d70f9"))
PY
)
fi
if [[ ! -d "$model" ]]; then
  echo "Model snapshot directory does not exist: $model" >&2
  exit 1
fi

exec "$python" -u -m minisgl_examples.training.image_steering.collect \
  --dataset "$dataset" --model-name "$model" --kv-tokens 40960 "$@" --output "$output"
