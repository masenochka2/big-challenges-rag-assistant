#!/usr/bin/env bash
# Required: paths to pinned Experiment 01 files and downloaded artifacts.
set -euo pipefail
: "${EXPERIMENT01:?set EXPERIMENT01 to Experiment 01 source directory}"
: "${KB:?set KB to pinned knowledge base file}"
: "${DATASET:?set DATASET to pinned retrieval JSONL}"
: "${INT8_MODELS:?set INT8_MODELS to int8 model directory}"
: "${FP32_MODELS:?set FP32_MODELS to fp32 model directory}"
here="$(cd "$(dirname "$0")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
common=(--experiment01 "$EXPERIMENT01" --kb "$KB" --dataset "$DATASET" --output "$here/results" --repeats 2)
mkdir -p "$here/results"
for model in bm25 minilm e5_large; do
  precisions=(int8 fp32)
  [[ "$model" != bm25 ]] || precisions=(none)
  for precision in "${precisions[@]}"; do
    case "$precision" in
      fp32) dir="$FP32_MODELS";;
      int8) dir="$INT8_MODELS";;
      none) dir=.;;
    esac
    python -u "$here/compare.py" "${common[@]}" --model "$model" --precision "$precision" --model-dir "$dir" >"$here/results/${model}_${precision}.log" 2>&1
  done
done
python "$here/summarize.py"
