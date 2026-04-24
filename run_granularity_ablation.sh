#!/bin/bash
# ============================================================
# run_granularity_ablation.sh
# Run all granularity x aggregation combinations for all models.
# This script generates the core thesis results table (Chapter 5).
#
# Four granularity levels: document, paragraph, sentence, token
# Three aggregation strategies: max, mean, topk_mean
# Three models: mBERT, DeBERTa-v3, Legal-BERT
#
# Paragraph and document levels only use max aggregation because
# they produce a single segment per candidate — mean and topk_mean
# are identical to max in that case.
#
# Run from the repository root on the server:
#   CUDA_VISIBLE_DEVICES=0 bash run_granularity_ablation.sh
#
# Run in background (recommended):
#   nohup CUDA_VISIBLE_DEVICES=0 bash run_granularity_ablation.sh \
#     > task2_clde/logs/experiments/granularity_ablation.log 2>&1 &
#
# Check progress:
#   tail -f task2_clde/logs/experiments/granularity_ablation.log
#
# Prerequisites: models must already be trained.
#   Run run_all_models.sh first, or train individually with
#   train_classifier.py before running this script.
# ============================================================

export TOKENIZERS_PARALLELISM=false

# Use a local tmp directory to avoid filling shared /tmp on the server
export TMPDIR="$(cd "$(dirname "$0")" && pwd)/tmp"
mkdir -p "$TMPDIR"

# Resolve the repository root from the script location
PROJECT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT"

mkdir -p task2_clde/logs/experiments

echo "================================================"
echo "Granularity Ablation — COLIEE 2026 Task 2"
echo "Started: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo 'CPU only')"
echo "Project: $PROJECT"
echo "================================================"
echo ""
echo "Granularity levels: document | paragraph | sentence | token"
echo "Aggregation methods: max | mean | topk_mean (top-2 and top-3)"
echo "Models: mBERT | DeBERTa-v3 | Legal-BERT"
echo ""

# Models to evaluate — path:short_name pairs
# Models must already exist in task2_clde/models/ before running this script
MODELS=(
  "task2_clde/models/mbert:mbert"
  "task2_clde/models/deberta:deberta"
  "task2_clde/models/legalbert:legalbert"
)

GRANULARITIES=("document" "paragraph" "sentence" "token")
AGGREGATIONS=("max" "mean" "topk_mean")

# ---- Run all granularity x aggregation combinations ----
for MODEL_ENTRY in "${MODELS[@]}"; do
  MODEL_PATH="${MODEL_ENTRY%%:*}"
  MODEL_NAME="${MODEL_ENTRY##*:}"

  # Skip if model directory does not exist
  if [ ! -d "$MODEL_PATH" ]; then
    echo "WARNING: Model not found at $MODEL_PATH — skipping $MODEL_NAME"
    echo "Run train_classifier.py to train this model first."
    continue
  fi

  echo ""
  echo "========================================"
  echo "Model: $MODEL_NAME"
  echo "========================================"

  for GRAN in "${GRANULARITIES[@]}"; do

    if [ "$GRAN" == "paragraph" ] || [ "$GRAN" == "document" ]; then
      # Paragraph and document produce one segment per candidate so only
      # max aggregation is needed — mean and topk_mean are identical
      echo ""
      echo "--- $MODEL_NAME | granularity=$GRAN ---"

      python3 -m task2_clde.src.run_classifier \
        --model "$MODEL_PATH" \
        --split test --task task2 \
        --granularity "$GRAN" \
        --aggregation max \
        2>&1 | tee task2_clde/logs/experiments/${MODEL_NAME}_${GRAN}_max_bm25.log

      python3 -m task2_clde.src.run_classifier \
        --model "$MODEL_PATH" \
        --split test --task task2 \
        --granularity "$GRAN" \
        --aggregation max \
        --no_bm25 \
        2>&1 | tee task2_clde/logs/experiments/${MODEL_NAME}_${GRAN}_max_nobm25.log

    else
      # Sentence and token levels test all three aggregation strategies
      # topk_mean is tested at k=2 and k=3 to find the optimal k
      for AGG in "${AGGREGATIONS[@]}"; do
        echo ""
        echo "--- $MODEL_NAME | granularity=$GRAN | aggregation=$AGG ---"

        if [ "$AGG" == "topk_mean" ]; then
          for K in 2 3; do
            python3 -m task2_clde.src.run_classifier \
              --model "$MODEL_PATH" \
              --split test --task task2 \
              --granularity "$GRAN" \
              --aggregation "$AGG" \
              --topk "$K" \
              2>&1 | tee task2_clde/logs/experiments/${MODEL_NAME}_${GRAN}_${AGG}_top${K}_bm25.log

            python3 -m task2_clde.src.run_classifier \
              --model "$MODEL_PATH" \
              --split test --task task2 \
              --granularity "$GRAN" \
              --aggregation "$AGG" \
              --topk "$K" \
              --no_bm25 \
              2>&1 | tee task2_clde/logs/experiments/${MODEL_NAME}_${GRAN}_${AGG}_top${K}_nobm25.log
          done
        else
          python3 -m task2_clde.src.run_classifier \
            --model "$MODEL_PATH" \
            --split test --task task2 \
            --granularity "$GRAN" \
            --aggregation "$AGG" \
            2>&1 | tee task2_clde/logs/experiments/${MODEL_NAME}_${GRAN}_${AGG}_bm25.log

          python3 -m task2_clde.src.run_classifier \
            --model "$MODEL_PATH" \
            --split test --task task2 \
            --granularity "$GRAN" \
            --aggregation "$AGG" \
            --no_bm25 \
            2>&1 | tee task2_clde/logs/experiments/${MODEL_NAME}_${GRAN}_${AGG}_nobm25.log
        fi
      done
    fi
  done

  echo ""
  echo "$MODEL_NAME complete: $(date)"
done

# ---- Print summary table from log files ----
echo ""
echo "================================================"
echo "RESULTS SUMMARY"
echo "================================================"
echo ""
printf "%-12s %-10s %-12s %-8s %-8s\n" "Model" "Granularity" "Aggregation" "F1@1" "Pipeline"
printf "%-12s %-10s %-12s %-8s %-8s\n" "-----" "-----------" "-----------" "----" "--------"

for LOG in task2_clde/logs/experiments/*_bm25.log; do
  [ -f "$LOG" ] || continue
  MODEL=$(basename "$LOG" | cut -d'_' -f1)
  F1=$(grep "@1:" "$LOG" 2>/dev/null | tail -1 | grep -o "F1=[0-9.]*" | cut -d= -f2)
  GRAN=$(basename "$LOG" | grep -o "document\|paragraph\|sentence\|token" | head -1)
  AGG=$(basename "$LOG" | grep -o "max\|mean\|topk_mean" | head -1)
  if [ -n "$F1" ]; then
    printf "%-12s %-10s %-12s %-8s %-8s\n" "$MODEL" "$GRAN" "$AGG" "$F1" "BM25"
  fi
done

echo ""
echo "================================================"
echo "All done: $(date)"
echo "================================================"