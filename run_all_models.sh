#!/bin/bash
# ============================================================
# run_all_models.sh
# Train and evaluate all cross-encoder models for COLIEE 2026 Task 2.
#
# Runs the full pipeline in sequence:
#   Stage 1: BM25 retrieval (train and test)
#   Stage 2: Fine-tune and evaluate each cross-encoder model
#   Stage 3: RRF fusion over all model outputs
#
# monoT5 is included as a baseline but its scripts are not part
# of the final thesis pipeline. Remove that section if not needed.
#
# Run from the repository root on the server:
#   CUDA_VISIBLE_DEVICES=0 bash run_all_models.sh
#
# Run in background (recommended for long jobs):
#   nohup CUDA_VISIBLE_DEVICES=0 bash run_all_models.sh \
#     > task2_clde/logs/experiments/all_models_run.log 2>&1 &
#
# Check progress:
#   tail -f task2_clde/logs/experiments/all_models_run.log
# ============================================================

export TOKENIZERS_PARALLELISM=false

# Resolve the repository root from the script location
# so this script works regardless of where it is called from
PROJECT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT"

# Create output and model directories if they do not exist
mkdir -p task2_clde/logs/experiments
mkdir -p task2_clde/models/mbert
mkdir -p task2_clde/models/xlmroberta
mkdir -p task2_clde/models/deberta
mkdir -p task2_clde/models/legalbert
mkdir -p task2_clde/models/caselawbert
mkdir -p task2_clde/models/monot5

# BM25 candidates file used as hard negatives during cross-encoder training
BM25=task2_clde/outputs/bm25/task2_train_bm25.json

echo "=============================="
echo "COLIEE 2026 Task 2 — All Models"
echo "Started: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'CPU only')"
echo "Project: $PROJECT"
echo "=============================="

# ---- Stage 1: BM25 retrieval ----
# Runs whole-paragraph BM25 (granularity=none) to generate
# the candidate pool used by all downstream cross-encoders
echo ""
echo "--- BM25 retrieval ---"
python3 -m task2_clde.src.run_bm25 --split train --task task2 --granularity none
python3 -m task2_clde.src.run_bm25 --split test  --task task2 --granularity none
echo "BM25 done: $(date)"

# ============================================================
# MODEL 1: mBERT
# bert-base-multilingual-cased
# Multilingual BERT, used as a cross-lingual baseline
# ============================================================
echo ""
echo "--- Model 1: mBERT (bert-base-multilingual-cased) ---"
echo "Training started: $(date)"
python3 -m task2_clde.src.train_classifier \
  --model_name bert-base-multilingual-cased \
  --output_dir task2_clde/models/mbert \
  --bm25_candidates $BM25 \
  --epochs 3 --batch_size 16 --lr 2e-5 --val_split 0

echo "Inference on train..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/mbert --split train --task task2

echo "Inference on test (with BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/mbert --split test --task task2

echo "Inference on test (no BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/mbert --split test --task task2 --no_bm25

echo "mBERT done: $(date)"

# ============================================================
# MODEL 2: XLM-RoBERTa
# xlm-roberta-base
# Multilingual RoBERTa, stronger multilingual baseline
# ============================================================
echo ""
echo "--- Model 2: XLM-RoBERTa (xlm-roberta-base) ---"
echo "Training started: $(date)"
python3 -m task2_clde.src.train_classifier \
  --model_name xlm-roberta-base \
  --output_dir task2_clde/models/xlmroberta \
  --bm25_candidates $BM25 \
  --epochs 3 --batch_size 16 --lr 2e-5 --val_split 0

echo "Inference on test (with BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/xlmroberta --split test --task task2

echo "Inference on test (no BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/xlmroberta --split test --task task2 --no_bm25

echo "XLM-RoBERTa done: $(date)"

# ============================================================
# MODEL 3: DeBERTa-v3
# microsoft/deberta-v3-base
# Strong general-purpose encoder, peaks at paragraph granularity
# Batch size reduced to 8 due to larger memory footprint
# ============================================================
echo ""
echo "--- Model 3: DeBERTa-v3 (microsoft/deberta-v3-base) ---"
echo "Training started: $(date)"
python3 -m task2_clde.src.train_classifier \
  --model_name microsoft/deberta-v3-base \
  --output_dir task2_clde/models/deberta \
  --bm25_candidates $BM25 \
  --epochs 3 --batch_size 8 --lr 2e-5 --val_split 0

echo "Inference on test (with BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/deberta --split test --task task2

echo "Inference on test (no BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/deberta --split test --task task2 --no_bm25

echo "DeBERTa done: $(date)"

# ============================================================
# MODEL 4: Legal-BERT
# nlpaueb/legal-bert-base-uncased
# Domain-adapted BERT, best overall performer at token granularity
# ============================================================
echo ""
echo "--- Model 4: Legal-BERT (nlpaueb/legal-bert-base-uncased) ---"
echo "Training started: $(date)"
python3 -m task2_clde.src.train_classifier \
  --model_name nlpaueb/legal-bert-base-uncased \
  --output_dir task2_clde/models/legalbert \
  --bm25_candidates $BM25 \
  --epochs 3 --batch_size 16 --lr 2e-5 --val_split 0

echo "Inference on test (with BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/legalbert --split test --task task2

echo "Inference on test (no BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/legalbert --split test --task task2 --no_bm25

echo "Legal-BERT done: $(date)"

# ============================================================
# MODEL 5: CaseLaw-BERT
# pile-of-law/legalbert-large-1.7M-2
# Pre-trained on case law, batch size 8 due to larger architecture
# ============================================================
echo ""
echo "--- Model 5: CaseLaw-BERT (pile-of-law/legalbert-large-1.7M-2) ---"
echo "Training started: $(date)"
python3 -m task2_clde.src.train_classifier \
  --model_name pile-of-law/legalbert-large-1.7M-2 \
  --output_dir task2_clde/models/caselawbert \
  --bm25_candidates $BM25 \
  --epochs 3 --batch_size 8 --lr 2e-5 --val_split 0

echo "Inference on test (with BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/caselawbert --split test --task task2

echo "Inference on test (no BM25)..."
python3 -m task2_clde.src.run_classifier \
  --model task2_clde/models/caselawbert --split test --task task2 --no_bm25

echo "CaseLaw-BERT done: $(date)"

# ============================================================
# MODEL 6: monoT5 (baseline only)
# castorini/monot5-base-msmarco
# Sequence-to-sequence reranker used as a zero-shot baseline.
# Note: train_monoT5.py and run_monot5.py are not part of the
# final thesis pipeline. Comment out this section if those
# scripts are not available.
# ============================================================
echo ""
echo "--- Model 6: monoT5 (castorini/monot5-base-msmarco) ---"
echo "Training started: $(date)"
python3 -m task2_clde.src.train_monoT5 \
  --bm25_candidates $BM25 \
  --epochs 3 --batch_size 8

echo "Inference on test..."
python3 -m task2_clde.src.run_monot5 --split train --task task2
python3 -m task2_clde.src.run_monot5 --split test  --task task2

echo "monoT5 done: $(date)"

# ============================================================
# Stage 3: RRF Fusion
# Combines ranked lists from all models into one fused ranking
# ============================================================
echo ""
echo "--- RRF Fusion ---"
python3 -m task2_clde.src.run_fusion --split train --task task2
python3 -m task2_clde.src.run_fusion --split test  --task task2
echo "Fusion done: $(date)"

# ============================================================
# Summary
# ============================================================
echo ""
echo "=============================="
echo "ALL MODELS COMPLETE: $(date)"
echo "=============================="
echo ""
echo "Results summary (grep F1 from log files if available):"
for log in task2_clde/logs/experiments/mbert_test.log \
           task2_clde/logs/experiments/xlmroberta_test.log \
           task2_clde/logs/experiments/deberta_test.log \
           task2_clde/logs/experiments/legalbert_test.log \
           task2_clde/logs/experiments/caselawbert_test.log \
           task2_clde/logs/experiments/monot5_test.log; do
  name=$(basename $log _test.log)
  echo "--- $name ---"
  grep "@1:" $log 2>/dev/null | tail -1 || echo "  (no log file found)"
done

echo ""
echo "Next step — run DeepSeek listwise reranking (Stage 4):"
echo "  python3 -m task2_clde.src.run_llm --split test --task task2 \\"
echo "    --provider deepseek --llm_topn 20 --sleep 0.5 --api_key YOUR_KEY"