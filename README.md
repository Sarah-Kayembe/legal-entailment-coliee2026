# Granularity Trade-offs in Multi-Stage Legal Entailment
### COLIEE 2026 Task 2 and Task 4

Master's thesis — University of Southern Maine  
Author: Sarah Kayembe  
Supervisor: Prof. Behrooz Mansouri

---

## Overview

This repository contains the full pipeline for the thesis:

> **Segmentation Granularity and LLM Reranking in Multi-Stage Legal Entailment:
> A Comparative Study on COLIEE 2026 Task 2 and Task 4**

The pipeline investigates how segmentation granularity (document, paragraph,
sentence, token) affects cross-encoder performance on two legal entailment tasks:

- **Task 2**: English case law entailment — identify which paragraph from a
  body of case law entails a base case fragment (925 train, 100 test)
- **Task 4**: Japanese statute law entailment — classify whether a Civil Code
  article entails a bar exam statement (1,143 train, 73 test)

**Best Task 2 result**: F1=0.370, rank 19/31 (COLIEE 2026)  
**Best Task 4 result**: DeepSeek pointwise F1=0.767 (zero-shot)

---

## Repository Structure

```
LegalEntailmentUnified/
├── task2_clde/                    Task 2: Legal Case Entailment
│   ├── src/
│   │   ├── config.py              Centralised path configuration
│   │   ├── io_coliee.py           Data loading for COLIEE case folders
│   │   ├── eval.py                Evaluation metrics (F1@N, P@N, R@N, Acc@1)
│   │   ├── granularity.py         Granularity profiles per task
│   │   ├── granularity_utils.py   Text segmentation utilities
│   │   ├── fusion.py              Reciprocal rank fusion implementation
│   │   ├── bm25_ranker.py         BM25 retrieval with multi-query fusion
│   │   ├── bm25_granular.py       BM25 with granularity-aware indexing
│   │   ├── llm_select.py          LLM prompt construction
│   │   ├── legal_sentence_classifier.py  Sentence role classifier
│   │   ├── lexical_overlap.py     Lexical overlap analysis
│   │   ├── pivot_token_analysis.py  Pivot token frequency analysis
│   │   ├── pivot_boost.py         Pivot token score boosting
│   │   ├── run_bm25.py            Stage 1: BM25 retrieval
│   │   ├── train_classifier.py    Cross-encoder fine-tuning
│   │   ├── run_classifier.py      Stage 2: Granularity ablation inference
│   │   ├── run_fusion.py          Stage 3: Reciprocal rank fusion
│   │   ├── run_llm.py             Stage 4: DeepSeek listwise reranking
│   │   ├── run_pipeline.py        Pipeline entry point (BM25 + cross-encoder)
│   │   ├── run_latency.py         Pipeline stage latency measurement
│   │   └── run_error_taxonomy.py  Failure case analysis
│   ├── outputs/                   JSON results (not model weights)
│   └── logs/
│
├── task4_slte/                    Task 4: Statute Law Entailment
│   ├── src/
│   │   ├── run_task4_server.py    Full pipeline (translation + ablation + DeepSeek)
│   │   ├── run_task4.py           Multilingual baseline on raw Japanese text
│   │   ├── run_error_taxonomy.py  Structural error pattern analysis
│   │   └── run_latency.py         Task 4 latency measurement
│   └── outputs/
│       ├── task4_translations_cache.json          Cached English translations
│       ├── task4_full_granularity_results.json    All 48 configs + DeepSeek
│       ├── task4_error_taxonomy.json              Error pattern analysis
│       └── latency/task4_latency_results.json     Latency measurements
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Reproducing Results from Saved Outputs

The `outputs/` folders contain all result files from the thesis experiments.
No rerunning is required to inspect or verify the results.

### Task 2 results

```bash
# View the best Task 2 result (Legal-BERT token+max + DeepSeek topN=20)
cat task2_clde/outputs/llm/task2_test_llm.json | python3 -m json.tool | head -40

# Evaluate any saved predictions file against gold labels
python3 -m task2_clde.src.eval \
    --pred task2_clde/outputs/llm/task2_test_llm.json \
    --split test --eval_topn 1

# Evaluate cross-encoder only (Legal-BERT token+max, no DeepSeek)
python3 -m task2_clde.src.eval \
    --pred task2_clde/outputs/mbert/task2_test_legalbert_token_max_bm25.json \
    --split test --eval_topn 1

# View latency results
cat task2_clde/outputs/latency/latency_results.json | python3 -m json.tool

# View error taxonomy
cat task2_clde/outputs/error_taxonomy.json | python3 -m json.tool
```

### Task 4 results

```bash
# View all Task 4 granularity ablation results
cat task4_slte/outputs/task4_full_granularity_results.json | python3 -m json.tool

# View DeepSeek pointwise result only
python3 -c "
import json
r = json.load(open('task4_slte/outputs/task4_full_granularity_results.json'))
print('DeepSeek:', r['deepseek'])
"

# View Task 4 error taxonomy
cat task4_slte/outputs/task4_error_taxonomy.json | python3 -m json.tool

# View Task 4 latency
cat task4_slte/outputs/latency/task4_latency_results.json | python3 -m json.tool
```

### Compare all Task 2 systems in one table

```bash
python3 -c "
import json, os
from pathlib import Path

outputs = Path('task2_clde/outputs')
gold = json.load(open('task2_clde/data/Task 2/task2_test_files_2026/task2_test_labels_2026.json'))
gold = {k: {v} if isinstance(v, str) else set(v) for k, v in gold.items()}

def f1(pred_file):
    preds = json.load(open(pred_file))
    correct = total = 0
    for cid, ranked in preds.items():
        if cid not in gold: continue
        total += 1
        if ranked and ranked[0] in gold[cid]: correct += 1
    return correct / total if total else 0

files = list(outputs.rglob('*.json'))
results = [(f1(f), f.name) for f in files if 'latency' not in str(f) and 'taxonomy' not in str(f)]
for score, name in sorted(results, reverse=True)[:15]:
    print(f'{score:.3f}  {name}')
"
```

---

## Pipeline Architecture

### Task 2 (4 stages)

```
Base case query
      │
      ▼
Stage 1: BM25 retrieval          top-100 candidate paragraphs
      │
      ▼
Stage 2: Cross-encoder reranking  5 models × 4 granularities × 3 aggregations
      │
      ▼
Stage 3: Reciprocal rank fusion   combines all model rankings
      │
      ▼
Stage 4: DeepSeek listwise        holistic reranking over top-N candidates
      │
      ▼
Predicted entailing paragraph ID
```

### Task 4 (2 stages)

```
Japanese article + statement pair
      │
      ▼
Pre-processing: DeepSeek translation  Japanese → English (cached)
      │
      ▼
Stage 2: Cross-encoder classification  4 models × 4 granularities × 3 aggregations
      + DeepSeek pointwise Y/N classification (zero-shot)
      │
      ▼
Y or N label
```

---

## Key Findings

| Finding | Detail |
|---|---|
| Optimal granularity depends on model | Legal-BERT peaks at token level (F1=0.320); DeBERTa-v3 peaks at paragraph level (F1=0.280) |
| Document level fails for all models | DeBERTa-v3 collapses to F1=0.020 due to 512-token truncation |
| Maximum aggregation is best | +0.050 F1 over mean aggregation for Legal-BERT at token level |
| DeepSeek adds consistent value | +0.050 F1 over cross-encoder alone at topN=20 |
| Granularity irrelevant for Task 4 | All configurations produce identical scores (articles fit within 512 tokens) |
| DeepSeek dominates Task 4 | F1=0.767 zero-shot vs best cross-encoder F1=0.367 |

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/legal-entailment-coliee2026.git
cd legal-entailment-coliee2026
pip install -r requirements.txt
```

Data is not included in this repository (COLIEE data requires registration
at https://sites.ualberta.ca/~rabelo/COLIEE2026/).
Place data files under `task2_clde/data/` and `task4_slte/data/` following
the structure expected by `config.py`.

---

## Running the Task 2 Pipeline

```bash
# Stage 1: BM25 retrieval
python3 -m task2_clde.src.run_bm25 --split test --task task2

# Fine-tune a cross-encoder (3 epochs, thesis configuration)
python3 -m task2_clde.src.train_classifier \
    --model_name nlpaueb/legal-bert-base-uncased \
    --output_dir task2_clde/models/legalbert \
    --bm25_candidates task2_clde/outputs/bm25/task2_train_bm25.json \
    --epochs 3 --batch_size 8 --val_split 0

# Stage 2: Granularity ablation (token level, max aggregation)
python3 -m task2_clde.src.run_classifier \
    --model task2_clde/models/legalbert \
    --split test --task task2 \
    --granularity token --aggregation max

# Stage 3: Reciprocal rank fusion
python3 -m task2_clde.src.run_fusion --split test --task task2

# Stage 4: DeepSeek listwise reranking
python3 -m task2_clde.src.run_llm \
    --split test --task task2 \
    --api_key YOUR_DEEPSEEK_KEY \
    --llm_topn 20
```
## Running the Full Ablation (Server)

Two shell scripts automate the full experiment on the server.
Both must be run from the repository root.

### Train all models

```bash
# Trains all 5 cross-encoder models and runs BM25 and RRF fusion
CUDA_VISIBLE_DEVICES=0 bash run_all_models.sh

# Run in background
nohup CUDA_VISIBLE_DEVICES=0 bash run_all_models.sh \
    > task2_clde/logs/experiments/all_models_run.log 2>&1 &

# Check progress
tail -f task2_clde/logs/experiments/all_models_run.log
```

### Run granularity ablation

```bash
# Runs all granularity x aggregation combinations for mBERT, DeBERTa, Legal-BERT
# Models must already be trained before running this script
CUDA_VISIBLE_DEVICES=0 bash run_granularity_ablation.sh

# Run in background
nohup CUDA_VISIBLE_DEVICES=0 bash run_granularity_ablation.sh \
    > task2_clde/logs/experiments/granularity_ablation.log 2>&1 &

# Check progress
tail -f task2_clde/logs/experiments/granularity_ablation.log
```

### Recommended order on the server

```bash
# 1. Train all models
CUDA_VISIBLE_DEVICES=0 bash run_all_models.sh

# 2. Run granularity ablation
CUDA_VISIBLE_DEVICES=0 bash run_granularity_ablation.sh

# 3. Run DeepSeek reranking (requires API key)
python3 -m task2_clde.src.run_llm \
    --split test --task task2 \
    --api_key YOUR_DEEPSEEK_KEY \
    --llm_topn 20

# 4. Evaluate final result
python3 -m task2_clde.src.eval \
    --pred task2_clde/outputs/llm/task2_test_llm.json \
    --split test --eval_topn 1
```

## Running the Task 4 Pipeline

```bash
# Full pipeline: translation + granularity ablation + DeepSeek pointwise
python3 task4_slte/src/run_task4_server.py \
    --api_key YOUR_DEEPSEEK_KEY

# Skip translation if cache exists
python3 task4_slte/src/run_task4_server.py \
    --api_key YOUR_DEEPSEEK_KEY \
    --skip_translation
```

---

## Models

All cross-encoder models are loaded from HuggingFace and fine-tuned locally.
No model weights are stored in this repository.

| Model | HuggingFace ID |
|---|---|
| mBERT | `bert-base-multilingual-cased` |
| XLM-RoBERTa | `xlm-roberta-base` |
| DeBERTa-v3 | `microsoft/deberta-v3-base` |
| Legal-BERT | `nlpaueb/legal-bert-base-uncased` |
| CaseLaw-BERT | `pile-of-law/legalbert-large-1.7M-2` |

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Learning rate | 2e-5 |
| Warmup ratio | 0.1 |
| Weight decay | 0.01 |
| Batch size | 16 |
| Max sequence length | 512 |
| Training epochs | 3 |
| Optimizer | AdamW |
| Token window size | 50 tokens |
| Token stride | 25 tokens |
| RRF smoothing constant k | 60 |

---

## Citation

If this code is useful for your research, please cite the thesis:

```
Kayembe, S. (2026). Segmentation Granularity and LLM Reranking in
Multi-Stage Legal Entailment: A Comparative Study on COLIEE 2026
Task 2 and Task 4. Master's thesis, University of Southern Maine.
```
