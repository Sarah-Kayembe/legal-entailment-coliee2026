# Task 2: Legal Case Entailment (COLIEE 2026)

This folder contains the full pipeline for COLIEE 2026 Task 2: given a base
case fragment, identify the single paragraph from related case law that
entails it.

**Best result**: F1=0.370, rank 19/31 (COLIEE 2026 official results)

---

## Folder Structure

```
task2_clde/
├── src/
│   ├── config.py               Centralised path and default configuration
│   ├── io_coliee.py            Data loading for COLIEE case folder structure
│   ├── eval.py                 Evaluation metrics: F1@N, P@N, R@N, Acc@1
│   ├── granularity.py          Granularity profiles for Task 2 and Task 4
│   ├── granularity_utils.py    Segmentation helper functions
│   ├── bm25_ranker.py          BM25 retrieval core implementation
│   ├── bm25_granular.py        BM25 with granularity-aware indexing modes
│   ├── llm_select.py           LLM prompt construction for listwise reranking
│   ├── lexical_overlap.py      Lexical overlap measurement between paragraphs
│   ├── pivot_token_analysis.py Pivot token frequency analysis for error taxonomy
│   ├── pivot_boost.py          Pivot token score boosting experiment
│   ├── legal_sentence_classifier.py  Sentence role classifier for legal text
│   ├── fusion.py               Reciprocal rank fusion implementation
│   ├── rerank_mbert.py         mBERT reranker module
│   ├── rerank_monoT5.py        monoT5 reranker module
│   ├── run_bm25.py             Stage 1: BM25 retrieval entry point
│   ├── train_classifier.py     Cross-encoder fine-tuning with early stopping
│   ├── run_classifier.py       Stage 2: Granularity ablation inference
│   ├── run_mbert.py            mBERT reranking entry point
│   ├── run_monot5.py           monoT5 reranking entry point
│   ├── run_fusion.py           Stage 3: Reciprocal rank fusion entry point
│   ├── run_llm.py              Stage 4: DeepSeek listwise reranking entry point
│   ├── run_pipeline.py         Orchestrates BM25 + cross-encoder stages
│   ├── run_error_taxonomy.py   Failure case taxonomy analysis
│   ├── run_latency.py          Pipeline stage latency measurement
│   ├── run_neuralmind.py       NeuralMind monoT5 zero-shot baseline
│   └── run_neuralmind_exact.py NeuralMind exact-match variant
├── data/
│   └── Task 2/                 COLIEE 2026 Task 2 data (not included in repo)
│       ├── task2_train_files_2026/
│       │   ├── cases/          One folder per training case
│       │   └── task2_train_labels_2026.json
│       └── task2_test_files_2026/
│           ├── cases/          One folder per test case
│           └── task2_test_labels_2026.json
├── models/                     Fine-tuned model weights (not included in repo)
├── outputs/                    JSON result files from all experiments
└── logs/                       Training and experiment logs
```

---

## Pipeline Stages

### Stage 1: BM25 Retrieval

Retrieves the top-100 candidate paragraphs per query using BM25 lexical
matching. BGE-M3 dense retrieval is available as an alternative first stage.

```bash
python3 -m task2_clde.src.run_bm25 --split test --task task2
```

Output: `task2_clde/outputs/bm25/task2_test_bm25.json`

### Stage 2: Cross-Encoder Reranking (Granularity Ablation)

Fine-tunes a cross-encoder and runs inference at four granularity levels.
This is the core experimental contribution of the thesis.

**Step 1 — Fine-tune:**
```bash
python3 -m task2_clde.src.train_classifier \
    --model_name nlpaueb/legal-bert-base-uncased \
    --output_dir task2_clde/models/legalbert \
    --bm25_candidates task2_clde/outputs/bm25/task2_train_bm25.json \
    --epochs 3 --batch_size 8 --val_split 0
```

**Step 2 — Run granularity ablation:**
```bash
# Paragraph level (baseline)
python3 -m task2_clde.src.run_classifier \
    --model task2_clde/models/legalbert \
    --split test --granularity paragraph --aggregation max

# Token level (best configuration)
python3 -m task2_clde.src.run_classifier \
    --model task2_clde/models/legalbert \
    --split test --granularity token --aggregation max
```

Granularity options: `document`, `paragraph`, `sentence`, `token`  
Aggregation options: `max`, `mean`, `topk_mean`

Output: `task2_clde/outputs/mbert/{task}_{split}_{model}_{granularity}_{agg}.json`

### Stage 3: Reciprocal Rank Fusion

Combines ranked lists from all cross-encoder models into one fused ranking
using RRF with smoothing constant k=60.

```bash
python3 -m task2_clde.src.run_fusion --split test --task task2
```

Output: `task2_clde/outputs/fusion/task2_test_fusion.json`

### Stage 4: DeepSeek Listwise Reranking

Presents the top-N fused candidates to DeepSeek-V3 and reranks them
holistically. Best result at topN=20.

```bash
python3 -m task2_clde.src.run_llm \
    --split test --task task2 \
    --api_key YOUR_DEEPSEEK_KEY \
    --llm_topn 20
```

Output: `task2_clde/outputs/llm/task2_test_llm.json`

---

## Granularity Ablation Results

| Model | Document | Paragraph | Sentence | Token |
|---|---|---|---|---|
| mBERT | 0.110 | 0.240 | 0.200 | 0.210 |
| XLM-RoBERTa | 0.120 | 0.220 | 0.190 | 0.200 |
| DeBERTa-v3 | 0.020 | **0.280** | 0.210 | 0.220 |
| Legal-BERT | 0.150 | 0.220 | 0.250 | **0.320** |
| CaseLaw-BERT | 0.130 | 0.210 | 0.220 | 0.250 |

All values are macro F1@1 on the 100-case test set with maximum aggregation.

---

## Full Results Summary

| System | F1@1 |
|---|---|
| NeuralMind monoT5 zero-shot | 0.072 |
| BM25 only | 0.150 |
| BGE-M3 only | 0.220 |
| DeBERTa-v3 paragraph+max | 0.280 |
| Legal-BERT token+max | 0.320 |
| Legal-BERT token+max + DeepSeek topN=20 | **0.370** |
| Competition winner (IAI, COLIEE 2026) | 0.490 |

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
| Token window size | 50 words |
| Token stride | 25 words |
| RRF smoothing constant k | 60 |
| DeepSeek candidate pool (best) | 20 |

---

## Evaluation

```bash
python3 -m task2_clde.src.eval \
    --pred task2_clde/outputs/llm/task2_test_llm.json \
    --split test --eval_topn 1
```

Because each case has exactly one correct paragraph and the system returns
exactly one prediction, F1@1, P@1, R@1, and Acc@1 are numerically identical.

---

## Data Format

Each training or test case is a folder with this structure:

```
cases/
└── 001/
    ├── base_case.txt           Query text (base case fragment)
    ├── entailed_fragment.txt   Gold query signal (training only)
    └── paragraphs/
        ├── 001.txt             Candidate paragraph 001
        ├── 002.txt             Candidate paragraph 002
        └── ...
```

Labels are stored separately in `task2_train_labels_2026.json`:

```json
{
  "001": "047",
  "002": "013",
  ...
}
```
