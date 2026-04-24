# Task 4: Statute Law Entailment (COLIEE 2026)

This folder contains the pipeline for COLIEE 2026 Task 4: given a Japanese
Civil Code article and a bar exam statement, classify whether the article
entails the statement (Yes or No).

**Best result**: DeepSeek pointwise F1=0.767 (zero-shot, no fine-tuning)  
**Best cross-encoder result**: Legal-BERT F1=0.367

---

## Folder Structure

```
task4_slte/
├── src/
│   ├── run_task4_server.py     Full pipeline: translation + ablation + DeepSeek
│   ├── run_task4.py            Multilingual baseline (mBERT + XLM-RoBERTa on raw Japanese)
│   ├── run_error_taxonomy.py   Structural error pattern analysis on R06 test pairs
│   └── run_latency.py          Task 4 pipeline stage latency measurement
├── data/
│   └── Task 3 & 4/             COLIEE 2026 Task 4 data (not included in repo)
│       └── Train Data 2026/
│           ├── riteval_H18_jp.xml   Training year H18 (2006)
│           ├── riteval_H19_jp.xml   Training year H19 (2007)
│           ├── ...
│           ├── riteval_R05_jp.xml   Training year R05 (2023)
│           └── riteval_R06_jp.xml   Test year R06 (2024) — held-out
└── outputs/
    ├── task4_translations_cache.json          Cached English translations (1,216 pairs)
    ├── task4_full_granularity_results.json    All 48 cross-encoder configs + DeepSeek
    ├── task4_error_taxonomy.json              Structural error pattern analysis
    ├── task4_error_taxonomy_summary.csv       Error category counts
    └── latency/
        └── task4_latency_results.json         Per-stage latency measurements
```

---

## Task Description

Each XML file contains `<pair>` elements:

```xml
<pair id="R06-01-A" label="Y">
  <t1>第五百二十二条　契約は、...</t1>   <!-- statute article (Japanese) -->
  <t2>申込みに対して...</t2>             <!-- bar exam statement (Japanese) -->
</pair>
```

The system must predict `Y` (entails) or `N` (does not entail) for each pair.

**Dataset split used in this thesis:**
- Train: years H18 through R05 (18 files, 1,143 pairs)
- Test: year R06 (73 pairs, 37 Yes / 36 No)

---

## Pipeline

Because all text is in Japanese, a translation step is applied before
cross-encoder fine-tuning. DeepSeek-V3 is used for translation via API.

```
Japanese article + statement
        │
        ▼
Translation: DeepSeek API (Japanese → English, cached to JSON)
        │
        ▼
Stage 2: Cross-encoder classification
         4 models × 4 granularities × 3 aggregations = 48 configurations
        │
        ▼
DeepSeek pointwise Y/N classification (zero-shot, no fine-tuning)
        │
        ▼
Y or N label
```

Stage 1 (retrieval) and Stage 3 (RRF fusion) from the Task 2 pipeline
are skipped for Task 4 because the relevant statute article is provided
directly in each instance.

---

## Running the Pipeline

### Full pipeline: translation + granularity ablation + DeepSeek

```bash
cd /path/to/LegalEntailmentUnified

python3 task4_slte/src/run_task4_server.py \
    --api_key YOUR_DEEPSEEK_KEY
```

This runs translation first (approximately 15 minutes for 1,216 pairs),
then cross-encoder training and inference (approximately 90 minutes),
then DeepSeek pointwise classification (approximately 5 minutes).

### Skip translation if cache already exists

```bash
python3 task4_slte/src/run_task4_server.py \
    --api_key YOUR_DEEPSEEK_KEY \
    --skip_translation
```

The translation cache at `outputs/task4_translations_cache.json` is included
in this repository so the translation step does not need to be repeated.

### Multilingual baseline on raw Japanese (no translation)

```bash
python3 task4_slte/src/run_task4.py
```

Runs mBERT and XLM-RoBERTa directly on Japanese text without translation.
This is the baseline before the full translated pipeline.

### Latency measurement

```bash
python3 -m task4_slte.src.run_latency
```

### Structural error analysis

```bash
python3 -m task4_slte.src.run_error_taxonomy
```

Requires the translation cache and results file to exist.

---

## Key Findings

### Granularity has no effect on Task 4

All 48 cross-encoder configurations (4 models × 4 granularities × 3
aggregations) produce identical F1 scores for each model. Japanese Civil Code
articles are short (typically 100 to 150 tokens) and fit entirely within the
512-token encoder window. Segmenting an article at the paragraph, sentence,
or token level produces the same input as passing the full article, so scores
are identical across all configurations.

### Cross-encoders fail to learn

Training loss for all four models moves from approximately 0.70 to 0.69
across three epochs. With 1,143 training pairs, the fine-tuning signal is
too weak to shift a 12-layer transformer to a useful decision boundary.

### DeepSeek pointwise achieves strong results

DeepSeek-V3 in a zero-shot pointwise configuration achieves F1=0.767 on the
73-pair test set, outperforming all fine-tuned cross-encoders by 0.400 F1
points without any task-specific training.

### Structural error pattern

Analysis of the 73 R06 test pairs shows that 40.7% of structurally difficult
pairs involve conditional clauses (however, unless, provided that), 37.0%
involve negation (shall not, is not, may not), and 22.2% involve obligation
or scope constraints (within, must, only). These match the three error
categories identified in the Task 2 error taxonomy.

---

## Results

| System | F1 | Accuracy |
|---|---|---|
| Majority baseline | 0.247 | 0.493 |
| mBERT (all configs) | 0.330 | 0.493 |
| XLM-RoBERTa (all configs) | 0.336 | 0.507 |
| DeBERTa-v3 (all configs) | 0.330 | 0.493 |
| Legal-BERT (all configs) | 0.367 | 0.521 |
| **DeepSeek pointwise** | **0.767** | **0.767** |

### Latency

| Stage | Mean (ms) |
|---|---|
| mBERT cross-encoder | 11.25 |
| XLM-RoBERTa cross-encoder | 6.64 |
| DeBERTa-v3 cross-encoder | 12.03 |
| Legal-BERT cross-encoder | 4.92 |
| DeepSeek pointwise (per pair) | 312.00 |

---

## Translation

All 1,216 pairs (1,143 train + 73 test) were translated from Japanese to
English using the DeepSeek-V3 API (`deepseek-chat` model) with the prompt:

> Translate this Japanese legal text to English. Preserve all legal
> terminology. Return only the translation.

Translations are cached in `outputs/task4_translations_cache.json` and reused
across all experiments. No human review of translations was conducted.
Translation quality is treated as a fixed experimental condition.

---

## API Note

The university compute server blocks outbound HTTPS from Python `urllib` but
allows `curl`. All DeepSeek API calls in `run_task4_server.py` use
`subprocess.run` with `curl` to work around this restriction.
