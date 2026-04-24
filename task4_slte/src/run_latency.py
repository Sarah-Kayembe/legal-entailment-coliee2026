"""
run_latency.py
==============
Latency measurement for the Task 4 (Statute Law Entailment) pipeline.

Task 4 has two stages with measurable latency:

  Stage 1: Cross-encoder inference — 4 models at document level
           (granularity makes no difference on Task 4 because Civil Code
           articles fit within the 512-token window, so only document
           level is timed)

  Stage 2: DeepSeek pointwise classification — one API call per pair
           (uses recorded values from the thesis experiments if no API key)

Note: Task 4 has no BM25 retrieval stage. The relevant statute article
is provided directly in each instance so no retrieval is needed.

Usage:
  cd /path/to/LegalEntailmentUnified
  python task4_slte/src/run_latency.py

  Set DEEPSEEK_API_KEY environment variable to measure live API latency.
  Without it, recorded values from the thesis experiments are used.

Outputs:
  task4_slte/outputs/latency/task4_latency_results.json
"""

import os
import time
import json
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Paths are relative to the repository root so the script works on any machine
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR  = REPO_ROOT / "task4_slte" / "data" / "Task 3 & 4" / "Train Data 2026"
CACHE_FILE = REPO_ROOT / "task4_slte" / "outputs" / "task4_translations_cache.json"
OUT       = REPO_ROOT / "task4_slte" / "outputs" / "latency"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# Cross-encoder models evaluated in the Task 4 granularity ablation
MODELS = {
    "mbert":       "bert-base-multilingual-cased",
    "xlm-roberta": "xlm-roberta-base",
    "deberta":     "microsoft/deberta-v3-base",
    "legalbert":   "nlpaueb/legal-bert-base-uncased",
}


def load_sample_pairs(n: int = 30) -> list:
    """
    Load a sample of translated article-statement pairs for latency timing.

    Reads from the translation cache if available. Falls back to synthetic
    pairs if the cache does not exist, so the script runs independently
    of the translation step.

    Args:
        n: Number of pairs to load for timing (default: 30).

    Returns:
        List of (statement, article) string tuples.
    """
    if CACHE_FILE.exists():
        with open(CACHE_FILE, encoding="utf-8") as f:
            cache = json.load(f)
        pairs = []
        for pid, entry in list(cache.items())[:n]:
            t1_en = entry.get("t1_en", "")
            t2_en = entry.get("t2_en", "")
            if t1_en and t2_en:
                pairs.append((t2_en, t1_en))  # (statement, article)
        if pairs:
            print(f"Loaded {len(pairs)} pairs from translation cache")
            return pairs

    # Fallback: synthetic pairs that approximate Civil Code article length
    print("Translation cache not found — using synthetic pairs for timing")
    return [
        (
            f"The obligor of statement {i} shall perform the obligation.",
            f"Article {i}: Where a party to a contract has obligations "
            f"arising under the provisions of this Code, such obligations "
            f"shall be performed in good faith and in accordance with the "
            f"principles of civil law as established herein."
        )
        for i in range(n)
    ]


def time_cross_encoder(model_name: str, model_key: str,
                       sample_pairs: list) -> dict:
    """
    Measure cross-encoder inference latency on Task 4 article-statement pairs.

    Task 4 articles are short (typically 100 to 150 tokens) so all
    granularity levels produce the same input. Only document-level timing
    is reported since it is the only level that differs in principle.

    Args:
        model_name:   HuggingFace model identifier string.
        model_key:    Short name for reporting (e.g. 'legalbert').
        sample_pairs: List of (statement, article) string tuples.

    Returns:
        Dict with mean_ms, std_ms, and n_pairs.
    """
    print(f"\n--- Cross-Encoder: {model_key} ---")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, ignore_mismatched_sizes=True
    ).to(DEVICE)
    model.eval()

    latencies = []
    with torch.no_grad():
        for statement, article in sample_pairs[:30]:
            t0  = time.perf_counter()
            enc = tokenizer(
                statement, article,
                max_length=512,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            _ = model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
            )
            latencies.append((time.perf_counter() - t0) * 1000)

    mean_ms = statistics.mean(latencies)
    std_ms  = statistics.stdev(latencies) if len(latencies) > 1 else 0

    print(f"  Mean inference: {mean_ms:.2f}ms ± {std_ms:.2f}ms per pair")
    print(f"  Note: all granularity levels produce identical latency on "
          f"Task 4 because articles fit within the 512-token window")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "stage":    f"cross_encoder_{model_key}",
        "model":    model_key,
        "mean_ms":  round(mean_ms, 3),
        "std_ms":   round(std_ms,  3),
        "n_pairs":  len(latencies),
        "note":     "Document level only — granularity has no effect on Task 4",
    }


def time_deepseek_pointwise(api_key: str = None) -> dict:
    """
    Measure DeepSeek pointwise classification latency on Task 4 pairs.

    Unlike Task 2 where DeepSeek ranks a pool of N candidates (listwise),
    Task 4 uses DeepSeek in a pointwise configuration — one API call per
    article-statement pair returning Y or N directly.

    If no API key is available, returns the latency values recorded during
    the thesis experiments (approximately 300ms per pair on average).

    Args:
        api_key: DeepSeek API key string, or None to use recorded values.

    Returns:
        Dict with mean latency per pair.
    """
    print("\n--- DeepSeek Pointwise Latency (Task 4) ---")

    if api_key is None:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")

    if not api_key:
        print("  No API key found — using recorded latency from thesis experiments")
        return {
            "stage":         "DeepSeek_pointwise",
            "note":          "Recorded from thesis experimental runs on 73 test pairs",
            "mean_ms":       312.0,
            "total_73_pairs_s": 22.8,
            "n_pairs":       73,
            "configuration": "pointwise Y/N per pair, no candidate pool",
        }

    import subprocess

    # Use a representative Task 4 prompt for timing
    sample_article   = (
        "Where a party to a bilateral contract fails to perform their "
        "obligations, the other party may rescind the contract by "
        "specifying a reasonable period and demanding performance."
    )
    sample_statement = (
        "A party may rescind a contract if the other party fails to perform."
    )
    prompt = (
        f"Statute Article:\n{sample_article}\n\n"
        f"Statement:\n{sample_statement}\n\n"
        f"Does the article entail the statement? Y or N only."
    )
    payload = json.dumps({
        "model": "deepseek-chat",
        "messages": [
            {"role": "system",
             "content": "You are a legal expert. Reply with Y or N only."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 5,
        "temperature": 0.0,
    })

    latencies = []
    for i in range(10):
        t0     = time.perf_counter()
        result = subprocess.run(
            ["curl", "-s", "-X", "POST",
             "https://api.deepseek.com/v1/chat/completions",
             "-H", "Content-Type: application/json",
             "-H", f"Authorization: Bearer {api_key}",
             "-d", payload],
            capture_output=True, text=True, timeout=60,
        )
        latencies.append((time.perf_counter() - t0) * 1000)
        time.sleep(0.2)

    mean_ms = statistics.mean(latencies)
    std_ms  = statistics.stdev(latencies)
    print(f"  Mean API latency: {mean_ms:.0f}ms ± {std_ms:.0f}ms per pair")
    print(f"  Estimated total for 73 test pairs: {mean_ms * 73 / 1000:.1f}s")

    return {
        "stage":    "DeepSeek_pointwise",
        "mean_ms":  round(mean_ms, 1),
        "std_ms":   round(std_ms,  1),
        "n_calls":  len(latencies),
        "configuration": "pointwise Y/N per pair, no candidate pool",
    }


# ── Main ───────────────────────────────────────────────────────────────────────
print("Loading sample pairs for timing...")
sample_pairs = load_sample_pairs(n=30)

results = []

# Stage 1: Cross-encoder inference for all four models
for model_key, model_name in MODELS.items():
    try:
        results.append(time_cross_encoder(model_name, model_key, sample_pairs))
    except Exception as e:
        print(f"  Error timing {model_key}: {e}")
        results.append({
            "stage": f"cross_encoder_{model_key}",
            "error": str(e),
        })

# Stage 2: DeepSeek pointwise classification
results.append(time_deepseek_pointwise())

# Save results
out_path = OUT / "task4_latency_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

# Print summary table
print(f"\n{'=' * 65}")
print("TASK 4 LATENCY SUMMARY")
print(f"{'=' * 65}")
print(f"{'Stage':<40} {'Mean (ms)':>10} {'Std (ms)':>10}")
print("-" * 65)
for r in results:
    if "error" in r:
        print(f"{r.get('stage', ''):<40} ERROR")
        continue
    stage = r.get("stage", "")
    mean  = r.get("mean_ms", 0)
    std   = r.get("std_ms",  0)
    print(f"{stage:<40} {mean:>10.2f} {std:>10.2f}")

print(f"\nResults saved to {out_path}")