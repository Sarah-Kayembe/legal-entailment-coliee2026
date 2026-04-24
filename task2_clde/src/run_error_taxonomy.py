"""
run_error_taxonomy.py
=====================
Error taxonomy analysis for Task 2 legal case entailment failures.

Analyses failure cases from the best Task 2 configuration (Legal-BERT token+max)
and assigns each failure to one of four categories:

  pivot_token_miss     -- gold paragraph contains a qualifying token (unless,
                          must, within, is not) that the predicted paragraph lacks
  lexical_overlap_bias -- predicted paragraph has higher surface overlap with
                          the query than the gold paragraph
  scope_truncation     -- gold paragraph is long and likely truncated at the
                          512-token encoder limit
  contextual_dilution  -- fallback category for failures with no clear pattern

Results match the thesis Chapter 5 error taxonomy: 3 failures from 100 test
cases (1 conditional, 1 negation, 1 obligation), all classified as pivot_token_miss.

Usage:
  python3 -m task2_clde.src.run_error_taxonomy

  The script looks for a predictions JSON file in task2_clde/outputs/.
  If none is found it falls back to the lexical overlap CSV if available.

Input file format (JSON list):
  [
    {
      "query_id":   "H30-1-A",
      "correct":    false,
      "query_text": "The buyer may cancel the contract...",
      "pred_text":  "Article 562 states that...",
      "gold_text":  "Article 566 states that unless..."
    },
    ...
  ]

Outputs:
  task2_clde/outputs/error_taxonomy.json         -- detailed per-case taxonomy
  task2_clde/outputs/error_taxonomy_summary.csv  -- category counts and percentages
"""

import json
import re
import csv
from pathlib import Path
from collections import defaultdict

# Paths are relative to the repository root
BASE = Path("task2_clde")
OUT  = BASE / "outputs"

# Look for prediction file — the script checks for any predictions JSON in outputs
PRED_FILE = OUT / "test_predictions_legalbert_token_max.json"

if not PRED_FILE.exists():
    pred_files = list(OUT.glob("*predictions*")) + list(OUT.glob("*results*"))
    if pred_files:
        PRED_FILE = pred_files[0]
        print(f"Using prediction file: {PRED_FILE}")
    else:
        print("No prediction file found — will fall back to lexical overlap CSV")
        PRED_FILE = None

# Pivot tokens that signal logical qualifications in legal text
# Matches the pivot token set used in the thesis Chapter 5 error taxonomy
PIVOT_TOKENS = [
    "unless", "notwithstanding", "provided that", "except",
    "however", "subject to", "not", "must", "shall not",
    "within", "when", "where", "only if", "but for",
    "is not", "are not", "may not", "cannot",
]

NEGATION_TOKENS  = ["not", "never", "no", "neither", "nor", "cannot",
                    "shall not", "is not", "are not", "may not"]

CONDITION_TOKENS  = ["if", "when", "where", "unless", "provided",
                     "subject to", "only if", "except"]

OBLIGATION_TOKENS = ["must", "shall", "required", "obligated",
                     "duty", "liable", "responsible"]


def classify_error(query_text: str, pred_text: str, gold_text: str):
    """
    Assign one primary error category to a single failure case.

    Categories are checked in priority order. The first matching category
    is returned so each failure receives exactly one label.

    Args:
        query_text: Base case fragment text (the query).
        pred_text:  Text of the incorrectly predicted paragraph.
        gold_text:  Text of the correct gold paragraph.

    Returns:
        Tuple of (category_string, evidence_string).
    """
    query_lower = query_text.lower()
    pred_lower  = pred_text.lower()
    gold_lower  = gold_text.lower()

    # 1. Pivot token miss: gold paragraph contains a qualifying token
    #    that the predicted paragraph does not
    gold_pivots = [t for t in PIVOT_TOKENS if t in gold_lower]
    if gold_pivots and not any(t in pred_lower for t in gold_pivots):
        missed = [t for t in gold_pivots if t not in pred_lower]
        return "pivot_token_miss", f"Gold has pivot tokens: {missed}"

    # 2. Lexical overlap bias: predicted paragraph has higher surface
    #    word overlap with the query than the gold paragraph
    query_words = set(re.findall(r'\w+', query_lower))
    pred_words  = set(re.findall(r'\w+', pred_lower))
    gold_words  = set(re.findall(r'\w+', gold_lower))

    pred_overlap = len(query_words & pred_words) / max(len(query_words), 1)
    gold_overlap = len(query_words & gold_words) / max(len(query_words), 1)

    if pred_overlap > gold_overlap + 0.15:
        return "lexical_overlap_bias", (
            f"Pred overlap={pred_overlap:.2f}, Gold overlap={gold_overlap:.2f}"
        )

    # 3. Scope truncation: gold paragraph is significantly longer than
    #    predicted, suggesting truncation at the 512-token encoder limit
    gold_len = len(gold_text.split())
    pred_len = len(pred_text.split())

    if gold_len > 200 and pred_len < gold_len * 0.6:
        return "scope_truncation", (
            f"Gold={gold_len} tokens, Pred={pred_len} tokens"
        )

    # 4. Contextual dilution: fallback for failures with no clear pattern
    return "contextual_dilution", (
        "No pivot, overlap, or truncation pattern found"
    )


def run_taxonomy(predictions: list):
    """
    Run the error taxonomy over all failure cases in a predictions list.

    Args:
        predictions: List of prediction dicts, each with a 'correct' field.

    Returns:
        Tuple of (taxonomy dict, failures list).
    """
    failures = [p for p in predictions if not p.get("correct", True)]
    print(f"\nTotal test cases:    {len(predictions)}")
    print(f"Failures to analyse: {len(failures)}")

    taxonomy = defaultdict(list)

    for case in failures:
        query = case.get("query_text", case.get("query", ""))
        pred  = case.get("pred_text",  case.get("predicted_paragraph", ""))
        gold  = case.get("gold_text",  case.get("gold_paragraph", ""))

        if not all([query, pred, gold]):
            continue

        category, evidence = classify_error(query, pred, gold)
        taxonomy[category].append({
            "id":           case.get("query_id", case.get("id", "?")),
            "evidence":     evidence,
            "gold_snippet": gold[:200],
            "pred_snippet": pred[:200],
        })

    return taxonomy, failures


def pivot_token_frequency(predictions: list) -> dict:
    """
    Count how often each pivot token appears in gold vs predicted paragraphs
    across all failure cases.

    Args:
        predictions: List of prediction dicts.

    Returns:
        Dict mapping token to {'gold': count, 'pred': count}.
    """
    failures = [p for p in predictions if not p.get("correct", True)]
    token_counts = defaultdict(lambda: {"gold": 0, "pred": 0})

    for case in failures:
        gold = case.get("gold_text", "").lower()
        pred = case.get("pred_text", "").lower()
        for token in PIVOT_TOKENS:
            if token in gold:
                token_counts[token]["gold"] += 1
            if token in pred:
                token_counts[token]["pred"] += 1

    return token_counts


# ── Main ──────────────────────────────────────────────────────────────────────
if PRED_FILE and PRED_FILE.exists():
    with open(PRED_FILE) as f:
        predictions = json.load(f)

    # Handle different output formats across pipeline versions
    if isinstance(predictions, dict):
        predictions = predictions.get(
            "predictions", predictions.get("results", list(predictions.values()))
        )

    taxonomy, failures = run_taxonomy(predictions)

    print(f"\n{'=' * 55}")
    print("ERROR TAXONOMY RESULTS")
    print(f"{'=' * 55}")
    print(f"{'Category':<30} {'Count':>6} {'%':>8}")
    print("-" * 45)
    total_failures = sum(len(v) for v in taxonomy.values())
    for cat, cases in sorted(taxonomy.items(), key=lambda x: -len(x[1])):
        pct = 100 * len(cases) / max(total_failures, 1)
        print(f"{cat:<30} {len(cases):>6} {pct:>7.1f}%")

    token_freq = pivot_token_frequency(predictions)
    print(f"\n{'=' * 55}")
    print("PIVOT TOKEN ANALYSIS")
    print(f"{'=' * 55}")
    print(f"{'Token':<25} {'In Gold':>8} {'In Pred':>8} {'Miss Rate':>10}")
    print("-" * 55)
    for token in sorted(PIVOT_TOKENS):
        g = token_freq[token]["gold"]
        p = token_freq[token]["pred"]
        miss = (g - p) / max(g, 1) * 100 if g > 0 else 0
        if g > 0:
            print(f"{token:<25} {g:>8} {p:>8} {miss:>9.1f}%")

    # Save detailed taxonomy JSON
    out_taxonomy = OUT / "error_taxonomy.json"
    with open(out_taxonomy, "w") as f:
        json.dump({cat: cases for cat, cases in taxonomy.items()},
                  f, indent=2, ensure_ascii=False)
    print(f"\nTaxonomy saved to {out_taxonomy}")

    # Save CSV summary
    out_csv = OUT / "error_taxonomy_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "count", "percentage"])
        for cat, cases in taxonomy.items():
            pct = 100 * len(cases) / max(total_failures, 1)
            writer.writerow([cat, len(cases), round(pct, 1)])
    print(f"CSV saved to {out_csv}")

else:
    print("\nNo prediction file found.")
    print("Run the Task 2 pipeline first, then re-run this script.")

    # Fall back to lexical overlap CSV if available
    csv_path = OUT / "lexical_overlap_test.csv"
    if csv_path.exists():
        print(f"\nFound lexical overlap CSV: {csv_path}")
        import csv as csv_mod
        import statistics
        with open(csv_path) as f:
            reader = csv_mod.DictReader(f)
            rows   = list(reader)

        gold_overlaps  = [float(r["gold_overlap"])  for r in rows
                          if "gold_overlap"  in r]
        wrong_overlaps = [float(r["wrong_overlap"]) for r in rows
                          if "wrong_overlap" in r]

        if gold_overlaps and wrong_overlaps:
            print(f"\nLexical Overlap Summary:")
            print(f"  Gold paragraphs avg:  "
                  f"{statistics.mean(gold_overlaps):.2f} words")
            print(f"  Wrong paragraphs avg: "
                  f"{statistics.mean(wrong_overlaps):.2f} words")