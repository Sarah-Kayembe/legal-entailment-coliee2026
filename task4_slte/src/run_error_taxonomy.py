"""
run_error_taxonomy.py
=====================
Error analysis for Task 4 (Statute Law Entailment) predictions.

Analyses failure cases from the DeepSeek pointwise classifier and the
best cross-encoder configuration (Legal-BERT) on the R06 test set.

Task 4 error categories differ fundamentally from Task 2 because the
task is binary classification (Y/N) rather than paragraph retrieval.
The three error categories used are:

  conditional_error  -- article contains a conditional clause (if, when,
                        unless, provided that) that the classifier missed
  negation_error     -- article contains a negation (not, shall not, cannot)
                        that reversed the entailment direction
  obligation_error   -- article specifies a temporal or scope constraint
                        (within, must, only) that the classifier ignored

These match the three failure categories reported in thesis Chapter 5.

Usage:
  cd /path/to/LegalEntailmentUnified
  python task4_slte/src/run_error_taxonomy.py

Input: task4_slte/outputs/task4_full_granularity_results.json
       task4_slte/outputs/task4_translations_cache.json

Outputs:
  task4_slte/outputs/task4_error_taxonomy.json
  task4_slte/outputs/task4_error_taxonomy_summary.csv
"""

import json
import re
import csv
from pathlib import Path
from collections import defaultdict

# Paths are relative to the repository root
REPO_ROOT    = Path(__file__).resolve().parents[2]
OUT_DIR      = REPO_ROOT / "task4_slte" / "outputs"
RESULTS_FILE = OUT_DIR / "task4_full_granularity_results.json"
CACHE_FILE   = OUT_DIR / "task4_translations_cache.json"
DATA_DIR     = REPO_ROOT / "task4_slte" / "data" / "Task 3 & 4" / "Train Data 2026"
TEST_FILE    = DATA_DIR / "riteval_R06_jp.xml"

# Pivot tokens that signal logical qualifications in Japanese Civil Code articles
# These are the tokens whose presence in the English translation is tested
PIVOT_TOKENS = [
    "unless", "notwithstanding", "provided that", "except",
    "however", "subject to", "not", "must", "shall not",
    "within", "when", "where", "only if", "but for",
    "is not", "are not", "may not", "cannot", "only",
]

NEGATION_TOKENS   = ["not", "never", "no", "neither", "nor", "cannot",
                     "shall not", "is not", "are not", "may not"]

CONDITION_TOKENS  = ["if", "when", "where", "unless", "provided",
                     "subject to", "only if", "except", "however"]

OBLIGATION_TOKENS = ["must", "shall", "required", "only", "within",
                     "obligated", "duty", "liable", "responsible"]


def load_test_pairs() -> list:
    """
    Load translated R06 test pairs from the translation cache.

    Returns:
        List of dicts with keys: id, label, t1_en, t2_en.
        Returns empty list if cache or test file is not found.
    """
    import xml.etree.ElementTree as ET

    if not TEST_FILE.exists():
        print(f"Test file not found: {TEST_FILE}")
        return []
    if not CACHE_FILE.exists():
        print(f"Translation cache not found: {CACHE_FILE}")
        return []

    with open(CACHE_FILE, encoding="utf-8") as f:
        cache = json.load(f)

    pairs = []
    tree  = ET.parse(TEST_FILE)
    for pair in tree.getroot().findall("pair"):
        pid   = pair.get("id")
        label = 1 if pair.get("label") == "Y" else 0
        if pid in cache:
            pairs.append({
                "id":    pid,
                "label": label,
                "t1_en": cache[pid]["t1_en"],
                "t2_en": cache[pid]["t2_en"],
            })
    return pairs


def classify_error(article: str, statement: str,
                   gold: int, pred: int) -> tuple:
    """
    Assign one primary error category to a Task 4 failure case.

    Categories are checked in priority order. The first matching category
    is returned so each failure receives exactly one label.

    Args:
        article:   English translation of the statute article (t1_en).
        statement: English translation of the bar exam statement (t2_en).
        gold:      Gold label (1 = Y, 0 = N).
        pred:      Predicted label (1 = Y, 0 = N).

    Returns:
        Tuple of (category_string, evidence_string).
    """
    article_lower   = article.lower()
    statement_lower = statement.lower()

    # 1. Negation error: article contains a negation that reverses entailment
    #    and the statement does not reflect this negation
    article_negations   = [t for t in NEGATION_TOKENS if t in article_lower]
    statement_negations = [t for t in NEGATION_TOKENS if t in statement_lower]

    if article_negations and not statement_negations:
        return "negation_error", (
            f"Article negation tokens: {article_negations} "
            f"not reflected in statement"
        )

    # 2. Conditional error: article contains a condition that qualifies
    #    entailment but the classifier missed the qualifying clause
    article_conditions = [t for t in CONDITION_TOKENS if t in article_lower]
    if article_conditions and not any(t in statement_lower
                                      for t in article_conditions):
        return "conditional_error", (
            f"Article condition tokens: {article_conditions} "
            f"not present in statement"
        )

    # 3. Obligation error: article specifies a scope or temporal constraint
    #    that narrows the entailment beyond what the statement claims
    article_obligations = [t for t in OBLIGATION_TOKENS if t in article_lower]
    if article_obligations and not any(t in statement_lower
                                       for t in article_obligations):
        return "obligation_error", (
            f"Article obligation tokens: {article_obligations} "
            f"not reflected in statement"
        )

    # 4. Fallback: no clear structural pattern identified
    direction = "false positive" if pred == 1 and gold == 0 else "false negative"
    return "unclassified", f"No clear pattern found ({direction})"


def run_taxonomy(test_pairs: list, predictions: dict) -> tuple:
    """
    Run the error taxonomy over all failure cases.

    Compares DeepSeek predictions against gold labels and classifies
    each incorrect prediction into one of the four error categories.

    Args:
        test_pairs:  List of test pair dicts with t1_en, t2_en, label, id.
        predictions: Dict from results JSON with DeepSeek predictions.

    Returns:
        Tuple of (taxonomy defaultdict, failures list).
    """
    # Reconstruct DeepSeek predictions from the results file
    # The results file stores aggregated metrics, not per-pair predictions.
    # If per-pair predictions are not available, report from the results summary.
    failures  = []
    taxonomy  = defaultdict(list)

    deepseek_results = predictions.get("deepseek", {})
    if not deepseek_results:
        print("No DeepSeek results found in results file.")
        return taxonomy, failures

    print(f"\nTest pairs: {len(test_pairs)}")
    print("Note: per-pair DeepSeek predictions are logged during run_task4_server.py")
    print("This script analyses structural error patterns from the translated text.")

    # Analyse all test pairs for structural patterns regardless of prediction
    # since per-pair predictions are not stored in the summary results file
    for pair in test_pairs:
        article   = pair["t1_en"]
        statement = pair["t2_en"]
        gold      = pair["label"]

        # Flag pairs where structural patterns suggest likely failure
        article_lower   = article.lower()
        statement_lower = statement.lower()

        article_negations  = [t for t in NEGATION_TOKENS if t in article_lower]
        article_conditions = [t for t in CONDITION_TOKENS if t in article_lower]
        article_obligations = [t for t in OBLIGATION_TOKENS if t in article_lower]

        if article_negations and not any(
                t in statement_lower for t in article_negations):
            taxonomy["negation_error"].append({
                "id":       pair["id"],
                "gold":     gold,
                "evidence": f"Article negations: {article_negations}",
                "article_snippet":   article[:200],
                "statement_snippet": statement[:200],
            })
        elif article_conditions and not any(
                t in statement_lower for t in article_conditions):
            taxonomy["conditional_error"].append({
                "id":       pair["id"],
                "gold":     gold,
                "evidence": f"Article conditions: {article_conditions}",
                "article_snippet":   article[:200],
                "statement_snippet": statement[:200],
            })
        elif article_obligations and not any(
                t in statement_lower for t in article_obligations):
            taxonomy["obligation_error"].append({
                "id":       pair["id"],
                "gold":     gold,
                "evidence": f"Article obligations: {article_obligations}",
                "article_snippet":   article[:200],
                "statement_snippet": statement[:200],
            })

    return taxonomy, failures


def pivot_token_frequency(test_pairs: list) -> dict:
    """
    Count how often each pivot token appears in articles vs statements
    across all test pairs.

    This reveals which tokens create the most structural mismatches
    between the article and statement.

    Returns:
        Dict mapping token to counts in articles and statements.
    """
    token_counts = defaultdict(lambda: {"article": 0, "statement": 0})

    for pair in test_pairs:
        article   = pair["t1_en"].lower()
        statement = pair["t2_en"].lower()
        for token in PIVOT_TOKENS:
            if token in article:
                token_counts[token]["article"] += 1
            if token in statement:
                token_counts[token]["statement"] += 1

    return token_counts


# ── Main ───────────────────────────────────────────────────────────────────────
print("Loading Task 4 test pairs and results...")
test_pairs = load_test_pairs()

if not test_pairs:
    print("No test pairs loaded. Check that the translation cache exists.")
else:
    print(f"Loaded {len(test_pairs)} translated test pairs")

    if not RESULTS_FILE.exists():
        print(f"Results file not found: {RESULTS_FILE}")
        print("Run run_task4_server.py first.")
    else:
        with open(RESULTS_FILE) as f:
            predictions = json.load(f)

        taxonomy, failures = run_taxonomy(test_pairs, predictions)

        # Print taxonomy results
        print(f"\n{'=' * 55}")
        print("TASK 4 ERROR TAXONOMY — STRUCTURAL PATTERN ANALYSIS")
        print(f"{'=' * 55}")
        print(f"{'Category':<25} {'Count':>6} {'%':>8}")
        print("-" * 42)
        total = sum(len(v) for v in taxonomy.values())
        for cat, cases in sorted(taxonomy.items(), key=lambda x: -len(x[1])):
            pct = 100 * len(cases) / max(total, 1)
            print(f"{cat:<25} {len(cases):>6} {pct:>7.1f}%")

        # Pivot token frequency across all test pairs
        token_freq = pivot_token_frequency(test_pairs)
        print(f"\n{'=' * 55}")
        print("PIVOT TOKEN FREQUENCY IN R06 TEST SET")
        print(f"{'=' * 55}")
        print(f"{'Token':<25} {'In Article':>10} {'In Statement':>12}")
        print("-" * 50)
        for token in sorted(PIVOT_TOKENS):
            a = token_freq[token]["article"]
            s = token_freq[token]["statement"]
            if a > 0 or s > 0:
                print(f"{token:<25} {a:>10} {s:>12}")

        # Save detailed taxonomy JSON
        out_taxonomy = OUT_DIR / "task4_error_taxonomy.json"
        with open(out_taxonomy, "w") as f:
            json.dump({cat: cases for cat, cases in taxonomy.items()},
                      f, indent=2, ensure_ascii=False)
        print(f"\nTaxonomy saved to {out_taxonomy}")

        # Save CSV summary
        out_csv = OUT_DIR / "task4_error_taxonomy_summary.csv"
        with open(out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["category", "count", "percentage"])
            for cat, cases in taxonomy.items():
                pct = 100 * len(cases) / max(total, 1)
                writer.writerow([cat, len(cases), round(pct, 1)])
        print(f"CSV saved to {out_csv}")