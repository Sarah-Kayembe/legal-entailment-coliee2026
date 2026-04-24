"""
pivot_token_analysis.py
=======================
Pivot token error analysis for COLIEE 2026 Task 2.

Analyses failure cases from the best system configuration (Legal-BERT
token+max) to determine whether the gold paragraphs contain legal pivot
tokens that the system missed. This analysis feeds directly into the
error taxonomy reported in thesis Chapter 5.

Pivot tokens are logical operators in legal text that qualify or reverse
the meaning of a general rule:
  conditional -- unless, provided that, subject to, when, where
  override    -- notwithstanding, despite, regardless of
  negation    -- shall not, must not, cannot, is not, no person
  limitation  -- except, save for, other than, only if
  obligation  -- shall, must, is required to, is entitled to
  temporal    -- within, before, after, forthwith

Usage:
  python3 -m task2_clde.src.pivot_token_analysis \
    --pred task2_clde/outputs/mbert/task2_test_legalbert_token_max_bm25.json \
    --split test

  # Save full analysis to JSON
  python3 -m task2_clde.src.pivot_token_analysis \
    --pred task2_clde/outputs/mbert/task2_test_legalbert_token_max_bm25.json \
    --split test --save task2_clde/outputs/pivot_analysis.json
"""

import argparse
import json
import re
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple

from task2_clde.src.config import Task2Config
from task2_clde.src.io_coliee import load_split, load_labels_json


# ── Pivot token categories ─────────────────────────────────────────────────────
# Six semantic categories of legal pivot tokens.
# Matches the categories used in pivot_boost.py and the thesis error taxonomy.

PIVOT_TOKENS = {
    "conditional": [
        "unless", "provided that", "subject to", "if and only if",
        "on condition that", "in the event that", "where", "when",
        "in circumstances where", "in cases where",
    ],
    "override": [
        "notwithstanding", "despite", "regardless of", "irrespective of",
        "in spite of", "without prejudice to", "nothing in this",
    ],
    "negation": [
        "shall not", "must not", "does not", "do not", "cannot",
        "no person", "no one", "not be", "is not", "are not",
        "neither", "nor ", "never", "fails to",
    ],
    "limitation": [
        "except", "save for", "other than", "excluding", "with the exception",
        "unless otherwise", "subject to subsection", "subject to section",
        "limited to", "only if", "only where",
    ],
    "obligation": [
        "shall", "must", "is required to", "is obligated to",
        "has a duty to", "is liable to", "is entitled to",
        "has the right to", "may ", "is permitted to",
    ],
    "temporal": [
        "within", "before", "after", "no later than", "not earlier than",
        "at the time", "upon", "immediately", "forthwith",
    ],
}

# Flat list of all pivot tokens for fast counting
ALL_PIVOTS = [t for tokens in PIVOT_TOKENS.values() for t in tokens]


def find_pivot_tokens(text: str) -> Dict[str, List[str]]:
    """
    Find all pivot tokens present in a text, grouped by category.

    Args:
        text: Input text string.

    Returns:
        Dict mapping category name to list of found token strings.
        Categories with no matches are omitted.
    """
    text_lower = text.lower()
    found      = defaultdict(list)
    for category, tokens in PIVOT_TOKENS.items():
        for token in tokens:
            if token.lower() in text_lower:
                found[category].append(token)
    return dict(found)


def count_pivot_tokens(text: str) -> int:
    """
    Count the total number of distinct pivot tokens present in a text.

    Args:
        text: Input text string.

    Returns:
        Integer count of pivot token matches across all categories.
    """
    text_lower = text.lower()
    return sum(1 for t in ALL_PIVOTS if t.lower() in text_lower)


def analyze_errors(
    predictions: Dict[str, List[str]],
    gold: Dict[str, Set[str]],
    cases,
) -> dict:
    """
    Analyse failure cases to determine whether missed pivot tokens
    explain why the system ranked the wrong paragraph first.

    For each case, compares the pivot token profile of the top-1 predicted
    paragraph against the gold paragraph. Tracks how often the gold
    paragraph has more pivot tokens than the predicted paragraph, which
    pivot categories are most commonly missed, and which specific tokens
    appear most often in gold paragraphs the system failed to retrieve.

    Args:
        predictions: Dict mapping case ID to ranked list of paragraph IDs.
        gold:        Dict mapping case ID to set of correct paragraph IDs.
        cases:       List of CaseExample objects providing paragraph text.

    Returns:
        Dict with keys: correct, wrong, empty_pred, summary, pivot_analysis.
    """
    pid_to_text = {}
    cid_to_case = {}
    for case in cases:
        cid_to_case[case.cid] = case
        for p in case.paragraphs:
            pid_to_text[(case.cid, p.pid)] = p.text

    results = {
        "correct":       [],
        "wrong":         [],
        "empty_pred":    [],
        "summary":       {},
        "pivot_analysis": {},
    }

    correct_pivot_counts    = []
    wrong_pivot_counts_gold = []
    wrong_pivot_counts_pred = []

    for cid, pred_pids in predictions.items():
        gold_pids = gold.get(cid, set())
        if not gold_pids:
            continue

        is_correct = any(p in gold_pids for p in pred_pids)

        if not pred_pids:
            results["empty_pred"].append(cid)
            continue

        pred_pid = pred_pids[0]
        gold_pid = list(gold_pids)[0]

        pred_text = pid_to_text.get((cid, pred_pid), "")
        gold_text = pid_to_text.get((cid, gold_pid), "")

        pred_pivots      = find_pivot_tokens(pred_text)
        gold_pivots      = find_pivot_tokens(gold_text)
        pred_pivot_count = count_pivot_tokens(pred_text)
        gold_pivot_count = count_pivot_tokens(gold_text)

        entry = {
            "cid":               cid,
            "pred_pid":          pred_pid,
            "gold_pid":          gold_pid,
            "pred_pivots":       pred_pivots,
            "gold_pivots":       gold_pivots,
            "pred_pivot_count":  pred_pivot_count,
            "gold_pivot_count":  gold_pivot_count,
            "gold_has_more_pivots": gold_pivot_count > pred_pivot_count,
            "missed_categories": [c for c in gold_pivots if c not in pred_pivots],
            "pred_text_snippet": pred_text[:200] if pred_text else "",
            "gold_text_snippet": gold_text[:200] if gold_text else "",
        }

        if is_correct:
            results["correct"].append(entry)
            correct_pivot_counts.append(gold_pivot_count)
        else:
            results["wrong"].append(entry)
            wrong_pivot_counts_gold.append(gold_pivot_count)
            wrong_pivot_counts_pred.append(pred_pivot_count)

    n_correct = len(results["correct"])
    n_wrong   = len(results["wrong"])
    n_total   = n_correct + n_wrong

    gold_richer  = sum(1 for e in results["wrong"] if e["gold_has_more_pivots"])
    missed_cats  = Counter(cat for e in results["wrong"]
                           for cat in e["missed_categories"])
    missed_tokens = Counter(t for e in results["wrong"]
                            for tokens in e["gold_pivots"].values()
                            for t in tokens)

    results["summary"] = {
        "total_cases":    n_total,
        "correct":        n_correct,
        "wrong":          n_wrong,
        "accuracy":       n_correct / n_total if n_total > 0 else 0,
        "wrong_where_gold_has_more_pivots": gold_richer,
        "pct_wrong_gold_richer": gold_richer / n_wrong * 100 if n_wrong > 0 else 0,
        "avg_pivot_count_correct_gold": (
            sum(correct_pivot_counts) / len(correct_pivot_counts)
            if correct_pivot_counts else 0
        ),
        "avg_pivot_count_wrong_gold": (
            sum(wrong_pivot_counts_gold) / len(wrong_pivot_counts_gold)
            if wrong_pivot_counts_gold else 0
        ),
        "avg_pivot_count_wrong_pred": (
            sum(wrong_pivot_counts_pred) / len(wrong_pivot_counts_pred)
            if wrong_pivot_counts_pred else 0
        ),
        "most_missed_categories": missed_cats.most_common(5),
        "most_missed_tokens":     missed_tokens.most_common(10),
    }

    return results


def print_report(results: dict, show_examples: int = 5) -> None:
    """
    Print a human-readable pivot token analysis report.

    Args:
        results:       Output dict from analyze_errors.
        show_examples: Number of failure cases to print in detail.
    """
    s = results["summary"]

    print("=" * 70)
    print("PIVOT TOKEN ERROR ANALYSIS")
    print("=" * 70)

    print(f"\nOVERALL PERFORMANCE")
    print(f"  Total cases:     {s['total_cases']}")
    print(f"  Correct (top-1): {s['correct']} ({s['accuracy'] * 100:.1f}%)")
    print(f"  Wrong (top-1):   {s['wrong']}")

    print(f"\nPIVOT TOKEN ANALYSIS (wrong cases only)")
    print(f"  Cases where gold paragraph had more pivot tokens than prediction:")
    print(f"    {s['wrong_where_gold_has_more_pivots']} / {s['wrong']} "
          f"({s['pct_wrong_gold_richer']:.1f}%)")
    print(f"\n  Average pivot token count in gold paragraph:")
    print(f"    Correct cases:          {s['avg_pivot_count_correct_gold']:.2f}")
    print(f"    Wrong cases (gold):     {s['avg_pivot_count_wrong_gold']:.2f}")
    print(f"    Wrong cases (predicted): {s['avg_pivot_count_wrong_pred']:.2f}")

    print(f"\nMOST MISSED PIVOT CATEGORIES")
    for cat, count in s["most_missed_categories"]:
        print(f"  {cat:15s}: {count} cases")

    print(f"\nMOST MISSED PIVOT TOKENS")
    for token, count in s["most_missed_tokens"]:
        print(f"  '{token:30s}': {count} cases")

    print(f"\nEXAMPLES OF WRONG PREDICTIONS")
    print("-" * 70)
    for e in results["wrong"][:show_examples]:
        print(f"\nCase {e['cid']}:")
        print(f"  Predicted (para {e['pred_pid']}): {e['pred_text_snippet'][:150]}...")
        print(f"  Gold      (para {e['gold_pid']}): {e['gold_text_snippet'][:150]}...")
        if e["gold_pivots"]:
            print(f"  Gold pivot tokens:    {e['gold_pivots']}")
        if e["pred_pivots"]:
            print(f"  Predicted pivot tokens: {e['pred_pivots']}")
        if e["missed_categories"]:
            print(f"  Missed categories:    {e['missed_categories']}")


def main() -> None:
    """
    Load predictions, run pivot token error analysis, print report,
    and optionally save full results to JSON.
    """
    ap = argparse.ArgumentParser(
        description="Pivot token error analysis for Task 2."
    )
    ap.add_argument("--pred",     type=str,
                    default="task2_clde/outputs/mbert/"
                            "task2_test_legalbert_token_max_bm25.json",
                    help="Path to predictions JSON file")
    ap.add_argument("--split",    choices=["train", "test"], default="test")
    ap.add_argument("--examples", type=int, default=5,
                    help="Number of failure examples to print in detail")
    ap.add_argument("--save",     type=str, default=None,
                    help="Save full analysis to this JSON file path")
    args = ap.parse_args()

    cfg         = Task2Config()
    data_dir    = cfg.train_dir    if args.split == "train" else cfg.test_dir
    labels_path = cfg.train_labels if args.split == "train" else cfg.test_labels

    print(f"Loading predictions: {args.pred}")
    predictions = json.loads(open(args.pred, encoding="utf-8").read())

    print(f"Loading cases from: {data_dir}")
    cases = load_split(
        data_dir,
        labels_path=labels_path if labels_path.exists() else None,
    )

    print(f"Loading labels: {labels_path}")
    gold = load_labels_json(labels_path)

    print(f"Analysing {len(predictions)} predictions...\n")
    results = analyze_errors(predictions, gold, cases)
    print_report(results, show_examples=args.examples)

    if args.save:
        save_data = {
            "summary":     results["summary"],
            "wrong_cases": [
                {k: v for k, v in e.items()
                 if k not in ["pred_text_snippet", "gold_text_snippet"]}
                for e in results["wrong"]
            ],
        }
        open(args.save, "w").write(json.dumps(save_data, indent=2))
        print(f"\nFull analysis saved to: {args.save}")


if __name__ == "__main__":
    main()