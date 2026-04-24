"""
eval.py
=======
Evaluation metrics for COLIEE Task 2 legal case entailment.

Implements macro-averaged precision, recall, and F1 at rank N (P@N, R@N, F1@N)
and accuracy at rank 1 (Acc@1), following the official COLIEE evaluation protocol.

Because each Task 2 case has exactly one correct paragraph and the system
returns exactly one top prediction, P@1, R@1, F1@1, and Acc@1 are numerically
identical. Differences appear only at N > 1.

This module is imported by all pipeline scripts for consistent metric reporting.
It can also be run directly to evaluate any saved predictions JSON file.

Usage:
  python3 -m task2_clde.src.eval \\
      --pred task2_clde/outputs/llm/task2_test_llm.json \\
      --split test --eval_topn 1
"""

import argparse
import json
from typing import Dict, List, Set, Tuple

from task2_clde.src.config import Task2Config
from task2_clde.src.io_coliee import load_labels_json


def prf_from_sets(pred: Set[str], gold: Set[str]) -> Tuple[float, float, float]:
    """
    Compute precision, recall, and F1 from predicted and gold paragraph sets.

    Handles edge cases where either set is empty:
        both empty  -> (1.0, 1.0, 1.0)  perfect match on nothing
        pred empty  -> (0.0, 0.0, 0.0)  no prediction made
        gold empty  -> (0.0, 0.0, 0.0)  no gold answer exists

    Args:
        pred: Set of predicted paragraph IDs.
        gold: Set of gold paragraph IDs.

    Returns:
        Tuple of (precision, recall, F1) as floats in [0, 1].
    """
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    if not pred or not gold:
        return 0.0, 0.0, 0.0

    tp        = len(pred & gold)
    precision = tp / len(pred)
    recall    = tp / len(gold)
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) else 0.0)
    return precision, recall, f1


def evaluate_topn(
    predictions: Dict[str, List[str]],
    gold: Dict[str, Set[str]],
    topn: int = 5,
) -> Dict[str, float]:
    """
    Evaluate ranked predictions against gold labels at cutoff N.

    For each case, the top-N predicted paragraph IDs are compared against
    the gold set. Metrics are macro-averaged across all cases that have
    gold labels.

    Args:
        predictions: Dict mapping case ID to ranked list of paragraph IDs.
        gold:        Dict mapping case ID to set of correct paragraph IDs.
        topn:        Rank cutoff for evaluation (default: 5).

    Returns:
        Dict with keys:
            total       -- number of evaluated cases
            correct@1   -- number of cases where rank-1 prediction is correct
            accuracy@1  -- correct@1 / total
            precision   -- macro-averaged P@N
            recall      -- macro-averaged R@N
            f1          -- macro-averaged F1@N
    """
    total       = 0
    correct_at_1 = 0
    sum_p = sum_r = sum_f1 = 0.0

    for cid, ranked in predictions.items():
        if cid not in gold:
            continue
        gold_set = gold[cid]
        if not gold_set:
            continue

        total += 1

        # Accuracy at rank 1: top prediction matches gold
        if ranked and ranked[0] in gold_set:
            correct_at_1 += 1

        pred_set = set(ranked[:topn])
        p, r, f1 = prf_from_sets(pred_set, gold_set)
        sum_p   += p
        sum_r   += r
        sum_f1  += f1

    if total == 0:
        return {
            "total":      0,
            "correct@1":  0,
            "accuracy@1": 0.0,
            "precision":  0.0,
            "recall":     0.0,
            "f1":         0.0,
        }

    return {
        "total":      total,
        "correct@1":  correct_at_1,
        "accuracy@1": correct_at_1 / total,
        "precision":  sum_p  / total,
        "recall":     sum_r  / total,
        "f1":         sum_f1 / total,
    }


def main() -> None:
    """
    Load a predictions JSON file and print evaluation metrics.

    Useful for evaluating any saved predictions file without rerunning
    the full pipeline.
    """
    ap = argparse.ArgumentParser(
        description="Evaluate saved Task 2 predictions against gold labels."
    )
    ap.add_argument("--pred",     type=str, required=True,
                    help="Path to predictions JSON file")
    ap.add_argument("--split",    choices=["train", "test"], default="train")
    ap.add_argument("--eval_topn", type=int, default=5,
                    help="Rank cutoff for evaluation (default: 5)")
    args = ap.parse_args()

    cfg = Task2Config()
    labels_path = cfg.train_labels if args.split == "train" else cfg.test_labels

    predictions: Dict[str, List[str]] = json.loads(
        open(args.pred, encoding="utf-8").read()
    )
    gold: Dict[str, Set[str]] = load_labels_json(labels_path)

    metrics = evaluate_topn(predictions, gold, topn=args.eval_topn)
    for key, val in metrics.items():
        print(f"{key}: {val}")


if __name__ == "__main__":
    main()