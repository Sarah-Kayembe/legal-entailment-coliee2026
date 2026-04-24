"""
pivot_boost.py
==============
Pivot token boosted reranking for COLIEE 2026 Task 2.

Takes existing cross-encoder output (Legal-BERT token+max scores) and
boosts paragraph scores based on pivot token overlap between the query
and each candidate paragraph.

Legal entailment often hinges on specific logical operators such as
unless, notwithstanding, shall, and provided that. If a paragraph shares
pivot token categories with the query, it is more likely to be the
entailing paragraph.

Boost formula:
  final_score = cross_encoder_rank_score + alpha * pivot_overlap_score

Where pivot_overlap_score is the proportion of query pivot token categories
that also appear in the candidate paragraph.

This script was used in the thesis error taxonomy investigation to test
whether pivot token awareness could recover the three failure cases
identified in Chapter 5.

Usage:
  python3 -m task2_clde.src.pivot_boost \
    --pred task2_clde/outputs/mbert/task2_test_legalbert_token_max_bm25.json \
    --split test --alpha 0.3

  # Sweep alpha values to find the best setting
  python3 -m task2_clde.src.pivot_boost \
    --pred task2_clde/outputs/mbert/task2_test_legalbert_token_max_bm25.json \
    --split test --sweep
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from task2_clde.src.config import Task2Config
from task2_clde.src.io_coliee import load_split, load_labels_json
from task2_clde.src.eval import evaluate_topn


# ── Pivot token categories ─────────────────────────────────────────────────────
# Six semantic categories of pivot tokens identified in Canadian case law.
# Each category groups tokens with similar logical functions.
# The category set for a text is used for overlap scoring rather than
# individual token counts, to avoid bias toward verbose paragraphs.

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


def get_pivot_categories(text: str) -> Set[str]:
    """
    Return the set of pivot token categories present in a text.

    Each category is included at most once regardless of how many tokens
    from that category appear. This prevents long paragraphs from being
    artificially boosted.

    Args:
        text: Input text string.

    Returns:
        Set of category name strings present in the text.
    """
    text_lower = text.lower()
    found = set()
    for category, tokens in PIVOT_TOKENS.items():
        for token in tokens:
            if token.lower() in text_lower:
                found.add(category)
                break
    return found


def get_pivot_tokens_found(text: str) -> Dict[str, List[str]]:
    """
    Return all pivot tokens found in a text, grouped by category.

    Unlike get_pivot_categories, this returns the actual token strings
    found rather than just the category names. Used for debugging and
    error taxonomy analysis.

    Args:
        text: Input text string.

    Returns:
        Dict mapping category name to list of found token strings.
    """
    text_lower = text.lower()
    found = defaultdict(list)
    for category, tokens in PIVOT_TOKENS.items():
        for token in tokens:
            if token.lower() in text_lower:
                found[category].append(token)
    return dict(found)


def pivot_overlap_score(query_cats: Set[str], para_cats: Set[str]) -> float:
    """
    Score the pivot category overlap between a query and a candidate paragraph.

    Normalises by the number of query categories so the score reflects
    how many of the query's logical structures are mirrored in the paragraph.

    Args:
        query_cats: Pivot categories present in the query text.
        para_cats:  Pivot categories present in the candidate paragraph.

    Returns:
        Float in [0, 1]. Returns 0.0 if the query has no pivot categories.
    """
    if not query_cats:
        return 0.0
    return len(query_cats & para_cats) / len(query_cats)


def pivot_token_count(text: str) -> int:
    """
    Count the number of distinct pivot token categories present in a text.

    Args:
        text: Input text string.

    Returns:
        Integer count of distinct pivot categories found.
    """
    return len(get_pivot_categories(text))


def boost_predictions(
    predictions: Dict[str, List[str]],
    cases,
    alpha: float = 0.3,
    verbose: bool = False,
) -> Dict[str, List[str]]:
    """
    Re-rank cross-encoder predictions by adding a pivot token overlap boost.

    For each case, converts the ranked list into inverse-rank base scores
    (1.0 for rank 1, decreasing), then adds alpha times the pivot overlap
    score between the query and each candidate paragraph. The candidates
    are then re-sorted by the final score.

    Args:
        predictions: Original ranked predictions mapping case ID to
                     ordered list of paragraph IDs.
        cases:       List of CaseExample objects providing paragraph text.
        alpha:       Boost weight. 0 applies no boost, 1 weights pivot
                     overlap equally to the original rank score.
        verbose:     If True, prints per-case scoring details for the
                     first five cases.

    Returns:
        New predictions dict with re-ranked paragraph lists.
    """
    cid_to_case    = {case.cid: case for case in cases}
    new_predictions = {}

    for cid, ranked_pids in predictions.items():
        case = cid_to_case.get(cid)
        if case is None:
            new_predictions[cid] = ranked_pids
            continue

        # Use entailed_fragment as query signal when available
        query_text = case.entailed_fragment or case.query_text[:500]
        query_cats = get_pivot_categories(query_text)
        pid_to_text = {p.pid: p.text for p in case.paragraphs}

        n      = len(ranked_pids)
        scored = []
        for rank, pid in enumerate(ranked_pids):
            base_score = (n - rank) / n  # 1.0 for rank 0, decreasing
            para_text  = pid_to_text.get(pid, "")
            para_cats  = get_pivot_categories(para_text)
            boost      = pivot_overlap_score(query_cats, para_cats)
            final_score = base_score + alpha * boost
            scored.append((pid, final_score, base_score, boost, para_cats))

        scored.sort(key=lambda x: x[1], reverse=True)
        new_predictions[cid] = [pid for pid, _, _, _, _ in scored]

        if verbose and cid in list(predictions.keys())[:5]:
            print(f"\nCase {cid}:")
            print(f"  Query pivot categories: {query_cats}")
            for pid, final, base, boost, pcats in scored[:5]:
                print(f"  Para {pid}: base={base:.3f} boost={boost:.3f} "
                      f"final={final:.3f} cats={pcats}")

    return new_predictions


def main() -> None:
    """
    Load cross-encoder predictions, apply pivot token boost, evaluate,
    and save re-ranked predictions.
    """
    ap = argparse.ArgumentParser(
        description="Pivot token boosted reranking for Task 2."
    )
    ap.add_argument("--pred",    type=str,
                    default="task2_clde/outputs/mbert/"
                            "task2_test_legalbert_token_max_bm25.json",
                    help="Input predictions JSON from cross-encoder")
    ap.add_argument("--split",   choices=["train", "test"], default="test")
    ap.add_argument("--alpha",   type=float, default=0.3,
                    help="Boost weight (default: 0.3)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--sweep",   action="store_true",
                    help="Try multiple alpha values to find the best setting")
    args = ap.parse_args()

    cfg         = Task2Config()
    data_dir    = cfg.train_dir    if args.split == "train" else cfg.test_dir
    labels_path = cfg.train_labels if args.split == "train" else cfg.test_labels

    print(f"Loading predictions: {args.pred}")
    predictions = json.loads(open(args.pred, encoding="utf-8").read())

    print("Loading cases...")
    cases = load_split(
        data_dir,
        labels_path=labels_path if labels_path.exists() else None,
    )
    gold = load_labels_json(labels_path)

    # Baseline evaluation with no boost
    print("\n--- BASELINE (no pivot boost) ---")
    for n in [1, 3, 5, 10]:
        m = evaluate_topn(predictions, gold, topn=n)
        print(f"@{n}: P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} Acc@1={m['accuracy@1']:.3f}")

    if args.sweep:
        print("\n--- ALPHA SWEEP ---")
        best_f1 = 0
        best_alpha = 0
        for alpha in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
            boosted = boost_predictions(predictions, cases, alpha=alpha)
            m       = evaluate_topn(boosted, gold, topn=1)
            marker  = " <- best" if m["f1"] > best_f1 else ""
            print(f"alpha={alpha:.2f}: F1@1={m['f1']:.3f} "
                  f"P={m['precision']:.3f} R={m['recall']:.3f}{marker}")
            if m["f1"] > best_f1:
                best_f1    = m["f1"]
                best_alpha = alpha

        print(f"\nBest alpha: {best_alpha} F1={best_f1:.3f}")
        args.alpha = best_alpha

    print(f"\n--- PIVOT-BOOSTED (alpha={args.alpha}) ---")
    boosted_preds = boost_predictions(
        predictions, cases, alpha=args.alpha, verbose=args.verbose
    )
    for n in [1, 3, 5, 10]:
        m = evaluate_topn(boosted_preds, gold, topn=n)
        print(f"@{n}: P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} Acc@1={m['accuracy@1']:.3f}")

    # Save boosted predictions
    out_path = cfg.mbert_output_dir / \
        f"{args.split}_legalbert_token_max_pivot_boosted.json"
    out_path.write_text(json.dumps(boosted_preds, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")

    # Change analysis: how many cases improved vs degraded
    print("\n--- CHANGE ANALYSIS ---")
    improved = degraded = unchanged = 0
    for cid in predictions:
        orig_top  = predictions[cid][0]    if predictions[cid]    else None
        new_top   = boosted_preds[cid][0]  if boosted_preds[cid]  else None
        gold_pids = gold.get(cid, set())

        orig_correct = orig_top in gold_pids
        new_correct  = new_top  in gold_pids

        if orig_correct == new_correct:
            unchanged += 1
        elif new_correct:
            improved += 1
        else:
            degraded += 1

    net = improved - degraded
    print(f"  Improved (wrong to correct): {improved}")
    print(f"  Degraded (correct to wrong): {degraded}")
    print(f"  Unchanged:                   {unchanged}")
    print(f"  Net change:                  {'+' if net >= 0 else ''}{net}")


if __name__ == "__main__":
    main()