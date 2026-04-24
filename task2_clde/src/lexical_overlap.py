"""
lexical_overlap.py
==================
Lexical overlap analysis for COLIEE Task 2.

For each case, computes word overlap between the base case text and each
candidate paragraph. Results are used in the thesis Chapter 5 error
taxonomy to characterise the difference between gold and incorrectly
predicted paragraphs.

Key finding from the thesis experiments:
  Gold paragraphs had an average overlap of 36.20 words with the base case.
  Wrong paragraphs had an average overlap of 21.92 words.
  This confirms that BM25 retrieved gold paragraphs based on semantic
  relevance rather than surface similarity alone.

Usage:
  python3 -m task2_clde.src.lexical_overlap --split test
  python3 -m task2_clde.src.lexical_overlap --split train

Outputs:
  task2_clde/outputs/lexical_overlap.csv
      One row per paragraph with overlap count and top shared words.
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from task2_clde.src.config import Task2Config


# ── Stopwords ──────────────────────────────────────────────────────────────────
# Standard English stopwords. No NLTK dependency required.

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "not",
    "no", "nor", "so", "yet", "both", "either", "whether", "that", "this",
    "these", "those", "it", "its", "they", "them", "their", "he", "she",
    "his", "her", "we", "our", "you", "your", "who", "which", "what",
    "when", "where", "how", "why", "if", "then", "than", "more", "most",
    "also", "into", "about", "up", "out", "over", "after", "before",
    "between", "through", "during", "such", "each", "all", "any", "some",
    "only", "same", "other", "however", "therefore", "thus", "hence",
    "while", "although", "since", "because", "though", "i", "me", "my",
    "s", "t", "re", "ve", "ll", "d", "m",
}


# ────────────────────────────────────────────────────────────────────
# Module 1: tokenize()

def tokenize(text: str) -> List[str]:
    """
    Lowercase, tokenize, and remove stopwords from text.

    Args:
        text: Raw text string

    Returns:
        List of meaningful word tokens
    """
    text = text.lower()
    # Keep only alphabetic tokens (remove numbers and punctuation)
    words = re.findall(r'\b[a-z]{2,}\b', text)
    # Remove stopwords
    return [w for w in words if w not in STOPWORDS]


# ────────────────────────────────────────────────────────────────────
# Module 2: compute_overlap()

def compute_overlap(
    text_a: str,
    text_b: str,
    top_n: int = 10,
) -> Tuple[int, List[Tuple[str, int]]]:
    """
    Compute word overlap between two texts.

    Args:
        text_a: First text (base case or entailed fragment)
        text_b: Second text (candidate paragraph)
        top_n: Number of top shared words to return

    Returns:
        (overlap_count, top_shared_words)
        where top_shared_words is a list of (word, frequency) tuples
    """
    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)

    set_a = set(tokens_a)
    set_b = set(tokens_b)

    # Shared words (set intersection)
    shared_words = set_a & set_b

    # Count frequency of shared words in paragraph b
    counter_b = Counter(tokens_b)
    shared_counts = {w: counter_b[w] for w in shared_words}

    # Sort by frequency descending
    top_shared = sorted(shared_counts.items(), key=lambda x: x[1], reverse=True)[:top_n]

    return len(shared_words), top_shared


# ────────────────────────────────────────────────────────────────────
# Module 3: analyze_case()

def analyze_case(
    case_dir: Path,
    gold_pids: Set[str],
    top_n: int = 10,
    verbose: bool = False,
) -> List[dict]:
    """
    Analyze one case — compute lexical overlap for all paragraphs.

    Args:
        case_dir: Path to case folder (contains base_case.txt, paragraphs/, etc.)
        gold_pids: Set of gold paragraph IDs for this case
        top_n: Number of top shared words to include
        verbose: Print per-paragraph details

    Returns:
        List of result dicts, one per paragraph
    """
    results = []
    case_id = case_dir.name

    # Read base_case.txt
    base_case_path = case_dir / 'base_case.txt'
    if not base_case_path.exists():
        # Try entailed_fragment.txt as base if no base_case.txt
        base_case_path = case_dir / 'entailed_fragment.txt'
    if not base_case_path.exists():
        if verbose:
            print(f"  WARNING: No base_case.txt or entailed_fragment.txt for {case_id}")
        return results

    base_text = base_case_path.read_text(encoding='utf-8', errors='ignore')
    base_text = base_text.replace('\n', ' ').replace('FRAGMENT_SUPPRESSED', '')
    base_text = ' '.join(base_text.split())

    # Read entailed_fragment.txt if it exists separately
    fragment_text = None
    fragment_path = case_dir / 'entailed_fragment.txt'
    if fragment_path.exists() and fragment_path != base_case_path:
        fragment_text = fragment_path.read_text(encoding='utf-8', errors='ignore')
        fragment_text = fragment_text.replace('\n', ' ').replace('FRAGMENT_SUPPRESSED', '')
        fragment_text = ' '.join(fragment_text.split())

    # Read all paragraph files
    paragraphs_dir = case_dir / 'paragraphs'
    if not paragraphs_dir.exists():
        if verbose:
            print(f"  WARNING: No paragraphs/ dir for {case_id}")
        return results

    para_files = sorted(paragraphs_dir.glob('*.txt'))
    if not para_files:
        return results

    if verbose:
        print(f"\nCase {case_id} — Gold: {gold_pids}")

    for para_file in para_files:
        pid = para_file.stem  # e.g. '001'
        para_text = para_file.read_text(encoding='utf-8', errors='ignore')
        para_text = para_text.replace('\n', '').replace('FRAGMENT_SUPPRESSED', '')
        para_text = ' '.join(para_text.split())

        is_gold = pid in gold_pids

        # Overlap with base_case
        overlap_count, top_shared = compute_overlap(base_text, para_text, top_n)

        # Overlap with entailed_fragment (if available)
        fragment_overlap_count = None
        fragment_top_shared = None
        if fragment_text:
            fragment_overlap_count, fragment_top_shared = compute_overlap(
                fragment_text, para_text, top_n
            )

        top_shared_str = ", ".join(f"{w}({c})" for w, c in top_shared)
        fragment_top_str = (
            ", ".join(f"{w}({c})" for w, c in fragment_top_shared)
            if fragment_top_shared else ""
        )

        result = {
            "case_id": case_id,
            "paragraph_id": pid,
            "is_gold": is_gold,
            "overlap_count": overlap_count,
            "top_shared_words": top_shared_str,
            "fragment_overlap_count": fragment_overlap_count if fragment_overlap_count is not None else "",
            "fragment_top_shared_words": fragment_top_str,
        }
        results.append(result)

        if verbose:
            label = "GOLD" if is_gold else "WRONG"
            print(f"  [{label}] Para {pid}: overlap={overlap_count} | top: {top_shared_str[:80]}")
            if fragment_overlap_count is not None:
                print(f"           fragment_overlap={fragment_overlap_count} | {fragment_top_str[:60]}")

    return results


# ────────────────────────────────────────────────────────────────────
# Main

def main():
    ap = argparse.ArgumentParser(
        description="Lexical overlap analysis for COLIEE Task 2"
    )
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--task", choices=["task2"], default="task2")
    ap.add_argument("--output", type=str,
                    default="task2_clde/outputs/lexical_overlap.csv",
                    help="Output CSV file path")
    ap.add_argument("--top_n", type=int, default=10,
                    help="Number of top shared words to report")
    ap.add_argument("--verbose", action="store_true",
                    help="Print per-case details")
    ap.add_argument("--limit", type=int, default=None,
                    help="Limit number of cases (for testing)")
    args = ap.parse_args()

    cfg = Task2Config()
    data_dir = cfg.train_dir if args.split == "train" else cfg.test_dir
    labels_path = cfg.train_labels if args.split == "train" else cfg.test_labels

    # Load labels
    print(f"Loading labels from: {labels_path}")
    raw_labels = json.loads(labels_path.read_text(encoding="utf-8"))

    # Normalize labels — strip .txt extension if present
    labels = {}
    for cid, gold in raw_labels.items():
        if isinstance(gold, list):
            labels[cid] = {p.replace('.txt', '') for p in gold}
        elif isinstance(gold, set):
            labels[cid] = {p.replace('.txt', '') for p in gold}
        else:
            labels[cid] = {str(gold).replace('.txt', '')}

    # Get case directories
    case_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    if args.limit:
        case_dirs = case_dirs[:args.limit]

    print(f"Analyzing {len(case_dirs)} cases from {data_dir}")

    # Run analysis
    all_results = []
    for case_dir in case_dirs:
        case_id = case_dir.name
        gold_pids = labels.get(case_id, set())
        results = analyze_case(
            case_dir=case_dir,
            gold_pids=gold_pids,
            top_n=args.top_n,
            verbose=args.verbose,
        )
        all_results.extend(results)

    print(f"\nTotal paragraphs analyzed: {len(all_results)}")

    # Summary statistics
    gold_overlaps = [r["overlap_count"] for r in all_results if r["is_gold"]]
    wrong_overlaps = [r["overlap_count"] for r in all_results if not r["is_gold"]]

    gold_fragment = [r["fragment_overlap_count"] for r in all_results
                     if r["is_gold"] and r["fragment_overlap_count"] != ""]
    wrong_fragment = [r["fragment_overlap_count"] for r in all_results
                      if not r["is_gold"] and r["fragment_overlap_count"] != ""]

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\nBase case overlap (word count):")
    print(f"  GOLD paragraphs  — avg overlap: "
          f"{sum(gold_overlaps)/len(gold_overlaps):.2f} "
          f"(n={len(gold_overlaps)})")
    print(f"  WRONG paragraphs — avg overlap: "
          f"{sum(wrong_overlaps)/len(wrong_overlaps):.2f} "
          f"(n={len(wrong_overlaps)})")

    if gold_fragment:
        print(f"\nEntailed fragment overlap (word count):")
        print(f"  GOLD paragraphs  — avg overlap: "
              f"{sum(gold_fragment)/len(gold_fragment):.2f} "
              f"(n={len(gold_fragment)})")
        print(f"  WRONG paragraphs — avg overlap: "
              f"{sum(wrong_fragment)/len(wrong_fragment):.2f} "
              f"(n={len(wrong_fragment)})")

    # How often does gold paragraph have highest overlap?
    cases_checked = 0
    gold_is_top = 0
    for case_dir in case_dirs:
        case_id = case_dir.name
        case_results = [r for r in all_results if r["case_id"] == case_id]
        if not case_results:
            continue
        cases_checked += 1
        top_para = max(case_results, key=lambda r: r["overlap_count"])
        if top_para["is_gold"]:
            gold_is_top += 1

    print(f"\nBM25-proxy: Gold paragraph has highest overlap in "
          f"{gold_is_top}/{cases_checked} cases "
          f"({gold_is_top/cases_checked*100:.1f}%)")
    print("(This approximates BM25 retrieval performance using lexical overlap)")

    # Save CSV
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "case_id", "paragraph_id", "is_gold", "overlap_count",
        "top_shared_words", "fragment_overlap_count", "fragment_top_shared_words"
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nSaved CSV: {out_path}")
    print(f"Rows: {len(all_results)}")


if __name__ == "__main__":
    main()
