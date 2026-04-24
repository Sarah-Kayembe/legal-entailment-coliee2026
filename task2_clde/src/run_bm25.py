"""
BM25 retrieval with granularity ablation support.

Three granularity conditions are evaluated for the thesis ablation:

  # Baseline — whole paragraph (no granularity)
  python3 -m task2_clde.src.run_bm25 --split train --task task2 --granularity none

  # Sentence-level chunks
  python3 -m task2_clde.src.run_bm25 --split train --task task2 --granularity sentence

  # Fixed-size word chunks
  python3 -m task2_clde.src.run_bm25 --split train --task task2 --granularity fixed

Outputs:
  task2_clde/outputs/bm25/{task}_{split}_bm25_{granularity}.json
      Ranked candidate list per case, one file per granularity condition.
  task2_clde/outputs/bm25/{task}_{split}_bm25.json
      Default output consumed by downstream cross-encoder and LLM stages.
"""

import argparse
import json
from typing import Dict, List, Set

from task2_clde.src.config import Task2Config
from task2_clde.src.io_coliee import load_split, load_labels_json
from task2_clde.src.bm25_granular import bm25_topk
from task2_clde.src.eval import evaluate_topn
from task2_clde.src.granularity import get_profile


def main() -> None:
    """Parse arguments, run BM25 retrieval, save ranked predictions, and report metrics."""
    ap = argparse.ArgumentParser(
        description="BM25 candidate retrieval with optional granularity-based indexing."
    )
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--task", choices=["task2", "task4"], default="task2")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap number of cases (useful for debugging)")
    ap.add_argument("--eval_topn", type=int, default=5)
    ap.add_argument(
        "--granularity",
        choices=["none", "sentence", "fixed"],
        default="sentence",
        help=(
            "none=whole paragraph baseline, "
            "sentence=sentence-level chunks (thesis contribution), "
            "fixed=fixed word-count chunks"
        ),
    )
    ap.add_argument(
        "--no_entailed_fragment", action="store_true",
        help="Disable entailed_fragment as query signal (ablation)"
    )
    args = ap.parse_args()

    cfg = Task2Config()
    cfg.ensure_dirs()
    profile = get_profile(args.task)

    if args.split == "train":
        data_dir = cfg.train_dir
        labels_path = cfg.train_labels
    else:
        data_dir = cfg.test_dir
        labels_path = cfg.test_labels if cfg.test_labels.exists() else None

    examples = load_split(
        data_dir,
        labels_path=labels_path if labels_path and labels_path.exists() else None,
        limit=args.limit,
    )

    use_fragment = not args.no_entailed_fragment
    print(f"BM25 granularity mode : {args.granularity}")
    print(f"Using entailed_fragment: {use_fragment}")
    print(f"Cases                 : {len(examples)}\n")

    predictions: Dict[str, List[str]] = {}
    for ex in examples:
        fragment = ex.entailed_fragment if use_fragment else None
        ranked = bm25_topk(
            ex,
            k=profile.bm25_topk,
            min_token_len=cfg.min_token_len,
            entailed_fragment=fragment,
            split_mode=args.granularity,
        )
        predictions[ex.cid] = [pid for pid, _ in ranked]

    # Save with granularity mode in filename so runs do not overwrite each other
    out_name = f"{args.task}_{args.split}_bm25_{args.granularity}.json"
    out_path = cfg.bm25_output_dir / out_name
    out_path.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    print(f"Saved to: {out_path}")

    # Also save as the default BM25 file so downstream stages can find it
    default_path = cfg.bm25_output_dir / f"{args.task}_{args.split}_bm25.json"
    default_path.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    print(f"Also saved as default: {default_path}")

    if labels_path and labels_path.exists():
        gold: Dict[str, Set[str]] = load_labels_json(labels_path)
        print(f"\n--- Results: granularity={args.granularity} ---")
        for n in [1, 3, 5, 10, 20]:
            m = evaluate_topn(predictions, gold, topn=n)
            print(
                f"BM25@{n:<2}:  "
                f"P={m['precision']:.3f}  "
                f"R={m['recall']:.3f}  "
                f"F1={m['f1']:.3f}  "
                f"Acc@1={m['accuracy@1']:.3f}"
            )


if __name__ == "__main__":
    main()
