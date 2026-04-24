"""
run_fusion.py
=============
Reciprocal Rank Fusion (RRF) over BM25, mBERT, and monoT5 ranked lists.

RRF combines multiple ranked lists into a single fused ranking without
requiring score normalisation across systems. Each candidate paragraph
receives a score of 1/(k + rank) from each ranker, and scores are summed.
This is Stage 3 of the Task 2 pipeline (Chapter 3, Section 3.3).

The script loads whichever ranker outputs exist and skips missing ones,
so it runs correctly even if only BM25 and mBERT outputs are available.

Usage:
  python3 -m task2_clde.src.run_fusion --split train --task task2
  python3 -m task2_clde.src.run_fusion --split test --task task2

Outputs:
  task2_clde/outputs/fusion/{task}_{split}_fusion.json
      Fused ranked candidate list per case, consumed by run_llm.py.
"""

import argparse
import json
from typing import Dict, List, Set

from task2_clde.src.config import Task2Config
from task2_clde.src.io_coliee import load_labels_json
from task2_clde.src.eval import evaluate_topn


def reciprocal_rank_fusion(rankings: List[List[str]], k: int = 60) -> List[str]:
    """
    Combine multiple ranked lists into one using Reciprocal Rank Fusion.

    Each candidate receives a score of 1/(k + rank) from each ranker that
    includes it. Scores are summed across all rankers and candidates are
    sorted by descending total score.

    The smoothing constant k=60 follows the value used in the original
    RRF paper (Cormack et al., 2009) and is standard in legal IR systems.

    Args:
        rankings: List of ranked candidate lists, one per ranker.
                  Each list contains paragraph IDs in ranked order.
        k:        Smoothing constant (default: 60).

    Returns:
        Single merged ranked list of paragraph IDs.
    """
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return [
        pid for pid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]


def main() -> None:
    """
    Load available ranker outputs, apply RRF, save fused rankings,
    and report evaluation metrics if gold labels are available.
    """
    ap = argparse.ArgumentParser(
        description="Reciprocal Rank Fusion over BM25, mBERT, and monoT5 outputs."
    )
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--task", choices=["task2", "task4"], default="task2")
    ap.add_argument("--eval_topn", type=int, default=5)
    args = ap.parse_args()

    cfg = Task2Config()
    cfg.ensure_dirs()

    # Load whichever ranker outputs exist and skip missing ones
    rankings_map: Dict[str, Dict[str, List[str]]] = {}
    for name, path in [
        ("bm25",   cfg.bm25_output_dir   / f"{args.task}_{args.split}_bm25.json"),
        ("mbert",  cfg.mbert_output_dir  / f"{args.task}_{args.split}_mbert.json"),
        ("monot5", cfg.monot5_output_dir / f"{args.task}_{args.split}_monot5.json"),
    ]:
        if path.exists():
            rankings_map[name] = json.loads(path.read_text(encoding="utf-8"))
            print(f"Loaded {name}: {path}")
        else:
            print(f"Skipping {name}: not found at {path}")

    if not rankings_map:
        raise FileNotFoundError(
            "No ranker outputs found. Run at least one of: "
            "run_bm25.py, run_mbert.py, run_monot5.py"
        )

    # Collect all case IDs across all rankers
    all_cids: set = set()
    for preds in rankings_map.values():
        all_cids.update(preds.keys())

    # Apply RRF to each case
    fused: Dict[str, List[str]] = {}
    for cid in sorted(all_cids):
        per_ranker = [preds.get(cid, []) for preds in rankings_map.values()]
        fused[cid] = reciprocal_rank_fusion(per_ranker)

    out = cfg.fusion_output_dir / f"{args.task}_{args.split}_fusion.json"
    out.write_text(json.dumps(fused, indent=2), encoding="utf-8")
    print(f"Saved fusion output: {out}")

    # Evaluate against gold labels if available
    labels_path = cfg.train_labels if args.split == "train" else cfg.test_labels
    if labels_path.exists():
        gold: Dict[str, Set[str]] = load_labels_json(labels_path)
        for n in [1, 3, 5, 10]:
            m = evaluate_topn(fused, gold, topn=n)
            print(
                f"Fusion@{n}: P={m['precision']:.3f} R={m['recall']:.3f} "
                f"F1={m['f1']:.3f} Acc@1={m['accuracy@1']:.3f}"
            )


if __name__ == "__main__":
    main()