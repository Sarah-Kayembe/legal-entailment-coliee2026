"""
run_pipeline.py
===============
Entry point for the Task 2 (Legal Case Entailment) pipeline.

This script orchestrates the full multi-stage pipeline:
  Stage 1: BM25 lexical retrieval (run_bm25.py)
  Stage 2: Cross-encoder reranking (run_classifier.py)

For the full pipeline including RRF fusion and DeepSeek reranking,
run the individual stage scripts in sequence:
  1. python3 -m task2_clde.src.run_bm25
  2. python3 -m task2_clde.src.run_classifier
  3. python3 -m task2_clde.src.run_fusion
  4. python3 -m task2_clde.src.run_llm

Usage:
  python3 -m task2_clde.src.run_pipeline --split test

Arguments:
  --split       Data split to run on: train or test (default: train)
  --task        Task to run: task2 or task4 (default: task2)
  --limit       Optional integer cap on number of cases processed
  --eval_topn   Number of top candidates to evaluate (default: 5)
  --use_mbert   If set, runs mBERT cross-encoder after BM25 retrieval
  --mbert_device  Device override for mBERT (e.g. cuda or cpu)
"""

import argparse
import subprocess
import sys


def run_cmd(cmd: list) -> None:
    """
    Run a shell command via subprocess and print it before executing.

    Args:
        cmd: List of command tokens to pass to subprocess.run.

    Raises:
        subprocess.CalledProcessError if the command exits with a non-zero code.
    """
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    """
    Parse arguments and run the configured pipeline stages in sequence.
    """
    ap = argparse.ArgumentParser(
        description="Run the Task 2 legal entailment pipeline."
    )
    ap.add_argument("--split",       choices=["train", "test"], default="train",
                    help="Data split to process (default: train)")
    ap.add_argument("--task",        choices=["task2", "task4"], default="task2",
                    help="COLIEE task to run (default: task2)")
    ap.add_argument("--limit",       type=int, default=None,
                    help="Cap number of cases processed (for debugging)")
    ap.add_argument("--eval_topn",   type=int, default=5,
                    help="Number of top candidates to evaluate (default: 5)")
    ap.add_argument("--use_mbert",   action="store_true",
                    help="Run mBERT cross-encoder reranking after BM25 retrieval")
    ap.add_argument("--mbert_device", type=str, default=None,
                    help="Device for mBERT inference, e.g. cuda or cpu")
    args = ap.parse_args()

    base = [sys.executable, "-m"]

    # Stage 1: BM25 retrieval
    bm25_cmd = base + [
        "task2_clde.src.run_bm25",
        "--split",    args.split,
        "--task",     args.task,
        "--eval_topn", str(args.eval_topn),
    ]
    if args.limit is not None:
        bm25_cmd += ["--limit", str(args.limit)]
    run_cmd(bm25_cmd)

    # Stage 2 (optional): mBERT cross-encoder reranking
    if args.use_mbert:
        mbert_cmd = base + [
            "task2_clde.src.run_mbert",
            "--split",    args.split,
            "--task",     args.task,
            "--eval_topn", str(args.eval_topn),
        ]
        if args.limit is not None:
            mbert_cmd += ["--limit", str(args.limit)]
        if args.mbert_device is not None:
            mbert_cmd += ["--device", args.mbert_device]
        run_cmd(mbert_cmd)

    print("\nPipeline finished.")


if __name__ == "__main__":
    main()