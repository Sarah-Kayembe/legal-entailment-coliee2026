"""
config.py
=========
Centralised path and default configuration for the Task 2 pipeline.

All paths are relative to the repository root so the pipeline works
on any machine without editing individual scripts. Scripts import
Task2Config and call cfg.ensure_dirs() at startup to create any
missing output directories before writing results.

To run on a different machine, update data_root and model_root here.
No other files need to change.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task2Config:
    """
    Immutable configuration for Task 2 data paths, output paths, and defaults.

    All paths are relative to the repository root. Use ensure_dirs() at the
    start of any pipeline script to create output directories if missing.
    """

    # ── Data paths ─────────────────────────────────────────────────────────────
    data_root:    Path = Path("task2_clde/data/Task 2")
    train_dir:    Path = data_root / "task2_train_files_2026" / "cases"
    test_dir:     Path = data_root / "task2_test_files_2026"
    train_labels: Path = data_root / "task2_train_files_2026" / "task2_train_labels_2026.json"
    test_labels:  Path = data_root / "task2_test_files_2026"  / "task2_test_labels_2026.json"

    # ── Output directories ─────────────────────────────────────────────────────
    output_root:      Path = Path("task2_clde/outputs")
    bm25_output_dir:  Path = output_root / "bm25"
    mbert_output_dir: Path = output_root / "mbert"
    monot5_output_dir: Path = output_root / "monot5"
    fusion_output_dir: Path = output_root / "fusion"
    llm_output_dir:   Path = output_root / "llm"

    # ── Fine-tuned model directories ───────────────────────────────────────────
    model_root:      Path = Path("task2_clde/models")
    mbert_model_dir: Path = model_root / "mbert"
    monot5_model_dir: Path = model_root / "monot5"

    # ── Log directories ────────────────────────────────────────────────────────
    log_root:            Path = Path("task2_clde/logs")
    experiment_log_dir:  Path = log_root / "experiments"
    metrics_log_dir:     Path = log_root / "metrics"

    # ── Retrieval and ranking defaults ─────────────────────────────────────────
    min_token_len:    int = 2   # minimum token length for BM25 indexing
    bm25_topk_default: int = 50  # default number of BM25 candidates per query
    eval_topn_default: int = 5   # default rank cutoff for evaluation metrics

    def ensure_dirs(self) -> None:
        """
        Create all output and log directories if they do not already exist.

        Call this at the start of any pipeline script before writing output files.
        Uses exist_ok=True so repeated calls are safe.
        """
        for d in [
            self.bm25_output_dir,
            self.mbert_output_dir,
            self.monot5_output_dir,
            self.fusion_output_dir,
            self.llm_output_dir,
            self.mbert_model_dir,
            self.monot5_model_dir,
            self.experiment_log_dir,
            self.metrics_log_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)