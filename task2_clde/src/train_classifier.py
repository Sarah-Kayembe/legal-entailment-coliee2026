"""
train_classifier.py
===================
Fine-tunes a cross-encoder model for Task 2 legal case entailment.

Two training pipelines are supported:

  Pipeline A: all paragraphs scored directly without BM25 pre-filtering.
              Use when BM25 candidates are not available or for ablation.

  Pipeline B: BM25 hard negatives. Only paragraphs retrieved by BM25 are
              used as negative examples, making training harder and more
              representative of inference conditions.

Validation and early stopping are supported to prevent overfitting on the
small COLIEE training set (925 cases). The thesis experiments use 3 epochs
without validation, which was found to underfit less than 10 epochs.

Usage:
  # With validation and early stopping (recommended)
  python3 -m task2_clde.src.train_classifier \\
    --model_name microsoft/deberta-v3-base \\
    --output_dir task2_clde/models/deberta_val \\
    --bm25_candidates task2_clde/outputs/bm25/task2_train_bm25.json \\
    --epochs 10 --batch_size 8 --val_split 0.2 --early_stopping 3

  # Fixed 3 epochs, no validation (thesis configuration)
  python3 -m task2_clde.src.train_classifier \\
    --model_name microsoft/deberta-v3-base \\
    --output_dir task2_clde/models/deberta \\
    --bm25_candidates task2_clde/outputs/bm25/task2_train_bm25.json \\
    --epochs 3 --batch_size 8 --val_split 0

Outputs:
  {output_dir}/          Fine-tuned model weights and tokenizer files.
                         Pass this directory to run_classifier.py --model.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Set, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from sklearn.metrics import f1_score, accuracy_score

from task2_clde.src.config import Task2Config
from task2_clde.src.io_coliee import load_split, CaseExample
from task2_clde.src.llm_select import extract_query_for_llm


@dataclass
class TrainPair:
    
    query: str
    paragraph: str
    label: int


class PairDataset(Dataset):
    """
    PyTorch Dataset wrapping a list of TrainPair instances.

    Tokenizes each (query, paragraph) pair on demand using the provided
    tokenizer. The query is passed as the first sequence and the paragraph
    as the second, following the BERT cross-encoder convention.
    """
    def __init__(self, pairs: List[TrainPair], tokenizer, max_length: int = 512):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.pairs[idx]
        enc = self.tokenizer(
            ex.query, ex.paragraph,
            truncation=True, padding="max_length",
            max_length=self.max_length, return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(ex.label, dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    """Compute F1 and accuracy for validation set."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    f1 = f1_score(labels, predictions, average="binary", zero_division=0)
    acc = accuracy_score(labels, predictions)
    return {"f1": f1, "accuracy": acc}


def build_pairs_no_bm25(
    cases: List[CaseExample],
    negatives_per_case: int = 10,
    seed: int = 42,
) -> List[TrainPair]:
    """Pipeline A: all paragraphs directly — no BM25."""
    random.seed(seed)
    pairs: List[TrainPair] = []

    for case in cases:
        gold_pids: Set[str] = case.gold_pids or set()
        pid_to_text = {p.pid: p.text for p in case.paragraphs}
        query = extract_query_for_llm(case.query_text, entailed_fragment=case.entailed_fragment)

        for pid in gold_pids:
            if pid in pid_to_text:
                pairs.append(TrainPair(query=query, paragraph=pid_to_text[pid], label=1))

        non_gold = [p.pid for p in case.paragraphs if p.pid not in gold_pids]
        random.shuffle(non_gold)
        for pid in non_gold[:negatives_per_case]:
            pairs.append(TrainPair(query=query, paragraph=pid_to_text[pid], label=0))

    random.shuffle(pairs)
    return pairs


def build_pairs_with_bm25(
    cases: List[CaseExample],
    bm25_candidates: Dict[str, List[str]],
    negatives_per_case: int = 5,
    seed: int = 42,
) -> List[TrainPair]:
    """Pipeline B: BM25 hard negatives."""
    random.seed(seed)
    pairs: List[TrainPair] = []

    for case in cases:
        gold_pids: Set[str] = case.gold_pids or set()
        pid_to_text = {p.pid: p.text for p in case.paragraphs}
        query = extract_query_for_llm(case.query_text, entailed_fragment=case.entailed_fragment)

        for pid in gold_pids:
            if pid in pid_to_text:
                pairs.append(TrainPair(query=query, paragraph=pid_to_text[pid], label=1))

        hard_negs: List[str] = []
        if case.cid in bm25_candidates:
            for pid in bm25_candidates[case.cid]:
                if pid not in gold_pids and pid in pid_to_text:
                    hard_negs.append(pid)
                if len(hard_negs) >= negatives_per_case * 2:
                    break

        if len(hard_negs) < negatives_per_case:
            pool = [p.pid for p in case.paragraphs if p.pid not in gold_pids and p.pid not in hard_negs]
            random.shuffle(pool)
            hard_negs.extend(pool)

        for pid in hard_negs[:negatives_per_case]:
            pairs.append(TrainPair(query=query, paragraph=pid_to_text[pid], label=0))

    random.shuffle(pairs)
    return pairs


def split_train_val(
    pairs: List[TrainPair],
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """
    Split pairs into train and validation sets.
    Stratified by label to maintain class balance.
    """
    random.seed(seed)
    positives = [p for p in pairs if p.label == 1]
    negatives = [p for p in pairs if p.label == 0]

    random.shuffle(positives)
    random.shuffle(negatives)

    n_val_pos = max(1, int(len(positives) * val_ratio))
    n_val_neg = max(1, int(len(negatives) * val_ratio))

    val_pairs = positives[:n_val_pos] + negatives[:n_val_neg]
    train_pairs = positives[n_val_pos:] + negatives[n_val_neg:]

    random.shuffle(val_pairs)
    random.shuffle(train_pairs)

    return train_pairs, val_pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=10,
                    help="Max epochs (early stopping will stop before if val loss plateaus)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_bm25", action="store_true")
    ap.add_argument("--bm25_candidates", type=str, default=None)
    ap.add_argument("--negatives_per_case", type=int, default=5)
    ap.add_argument("--val_split", type=float, default=0.2,
                    help="Fraction of data for validation (0 = no validation, default 0.2)")
    ap.add_argument("--early_stopping", type=int, default=3,
                    help="Stop if val loss does not improve for N evals (default 3)")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Model:      {args.model_name}")
    print(f"Output:     {args.output_dir}")
    print(f"Val split:  {args.val_split}")
    print(f"Early stop: {args.early_stopping} patience")
    print(f"GPU:        {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU name:   {torch.cuda.get_device_name(0)}")

    cfg = Task2Config()
    cfg.ensure_dirs()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    cases = load_split(
        data_dir=cfg.train_dir,
        labels_path=cfg.train_labels if cfg.train_labels.exists() else None,
        limit=args.limit,
    )
    print(f"Loaded {len(cases)} cases")

    # Build all pairs
    if args.no_bm25:
        print("Pipeline A: all paragraphs (no BM25)")
        all_pairs = build_pairs_no_bm25(cases, args.negatives_per_case, args.seed)
    elif args.bm25_candidates:
        print(f"Pipeline B: BM25 hard negatives")
        bm25_candidates = json.loads(open(args.bm25_candidates, encoding="utf-8").read())
        all_pairs = build_pairs_with_bm25(cases, bm25_candidates, args.negatives_per_case, args.seed)
    else:
        print("Defaulting to Pipeline A")
        all_pairs = build_pairs_no_bm25(cases, args.negatives_per_case, args.seed)

    # Split into train and validation
    use_validation = args.val_split > 0
    if use_validation:
        train_pairs, val_pairs = split_train_val(all_pairs, val_ratio=args.val_split, seed=args.seed)
        print(f"Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")
        pos_t = sum(1 for p in train_pairs if p.label == 1)
        pos_v = sum(1 for p in val_pairs if p.label == 1)
        print(f"Train: {pos_t} pos, {len(train_pairs)-pos_t} neg")
        print(f"Val:   {pos_v} pos, {len(val_pairs)-pos_v} neg")
    else:
        train_pairs = all_pairs
        val_pairs = []
        print(f"Training pairs: {len(train_pairs)} (no validation)")

    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, ignore_mismatched_sizes=True,
    )

    train_dataset = PairDataset(train_pairs, tokenizer, max_length=args.max_length)
    val_dataset = PairDataset(val_pairs, tokenizer, max_length=args.max_length) if val_pairs else None

    # Training arguments — different depending on whether we use validation
    if use_validation:
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            overwrite_output_dir=True,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size * 2,
            learning_rate=args.lr,
            warmup_ratio=0.1,
            weight_decay=0.01,
            # Evaluate every epoch
            eval_strategy="epoch",
            save_strategy="epoch",
            # Load the best model at the end (not the last)
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            logging_steps=50,
            report_to="none",
            fp16=torch.cuda.is_available(),
            dataloader_num_workers=2,
        )
        callbacks = [EarlyStoppingCallback(early_stopping_patience=args.early_stopping)]
    else:
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            overwrite_output_dir=True,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.lr,
            warmup_ratio=0.1,
            weight_decay=0.01,
            save_strategy="epoch",
            load_best_model_at_end=False,
            logging_steps=50,
            report_to="none",
            fp16=torch.cuda.is_available(),
            dataloader_num_workers=2,
        )
        callbacks = []

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics if use_validation else None,
        callbacks=callbacks,
    )

    print(f"\nFine-tuning (max {args.epochs} epochs, early stopping patience={args.early_stopping})...")
    trainer.train()

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nSaved to: {args.output_dir}")

    if use_validation:
        print("\nBest validation metrics:")
        print(trainer.state.best_metric)


if __name__ == "__main__":
    main()
