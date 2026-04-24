"""
run_task4.py
============
Task 4 (Statute Law Entailment) baseline cross-encoder evaluation.

This is an earlier, simpler version of the Task 4 pipeline that evaluates
only two multilingual models (mBERT and XLM-RoBERTa) on raw Japanese text
without translation. It serves as the multilingual baseline before the
full granularity ablation on translated text in run_task4_server.py.

Key differences from run_task4_server.py:
  - No translation step (Japanese text passed directly to multilingual models)
  - No granularity ablation (document-level only)
  - Only mBERT and XLM-RoBERTa (English-only models cannot process Japanese)
  - Includes per-pair inference latency measurement

Train split: H18 through R05 (1,143 pairs)
Test split:  R06 (73 pairs, held-out)

Usage:
  cd /path/to/LegalEntailmentUnified
  python task4_slte/src/run_task4.py

Outputs:
  task4_slte/outputs/task4_mbert_results.json
  task4_slte/outputs/task4_xlm-roberta_results.json
  task4_slte/outputs/task4_summary.json
"""

import time
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

# Paths are relative to the repository root so the script works on any machine
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR  = REPO_ROOT / "task4_slte" / "data" / "Task 3 & 4" / "Train Data 2026"
OUT_DIR   = REPO_ROOT / "task4_slte" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Training files: all years except R06 (held-out test set)
TRAIN_FILES = [f for f in sorted(DATA_DIR.glob("riteval_*.xml"))
               if "R06" not in f.name]
TEST_FILE   = DATA_DIR / "riteval_R06_jp.xml"

# Multilingual models only — English-only models cannot process Japanese text
MODELS = {
    "mbert":       "bert-base-multilingual-cased",
    "xlm-roberta": "xlm-roberta-base",
}

# Training hyperparameters (matches thesis Chapter 4 Table 4.2)
MAX_LEN = 512
BATCH   = 8
EPOCHS  = 3
LR      = 2e-5
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")
print(f"Train files: {len(TRAIN_FILES)}")


def load_pairs(xml_files) -> list:
    """
    Load article-statement pairs from COLIEE Task 4 XML files.

    Each XML file contains <pair> elements with:
        id:    unique pair identifier (e.g. R06-01-A)
        label: Y (entails) or N (does not entail)
        t1:    statute article text in Japanese
        t2:    bar exam statement text in Japanese

    Args:
        xml_files: A single Path or list of Paths to XML files.

    Returns:
        List of dicts with keys: id, label (int 0/1), t1, t2.
    """
    pairs = []
    if isinstance(xml_files, Path):
        xml_files = [xml_files]
    for fpath in xml_files:
        tree = ET.parse(fpath)
        root = tree.getroot()
        for pair in root.findall("pair"):
            label = 1 if pair.get("label") == "Y" else 0
            t1_el = pair.find("t1")
            t2_el = pair.find("t2")
            t1 = t1_el.text.strip() if t1_el is not None and t1_el.text else ""
            t2 = t2_el.text.strip() if t2_el is not None and t2_el.text else ""
            if not t1 or not t2:
                continue
            pairs.append({"t1": t1, "t2": t2, "label": label,
                          "id": pair.get("id")})
    return pairs


train_pairs = load_pairs(TRAIN_FILES)
test_pairs  = load_pairs(TEST_FILE)

print(f"Train pairs: {len(train_pairs)}")
print(f"Test pairs:  {len(test_pairs)}")
print(f"Train Y/N: {sum(p['label'] for p in train_pairs)} / "
      f"{sum(1 - p['label'] for p in train_pairs)}")
print(f"Test  Y/N: {sum(p['label'] for p in test_pairs)} / "
      f"{sum(1 - p['label'] for p in test_pairs)}")


class EntailmentDataset(Dataset):
    """
    PyTorch Dataset for Task 4 binary entailment classification.

    Each item is a tokenized (article, statement) pair with a binary label.
    The article (t1) is passed as the first sequence and the statement (t2)
    as the second.

    Note: text is in Japanese. Only multilingual tokenizers handle this correctly.
    """

    def __init__(self, pairs: list, tokenizer, max_len: int) -> None:
        self.pairs     = pairs
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        p   = self.pairs[idx]
        enc = self.tokenizer(
            p["t1"], p["t2"],
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "label":          torch.tensor(p["label"], dtype=torch.long),
        }


def train_model(model_name: str, model_key: str) -> dict:
    """
    Fine-tune a multilingual cross-encoder on Japanese Task 4 training pairs
    and evaluate on the R06 held-out test set.

    Measures both total training time and per-pair inference latency.
    Results are saved to a JSON file in the outputs directory.

    Args:
        model_name: HuggingFace model identifier string.
        model_key:  Short name used in output filenames and summary table.

    Returns:
        Dict containing all metrics and per-pair predictions.
    """
    print(f"\n{'=' * 60}")
    print(f"Model: {model_key} ({model_name})")
    print(f"{'=' * 60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    ).to(DEVICE)

    train_dl  = DataLoader(
        EntailmentDataset(train_pairs, tokenizer, MAX_LEN),
        batch_size=BATCH, shuffle=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # Training loop with per-epoch loss reporting
    t_train_start = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch in train_dl:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                labels=batch["label"].to(DEVICE),
            )
            out.loss.backward()
            optimizer.step()
            total_loss += out.loss.item()
        print(f"  Epoch {epoch + 1}/{EPOCHS} loss: {total_loss / len(train_dl):.4f}")
    train_time = time.perf_counter() - t_train_start
    print(f"  Training time: {train_time:.1f}s")

    # Evaluation with latency measurement
    test_dl = DataLoader(
        EntailmentDataset(test_pairs, tokenizer, MAX_LEN),
        batch_size=BATCH, shuffle=False,
    )

    model.eval()
    preds, labels = [], []

    t_infer_start = time.perf_counter()
    with torch.no_grad():
        for batch in test_dl:
            out  = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            )
            pred = out.logits.argmax(dim=-1).cpu().numpy()
            preds.extend(pred)
            labels.extend(batch["label"].numpy())
    infer_time = time.perf_counter() - t_infer_start
    per_pair   = infer_time / len(test_pairs)

    f1  = f1_score(labels,  preds, average="macro", zero_division=0)
    p   = precision_score(labels, preds, average="macro", zero_division=0)
    r   = recall_score(labels,    preds, average="macro", zero_division=0)
    acc = accuracy_score(labels,  preds)

    print(f"\n  Results on R06 test set:")
    print(f"    F1 (macro):        {f1:.4f}")
    print(f"    Precision (macro): {p:.4f}")
    print(f"    Recall (macro):    {r:.4f}")
    print(f"    Accuracy:          {acc:.4f}")
    print(f"    Inference time:    {infer_time:.2f}s total / "
          f"{per_pair * 1000:.1f}ms per pair")

    result = {
        "model":        model_key,
        "test_file":    "R06",
        "n_test":       len(test_pairs),
        "f1_macro":     round(f1,  4),
        "precision":    round(p,   4),
        "recall":       round(r,   4),
        "accuracy":     round(acc, 4),
        "train_time_s": round(train_time,      2),
        "infer_time_s": round(infer_time,      2),
        "ms_per_pair":  round(per_pair * 1000, 2),
        "predictions":  [
            {"id": test_pairs[i]["id"], "pred": int(preds[i]),
             "gold": int(labels[i])}
            for i in range(len(test_pairs))
        ],
    }

    out_path = OUT_DIR / f"task4_{model_key}_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  Saved to {out_path}")

    return result


# Run all models and collect results
all_results = {}
for key, name in MODELS.items():
    all_results[key] = train_model(name, key)

# Print summary table
print(f"\n{'=' * 60}")
print("TASK 4 SUMMARY")
print(f"{'=' * 60}")
print(f"{'Model':<15} {'F1':>6} {'P':>6} {'R':>6} {'Acc':>6} {'ms/pair':>10}")
print("-" * 50)
for key, r in all_results.items():
    print(f"{key:<15} {r['f1_macro']:>6.4f} {r['precision']:>6.4f} "
          f"{r['recall']:>6.4f} {r['accuracy']:>6.4f} "
          f"{r['ms_per_pair']:>10.1f}")

# Save full summary
summary_path = OUT_DIR / "task4_summary.json"
with open(summary_path, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nFull summary saved to {summary_path}")