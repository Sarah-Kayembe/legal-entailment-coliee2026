"""
run_task4_server.py
===================
Full Task 4 (Statute Law Entailment) pipeline.

Runs entirely on the server using curl subprocess for DeepSeek API calls,
which bypasses the urllib SSL restrictions on the university compute server.

Pipeline stages:
  1. Translation: Japanese pairs translated to English via DeepSeek API
                  (cached to JSON so the API is only called once per pair)
  2. Cross-encoder: 4 models x 4 granularity levels x 3 aggregations = 48 configs
  3. DeepSeek pointwise: direct Y/N classification per article-statement pair

Usage:
  cd /path/to/LegalEntailmentUnified
  python task4_slte/src/run_task4_server.py --api_key YOUR_DEEPSEEK_KEY

  To skip translation if the cache already exists:
  python task4_slte/src/run_task4_server.py --api_key YOUR_KEY --skip_translation

Outputs:
  task4_slte/outputs/task4_translations_cache.json       cached English translations
  task4_slte/outputs/task4_full_granularity_results.json all 48 configs + DeepSeek
"""

import argparse
import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

# Paths are relative to the repository root so the script works on any machine
REPO_ROOT  = Path(__file__).resolve().parents[2]
DATA_DIR   = REPO_ROOT / "task4_slte" / "data" / "Task 3 & 4" / "Train Data 2026"
OUT_DIR    = REPO_ROOT / "task4_slte" / "outputs"
CACHE_FILE = OUT_DIR / "task4_translations_cache.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Training files are all years except R06, which is the held-out test set
TRAIN_FILES = [f for f in sorted(DATA_DIR.glob("riteval_*.xml"))
               if "R06" not in f.name]
TEST_FILE   = DATA_DIR / "riteval_R06_jp.xml"

# Cross-encoder models evaluated in the granularity ablation
# English-only models (DeBERTa, Legal-BERT) are included because
# all text is translated to English before training and inference
MODELS = {
    "mbert":       "bert-base-multilingual-cased",
    "xlm-roberta": "xlm-roberta-base",
    "deberta":     "microsoft/deberta-v3-base",
    "legalbert":   "nlpaueb/legal-bert-base-uncased",
}

# Granularity and aggregation settings (matches thesis Chapter 3)
GRANULARITIES = ["document", "paragraph", "sentence", "token"]
AGGREGATIONS  = ["max", "mean", "topk"]
TOPK_K        = 3    # k for top-k mean aggregation
TOKEN_WINDOW  = 50   # token window size for token-level segmentation
TOKEN_STRIDE  = 25   # stride between overlapping token windows

# Training hyperparameters (matches thesis Chapter 4 Table 4.2)
MAX_LEN    = 512
BATCH_SIZE = 8
EPOCHS     = 3
LR         = 2e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ap = argparse.ArgumentParser(
    description="Task 4 granularity ablation with DeepSeek translation and classification."
)
ap.add_argument("--api_key", required=True, help="DeepSeek API key")
ap.add_argument("--skip_translation", action="store_true",
                help="Skip translation and load directly from cache")
args = ap.parse_args()

print(f"Device: {DEVICE}")


def call_deepseek(prompt: str, system: str = "You are a helpful assistant.",
                  max_tokens: int = 1024) -> str:
    """
    Call the DeepSeek API using curl subprocess.

    The university server blocks outbound HTTPS from Python urllib but allows
    curl, so all API calls use subprocess. Retries up to 3 times on failure.

    Args:
        prompt:     User message content.
        system:     System prompt.
        max_tokens: Maximum tokens in the response.

    Returns:
        Model response text, or empty string if all retries fail.
    """
    payload = json.dumps({
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    })
    for attempt in range(3):
        try:
            result = subprocess.run(
                ["curl", "-s", "-X", "POST",
                 "https://api.deepseek.com/v1/chat/completions",
                 "-H", "Content-Type: application/json",
                 "-H", f"Authorization: Bearer {args.api_key}",
                 "-d", payload],
                capture_output=True, text=True, timeout=60,
            )
            data = json.loads(result.stdout)
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"  API error attempt {attempt + 1}: {e}")
            time.sleep(2)
    return ""


def load_pairs(xml_files) -> list:
    """
    Load article-statement pairs from COLIEE Task 4 XML files.

    Each XML file contains <pair> elements with:
        id:    unique pair identifier (e.g. R06-01-A)
        label: Y (entails) or N (does not entail)
        t1:    statute article text in Japanese
        t2:    bar exam statement text in Japanese

    Returns:
        List of dicts with keys: id, label (int 0/1), t1, t2.
    """
    pairs = []
    if isinstance(xml_files, Path):
        xml_files = [xml_files]
    for fpath in xml_files:
        tree = ET.parse(fpath)
        for pair in tree.getroot().findall("pair"):
            t1_el = pair.find("t1")
            t2_el = pair.find("t2")
            t1 = t1_el.text.strip() if t1_el is not None and t1_el.text else ""
            t2 = t2_el.text.strip() if t2_el is not None and t2_el.text else ""
            if t1 and t2:
                pairs.append({
                    "id":    pair.get("id"),
                    "label": 1 if pair.get("label") == "Y" else 0,
                    "t1": t1, "t2": t2,
                })
    return pairs


print("Loading pairs...")
train_pairs = load_pairs(TRAIN_FILES)
test_pairs  = load_pairs(TEST_FILE)
print(f"Train: {len(train_pairs)} | Test: {len(test_pairs)}")

# Load translation cache if it exists from a previous run
cache: dict = {}
if CACHE_FILE.exists():
    with open(CACHE_FILE, encoding="utf-8") as f:
        cache = json.load(f)
    print(f"Loaded {len(cache)} cached translations")


def translate(text: str) -> str:
    """Translate a Japanese legal text to English using the DeepSeek API."""
    return call_deepseek(
        f"Translate this Japanese legal text to English. "
        f"Preserve all legal terminology. Return only the translation:\n\n{text}",
        system="You are a legal translator specializing in Japanese civil law.",
        max_tokens=1024,
    )


def translate_pairs(pairs: list) -> list:
    """
    Translate all pairs using cache to avoid redundant API calls.

    Saves the cache every 50 new translations to guard against interruptions
    during long translation runs.

    Returns:
        List of pair dicts with additional t1_en and t2_en fields.
    """
    translated = []
    for i, p in enumerate(pairs):
        pid = p["id"]
        if pid in cache:
            translated.append({**p,
                "t1_en": cache[pid]["t1_en"],
                "t2_en": cache[pid]["t2_en"]})
            continue
        print(f"  [{i + 1}/{len(pairs)}] Translating {pid}...")
        t1_en = translate(p["t1"])
        time.sleep(0.2)
        t2_en = translate(p["t2"])
        time.sleep(0.2)
        cache[pid] = {"t1_en": t1_en, "t2_en": t2_en}
        translated.append({**p, "t1_en": t1_en, "t2_en": t2_en})
        if (i + 1) % 50 == 0:
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
            print(f"  Cache saved ({len(cache)} entries)")
    return translated


if not args.skip_translation:
    print("\nTranslating training pairs...")
    train_pairs = translate_pairs(train_pairs)
    print("\nTranslating test pairs...")
    test_pairs  = translate_pairs(test_pairs)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    print(f"All translations saved to {CACHE_FILE}")
else:
    # Load translations from cache without calling the API
    train_pairs = [{**p, "t1_en": cache[p["id"]]["t1_en"],
                    "t2_en": cache[p["id"]]["t2_en"]}
                   for p in train_pairs if p["id"] in cache]
    test_pairs  = [{**p, "t1_en": cache[p["id"]]["t1_en"],
                    "t2_en": cache[p["id"]]["t2_en"]}
                   for p in test_pairs if p["id"] in cache]
    print(f"Using cache: train={len(train_pairs)}, test={len(test_pairs)}")


def segment(text: str, granularity: str) -> list:
    """
    Split text into segments at the specified granularity level.

    Granularity levels (matches thesis Chapter 3 Section 3.4):
        document:  full text as a single segment
        paragraph: split on double newlines
        sentence:  split on period boundaries
        token:     overlapping windows of TOKEN_WINDOW words, stride TOKEN_STRIDE

    Returns:
        List of non-empty text segments. Never returns an empty list.
    """
    if granularity == "document":
        return [text]
    elif granularity == "paragraph":
        segs = [s.strip() for s in text.split("\n\n") if s.strip()]
        return segs or [text]
    elif granularity == "sentence":
        segs = [s.strip() for s in text.split(".") if s.strip()]
        return segs or [text]
    elif granularity == "token":
        words = text.split()
        if len(words) <= TOKEN_WINDOW:
            return [text]
        return [" ".join(words[i:i + TOKEN_WINDOW])
                for i in range(0, len(words) - TOKEN_WINDOW + 1, TOKEN_STRIDE)]
    return [text]


def aggregate(scores: list, strategy: str) -> float:
    """
    Aggregate segment-level scores into a single candidate score.

    Strategies (matches thesis Chapter 3 Section 3.4):
        max:  maximum segment score
        mean: mean of all segment scores
        topk: mean of the top-k highest scores (k = TOPK_K)

    Returns:
        Aggregated float score. Returns 0.0 for empty input.
    """
    if not scores: return 0.0
    if strategy == "max":  return max(scores)
    if strategy == "mean": return sum(scores) / len(scores)
    if strategy == "topk":
        top = sorted(scores, reverse=True)[:TOPK_K]
        return sum(top) / len(top)
    return max(scores)


class TrainDS(Dataset):
    """
    PyTorch Dataset for cross-encoder training on translated Task 4 pairs.

    The statement (t2_en) is passed as the first sequence and the article
    (t1_en) as the second, following the BERT cross-encoder convention.
    """

    def __init__(self, pairs: list, tokenizer) -> None:
        self.pairs = pairs
        self.tok   = tokenizer

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        p   = self.pairs[idx]
        enc = self.tok(p["t2_en"], p["t1_en"],
                       max_length=MAX_LEN, truncation=True,
                       padding="max_length", return_tensors="pt")
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "label":          torch.tensor(p["label"], dtype=torch.long),
        }


def train_model(model_name: str):
    """
    Fine-tune a pre-trained cross-encoder on the translated Task 4 training set.

    Uses AdamW with fixed hyperparameters matching thesis Chapter 4 Table 4.2.
    Prints per-epoch training loss for monitoring.

    Returns:
        Tuple of (fine-tuned model, tokenizer).
    """
    tok   = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, ignore_mismatched_sizes=True
    ).to(DEVICE)
    dl  = DataLoader(TrainDS(train_pairs, tok), batch_size=BATCH_SIZE, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    for epoch in range(EPOCHS):
        model.train()
        total = 0
        for batch in dl:
            opt.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                labels=batch["label"].to(DEVICE),
            )
            out.loss.backward()
            opt.step()
            total += out.loss.item()
        print(f"    Epoch {epoch + 1}/{EPOCHS} loss={total / len(dl):.4f}")
    return model, tok


def infer(model, tokenizer, pairs: list, granularity: str,
          aggregation: str) -> list:
    """
    Run cross-encoder inference over the test set at a given granularity level.

    Each article (t1_en) is segmented and each segment is scored against the
    statement (t2_en). Segment scores are aggregated and thresholded at 0.5
    to produce a binary Y/N prediction.

    Returns:
        List of integer predictions (0 = N, 1 = Y), one per pair.
    """
    model.eval()
    preds = []
    with torch.no_grad():
        for p in pairs:
            segs   = segment(p["t1_en"], granularity)
            scores = []
            for seg in segs:
                enc  = tokenizer(p["t2_en"], seg,
                                 max_length=MAX_LEN, truncation=True,
                                 padding=True, return_tensors="pt")
                out  = model(input_ids=enc["input_ids"].to(DEVICE),
                             attention_mask=enc["attention_mask"].to(DEVICE))
                prob = torch.softmax(out.logits, dim=-1)[0, 1].item()
                scores.append(prob)
            preds.append(1 if aggregate(scores, aggregation) >= 0.5 else 0)
    return preds


# Main experiment loop: train each model and run all 48 granularity configs
all_results: dict = {}
labels = [p["label"] for p in test_pairs]

for model_key, model_name in MODELS.items():
    print(f"\n{'=' * 60}")
    print(f"Model: {model_key}")
    print(f"{'=' * 60}")
    try:
        model, tok = train_model(model_name)
    except Exception as e:
        print(f"  Failed: {e}")
        continue

    model_results: dict = {}
    best_f1, best_cfg = 0.0, ""

    for gran in GRANULARITIES:
        for agg in AGGREGATIONS:
            cfg = f"{gran}_{agg}"
            try:
                preds = infer(model, tok, test_pairs, gran, agg)
                f1    = f1_score(labels, preds, average="macro", zero_division=0)
                p_s   = precision_score(labels, preds, average="macro", zero_division=0)
                r_s   = recall_score(labels, preds, average="macro", zero_division=0)
                acc   = accuracy_score(labels, preds)
                model_results[cfg] = {
                    "f1": round(f1, 4), "precision": round(p_s, 4),
                    "recall": round(r_s, 4), "accuracy": round(acc, 4),
                }
                print(f"  {cfg:<25} F1={f1:.4f} Acc={acc:.4f}")
                if f1 > best_f1:
                    best_f1, best_cfg = f1, cfg
            except Exception as e:
                print(f"  Error on {cfg}: {e}")

    all_results[model_key] = model_results
    print(f"  Best: {best_cfg} F1={best_f1:.4f}")

    # Free GPU memory before loading the next model
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# DeepSeek pointwise classification — zero-shot, no fine-tuning required
print(f"\n{'=' * 60}")
print("DeepSeek Pointwise Classification")
print(f"{'=' * 60}")

SYSTEM_PROMPT = (
    "You are a legal expert in Japanese civil law. "
    "Given a statute article and a statement, determine if the "
    "article entails the statement. Reply with Y or N only."
)

ds_preds = []
for i, p in enumerate(test_pairs):
    prompt = (f"Statute Article:\n{p['t1_en']}\n\n"
              f"Statement:\n{p['t2_en']}\n\n"
              f"Does the article entail the statement? Y or N only.")
    resp = call_deepseek(prompt, system=SYSTEM_PROMPT, max_tokens=5)
    pred = 1 if resp.strip().upper().startswith("Y") else 0
    ds_preds.append(pred)
    print(f"  [{i + 1}/{len(test_pairs)}] {p['id']}: pred={pred} gold={p['label']}")
    time.sleep(0.2)

ds_f1  = f1_score(labels, ds_preds, average="macro", zero_division=0)
ds_acc = accuracy_score(labels, ds_preds)
print(f"\nDeepSeek F1={ds_f1:.4f} Acc={ds_acc:.4f}")
all_results["deepseek"] = {
    "f1":        round(ds_f1, 4),
    "accuracy":  round(ds_acc, 4),
    "precision": round(precision_score(labels, ds_preds,
                                       average="macro", zero_division=0), 4),
    "recall":    round(recall_score(labels, ds_preds,
                                    average="macro", zero_division=0), 4),
}

# Save all results to JSON
out_path = OUT_DIR / "task4_full_granularity_results.json"
with open(out_path, "w") as f:
    json.dump(all_results, f, indent=2)

# Print summary table
print(f"\n{'=' * 70}")
print("TASK 4 SUMMARY — best config per model")
print(f"{'=' * 70}")
print(f"{'Model':<15} {'Config':<25} {'F1':>6} {'Acc':>6}")
print("-" * 55)
for mk, configs in all_results.items():
    if mk == "deepseek":
        r = configs
        print(f"{'deepseek':<15} {'pointwise':<25} "
              f"{r['f1']:>6.4f} {r['accuracy']:>6.4f}")
        continue
    valid = [(k, v) for k, v in configs.items() if "f1" in v]
    if not valid: continue
    bk, bv = max(valid, key=lambda x: x[1]["f1"])
    print(f"{mk:<15} {bk:<25} {bv['f1']:>6.4f} {bv['accuracy']:>6.4f}")

print(f"\nResults saved to {out_path}")