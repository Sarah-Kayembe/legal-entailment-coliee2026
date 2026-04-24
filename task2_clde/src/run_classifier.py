"""
Cross-encoder classifier inference for COLIEE Task 2.
Supports four granularity levels applied to the PARAGRAPH SIDE at classification time.
This is the core thesis contribution — investigating how segmentation granularity
affects legal entailment classification performance.

GRANULARITY LEVELS (applied to each candidate paragraph):
  document  — entire noticed case concatenated as one text
  paragraph — whole paragraph passed as-is (baseline)
  sentence  — paragraph split into sentences, each scored separately
  token     — paragraph split into key legal phrases/chunks, each scored separately

AGGREGATION STRATEGIES (how segment scores combine into one paragraph score):
  max       — max(s1, s2, ...) — paragraph entails if ANY segment scores high
  mean      — mean(s1, s2, ...) — paragraph entails if segments collectively score high
  topk_mean — mean of top-K scores — balance between max and mean

RULE: Paragraph is always reported as entailing — we never report individual segments.

Usage examples:
  # Baseline (paragraph level, no segmentation)
  python3 -m task2_clde.src.run_classifier \\
    --model task2_clde/models/deberta \\
    --split test --task task2 --granularity paragraph

  # Sentence level with max aggregation
  python3 -m task2_clde.src.run_classifier \\
    --model task2_clde/models/deberta \\
    --split test --task task2 --granularity sentence --aggregation max

  # Sentence level with top-2 mean
  python3 -m task2_clde.src.run_classifier \\
    --model task2_clde/models/deberta \\
    --split test --task task2 --granularity sentence --aggregation topk_mean --topk 2

  # Token level with mean aggregation
  python3 -m task2_clde.src.run_classifier \\
    --model task2_clde/models/deberta \\
    --split test --task task2 --granularity token --aggregation mean

  # Run all granularity levels for one model (use run_granularity_ablation.sh)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Set, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from task2_clde.src.config import Task2Config
from task2_clde.src.io_coliee import load_split, load_labels_json, CaseExample
from task2_clde.src.eval import evaluate_topn
from task2_clde.src.granularity import get_profile
from task2_clde.src.llm_select import extract_query_for_llm


# ============================================================
# Segmentation functions
# ============================================================

def segment_into_sentences(text: str) -> List[str]:
    """
    Split paragraph text into individual sentences.
    Handles legal text patterns — abbreviations, citations, numbered lists.
    """
    text = text.strip()
    if not text:
        return []

    # Protect common legal abbreviations from being split
    protected = text
    for abbr in ["s.", "ss.", "art.", "para.", "cl.", "vol.", "pp.", "ibid.",
                 "et al.", "v.", "vs.", "cf.", "e.g.", "i.e.", "no.", "fig.",
                 "Hon.", "Mr.", "Mrs.", "Dr.", "Prof.", "Ltd.", "Inc.", "Corp."]:
        protected = protected.replace(abbr, abbr.replace(".", "<DOT>"))

    # Split on sentence boundaries
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z\[\(0-9])', protected)

    # Restore protected dots and clean up
    result = []
    for s in sentences:
        s = s.replace("<DOT>", ".").strip()
        if len(s.split()) >= 4:  # Skip very short fragments
            result.append(s)

    return result if result else [text]


def segment_into_tokens(text: str, max_chunk_words: int = 30) -> List[str]:
    """
    Split paragraph text into key legal noun phrase chunks.
    Extracts meaningful legal phrases rather than raw tokens.
    Uses sliding window over sentences for overlapping context.
    """
    text = text.strip()
    if not text:
        return []

    sentences = segment_into_sentences(text)
    chunks = []

    for sent in sentences:
        words = sent.split()
        if len(words) <= max_chunk_words:
            chunks.append(sent)
        else:
            # Sliding window with 50% overlap
            step = max_chunk_words // 2
            for i in range(0, len(words), step):
                chunk = " ".join(words[i:i + max_chunk_words])
                if len(chunk.split()) >= 4:
                    chunks.append(chunk)

    # Also extract key legal noun phrases (quoted terms, capitalized phrases)
    legal_phrases = re.findall(r'"([^"]{10,100})"', text)
    for phrase in legal_phrases:
        if phrase not in chunks:
            chunks.append(phrase)

    return chunks if chunks else [text]


def segment_paragraph(text: str, granularity: str, case_text: str = "") -> List[str]:
    """
    Segment a paragraph according to the specified granularity level.

    document  — return the entire case text (passed via case_text)
    paragraph — return the paragraph as-is
    sentence  — split into sentences
    token     — split into legal phrase chunks
    """
    if granularity == "document":
        return [case_text] if case_text else [text]
    elif granularity == "paragraph":
        return [text]
    elif granularity == "sentence":
        return segment_into_sentences(text)
    elif granularity == "token":
        return segment_into_tokens(text)
    else:
        raise ValueError(f"Unknown granularity: {granularity}. "
                         f"Choose from: document, paragraph, sentence, token")


# ============================================================
# Aggregation functions
# ============================================================

def aggregate_scores(scores: List[float], method: str, topk: int = 2) -> float:
    """
    Combine segment-level scores into one paragraph-level score.

    max       — maximum score across all segments
    mean      — average score across all segments
    topk_mean — average of the top-K scores (professor's suggestion)
    """
    if not scores:
        return 0.0

    if method == "max":
        return max(scores)

    elif method == "mean":
        return sum(scores) / len(scores)

    elif method == "topk_mean":
        k = min(topk, len(scores))
        top_scores = sorted(scores, reverse=True)[:k]
        return sum(top_scores) / len(top_scores)

    else:
        raise ValueError(f"Unknown aggregation: {method}. "
                         f"Choose from: max, mean, topk_mean")


# ============================================================
# Scoring
# ============================================================

def pick_device(device: Optional[str]):
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scores_from_logits(logits) -> List[float]:
    """Extract relevance scores from model output logits."""
    if logits.dim() != 2:
        return logits.view(-1).tolist()
    if logits.size(-1) == 1:
        return logits.squeeze(-1).tolist()
    if logits.size(-1) == 2:
        probs = torch.softmax(logits, dim=-1)
        return probs[:, 1].tolist()
    return logits.max(dim=-1).values.tolist()


@torch.inference_mode()
def score_segments(
    query: str,
    segments: List[str],
    model,
    tokenizer,
    device,
    batch_size: int = 16,
    max_length: int = 512,
) -> List[float]:
    """Score a list of (query, segment) pairs and return a score per segment."""
    if not segments:
        return []

    all_scores = []
    for start in range(0, len(segments), batch_size):
        batch = segments[start:start + batch_size]
        enc = tokenizer(
            [query] * len(batch), batch,
            padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        scores = scores_from_logits(out.logits.detach().float().cpu())
        all_scores.extend(scores)

    return all_scores


def score_paragraph(
    query: str,
    paragraph_text: str,
    case_text: str,
    model,
    tokenizer,
    device,
    granularity: str,
    aggregation: str,
    topk: int,
    batch_size: int,
    max_length: int,
) -> float:
    """
    Score a single paragraph at the specified granularity level.
    Returns one float score — higher = more likely to entail the query.
    """
    segments = segment_paragraph(paragraph_text, granularity, case_text)

    if not segments:
        return 0.0

    segment_scores = score_segments(
        query, segments, model, tokenizer, device, batch_size, max_length
    )

    return aggregate_scores(segment_scores, aggregation, topk)


# ============================================================
# Inference
# ============================================================

def run_inference(
    examples: List[CaseExample],
    model,
    tokenizer,
    device,
    bm25_preds: Optional[Dict[str, List[str]]],
    topk_candidates: int,
    batch_size: int,
    max_length: int,
    no_bm25: bool,
    granularity: str,
    aggregation: str,
    topk_agg: int,
) -> Dict[str, List[str]]:
    """Run inference on all examples and return ranked paragraph predictions."""
    predictions: Dict[str, List[str]] = {}

    for i, ex in enumerate(examples):
        query = extract_query_for_llm(
            ex.query_text, entailed_fragment=ex.entailed_fragment
        )
        pid_to_text = {p.pid: p.text for p in ex.paragraphs}

        # Build case text for document-level granularity
        case_text = ""
        if granularity == "document":
            case_text = "\n\n".join(
                f"[{p.pid}] {p.text}" for p in ex.paragraphs
            )

        # Determine candidate paragraphs
        if no_bm25:
            candidates = [p.pid for p in ex.paragraphs]
        else:
            candidates = bm25_preds.get(ex.cid, [])[:topk_candidates] if bm25_preds else []

        if not candidates:
            predictions[ex.cid] = []
            continue

        # Score each candidate paragraph
        scored: List[Tuple[str, float]] = []
        for pid in candidates:
            text = pid_to_text.get(pid)
            if text is None:
                continue

            score = score_paragraph(
                query=query,
                paragraph_text=text,
                case_text=case_text,
                model=model,
                tokenizer=tokenizer,
                device=device,
                granularity=granularity,
                aggregation=aggregation,
                topk=topk_agg,
                batch_size=batch_size,
                max_length=max_length,
            )
            scored.append((pid, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        predictions[ex.cid] = [pid for pid, _ in scored]

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(examples)}] done")

    return predictions


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser(
        description="Run cross-encoder with granularity-aware paragraph classification"
    )
    ap.add_argument("--model", type=str, required=True,
                    help="Path to fine-tuned model directory")
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--task", choices=["task2", "task4"], default="task2")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=512)

    # BM25 flag
    ap.add_argument("--no_bm25", action="store_true",
                    help="Pipeline A: score all paragraphs directly (no BM25 pre-filtering)")

    # Granularity — core thesis contribution
    ap.add_argument("--granularity",
                    choices=["document", "paragraph", "sentence", "token"],
                    default="paragraph",
                    help="Segmentation level applied to candidate paragraphs")

    # Aggregation strategy
    ap.add_argument("--aggregation",
                    choices=["max", "mean", "topk_mean"],
                    default="max",
                    help="How to combine segment scores into one paragraph score")

    ap.add_argument("--topk", type=int, default=2,
                    help="K for topk_mean aggregation (default 2)")

    ap.add_argument("--output_name", type=str, default=None,
                    help="Custom output filename (auto-generated if not set)")

    args = ap.parse_args()

    cfg = Task2Config()
    cfg.ensure_dirs()
    profile = get_profile(args.task)

    device = pick_device(args.device)
    model_name = Path(args.model).name

    print(f"Model:       {args.model}")
    print(f"Device:      {device}")
    print(f"Granularity: {args.granularity}")
    print(f"Aggregation: {args.aggregation}" +
          (f" (top-{args.topk})" if args.aggregation == "topk_mean" else ""))
    print(f"Pipeline:    {'A (no BM25)' if args.no_bm25 else 'B (BM25 candidates)'}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.to(device)
    model.eval()

    data_dir = cfg.train_dir if args.split == "train" else cfg.test_dir
    labels_path = cfg.train_labels if args.split == "train" else cfg.test_labels

    examples = load_split(
        data_dir, labels_path=labels_path if labels_path.exists() else None,
        limit=args.limit,
    )
    print(f"Loaded {len(examples)} cases")

    bm25_preds = None
    if not args.no_bm25:
        bm25_path = cfg.bm25_output_dir / f"{args.task}_{args.split}_bm25.json"
        if not bm25_path.exists():
            raise FileNotFoundError(
                f"BM25 output not found: {bm25_path}\nRun BM25 first or use --no_bm25"
            )
        bm25_preds = json.loads(bm25_path.read_text(encoding="utf-8"))

    predictions = run_inference(
        examples=examples,
        model=model,
        tokenizer=tokenizer,
        device=device,
        bm25_preds=bm25_preds,
        topk_candidates=profile.bm25_topk,
        batch_size=args.batch_size,
        max_length=args.max_length,
        no_bm25=args.no_bm25,
        granularity=args.granularity,
        aggregation=args.aggregation,
        topk_agg=args.topk,
    )

    # Build output filename that encodes all settings
    pipeline = "nobm25" if args.no_bm25 else "bm25"
    agg_str = f"{args.aggregation}" + (f"_top{args.topk}" if args.aggregation == "topk_mean" else "")
    out_name = args.output_name or \
        f"{args.task}_{args.split}_{model_name}_{args.granularity}_{agg_str}_{pipeline}.json"

    out_path = cfg.mbert_output_dir / out_name
    out_path.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")

    if labels_path.exists():
        gold = load_labels_json(labels_path)
        print(f"\n--- {model_name} | {args.granularity} | {agg_str} | {pipeline} ---")
        for n in [1, 3, 5, 10]:
            m = evaluate_topn(predictions, gold, topn=n)
            print(f"@{n}: P={m['precision']:.3f} R={m['recall']:.3f} "
                  f"F1={m['f1']:.3f} Acc@1={m['accuracy@1']:.3f}")


if __name__ == "__main__":
    main()