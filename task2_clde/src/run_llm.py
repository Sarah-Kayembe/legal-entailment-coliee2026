"""
run_llm.py
==========
DeepSeek (or OpenAI) listwise reranking for Task 2 legal case entailment.

Takes the top-N candidates from either the RRF fusion output or BM25 output,
presents them to the LLM as a ranked list, and reorders them based on the
LLM's holistic assessment of which paragraph best entails the base case query.

This is Stage 4 of the Task 2 pipeline (Chapter 3, Section 3.4).

Usage:
  # DeepSeek listwise reranking, top 20 candidates
  python3 -m task2_clde.src.run_llm --split test --task task2 \\
      --api_key YOUR_KEY --llm_topn 20

  # API key can also be set as an environment variable
  export DEEPSEEK_API_KEY=your-key-here
  python3 -m task2_clde.src.run_llm --split test --task task2 --llm_topn 20

Outputs:
  task2_clde/outputs/llm/{task}_{split}_llm.json
      Reranked candidate list per case.
  task2_clde/outputs/llm/{task}_{split}_llm_responses.json
      Raw LLM response strings per case for inspection and debugging.

Note:
  This script uses urllib for API calls. On servers that block outbound
  urllib HTTPS, use run_task4_server.py as a reference for the curl
  subprocess workaround.
"""

import argparse
import json
import os
import re
import time
from typing import Dict, List, Set

from task2_clde.src.config import Task2Config
from task2_clde.src.io_coliee import load_split, load_labels_json
from task2_clde.src.eval import evaluate_topn
from task2_clde.src.llm_select import (
    build_prompt,
    build_multi_prompt,
    extract_query_for_llm,
    SYSTEM_PROMPT,
)


def call_deepseek(prompt: str, api_key: str) -> str:
    """
    Send a prompt to the DeepSeek-V3 API and return the response text.

    Uses the deepseek-chat model (DeepSeek-V3) in zero-shot mode with
    temperature=0.0 for deterministic outputs. max_tokens=64 is sufficient
    for listwise reranking responses which are short ranked lists.

    Args:
        prompt:  The user message containing the reranking task.
        api_key: DeepSeek API key.

    Returns:
        Stripped response string from the model.
    """
    import urllib.request
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        "https://api.deepseek.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"].strip()


def call_openai(prompt: str, api_key: str) -> str:
    """
    Send a prompt to the OpenAI API and return the response text.

    Uses gpt-4o-mini as the model. Included as an alternative to DeepSeek
    for comparison experiments. Not used in the thesis final results.

    Args:
        prompt:  The user message containing the reranking task.
        api_key: OpenAI API key.

    Returns:
        Stripped response string from the model.
    """
    import urllib.request
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"].strip()


def call_llm(prompt: str, provider: str, api_key: str) -> str:
    """
    Route a prompt to the specified LLM provider.

    Args:
        prompt:   The reranking prompt.
        provider: Either 'deepseek' or 'openai'.
        api_key:  API key for the selected provider.

    Returns:
        Response string from the model.
    """
    if provider == "deepseek":
        return call_deepseek(prompt, api_key)
    return call_openai(prompt, api_key)


def parse_response(response: str, n_candidates: int,
                   valid_pids: List[str]) -> List[int]:
    """
    Parse the LLM's ranked list response into a list of candidate indices.

    The LLM is prompted to return a ranked list of numbers corresponding to
    candidate positions. This function extracts those numbers and maps them
    back to candidate indices, handling both position-based (1, 2, 3) and
    paragraph-ID-based references.

    Args:
        response:     Raw string response from the LLM.
        n_candidates: Total number of candidates presented to the LLM.
        valid_pids:   Ordered list of paragraph IDs corresponding to candidates.

    Returns:
        List of valid candidate indices in the LLM's preferred order.
        Returns an empty list if no valid numbers are found.
    """
    numbers = re.findall(r"\b(\d+)\b", response)
    valid: List[int] = []

    # Build a lookup from paragraph ID string to its index position
    pid_to_idx: Dict[str, int] = {}
    for idx, pid in enumerate(valid_pids):
        pid_to_idx[pid] = idx
        pid_to_idx[str(int(pid))] = idx

    for n_str in numbers:
        n = int(n_str)
        # Try interpreting as a 1-based position index first
        pos_idx = n - 1
        if 0 <= pos_idx < n_candidates and pos_idx not in valid:
            valid.append(pos_idx)
            continue
        # Try interpreting as a raw paragraph ID
        if n_str in pid_to_idx and pid_to_idx[n_str] not in valid:
            valid.append(pid_to_idx[n_str])
            continue
        # Try zero-padded paragraph ID (e.g. "007")
        padded = n_str.zfill(3)
        if padded in pid_to_idx and pid_to_idx[padded] not in valid:
            valid.append(pid_to_idx[padded])

    return valid


def main() -> None:
    """
    Load upstream ranked candidates, rerank using an LLM, and save results.

    Reads from fusion output if available, otherwise falls back to BM25 output.
    For each case, the top-N candidates are presented to the LLM in a single
    prompt. The LLM returns a ranked ordering and the top prediction is taken
    as the final answer. Cases where the LLM returns an unparseable response
    fall back to the upstream ranking.
    """
    ap = argparse.ArgumentParser(
        description="LLM listwise reranking for Task 2 legal entailment."
    )
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--task", choices=["task2", "task4"], default="task2")
    ap.add_argument("--eval_topn", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap number of cases processed (for debugging)")
    ap.add_argument("--provider", choices=["deepseek", "openai"], default="deepseek",
                    help="LLM provider to use for reranking")
    ap.add_argument("--api_key", type=str, default=None,
                    help="API key (falls back to DEEPSEEK_API_KEY env variable)")
    ap.add_argument("--llm_topn", type=int, default=10,
                    help="Number of candidates to pass to the LLM (default: 10)")
    ap.add_argument("--multi", action="store_true",
                    help="Use multi-answer prompt variant")
    ap.add_argument("--granular", action="store_true",
                    help="Include sentence-level highlights in the prompt")
    ap.add_argument("--top_k_chunks", type=int, default=2,
                    help="Number of sentence chunks to highlight per paragraph")
    ap.add_argument("--sleep", type=float, default=0.5,
                    help="Seconds to sleep between API calls (rate limiting)")
    args = ap.parse_args()

    cfg = Task2Config()
    cfg.ensure_dirs()

    # Resolve API key from argument or environment variable
    api_key = args.api_key
    if api_key is None:
        env_var = "OPENAI_API_KEY" if args.provider == "openai" else "DEEPSEEK_API_KEY"
        api_key = os.environ.get(env_var)
    if not api_key:
        raise ValueError(
            f"No API key provided. Pass --api_key or set the "
            f"{'OPENAI_API_KEY' if args.provider == 'openai' else 'DEEPSEEK_API_KEY'} "
            f"environment variable."
        )

    if args.split == "train":
        data_dir = cfg.train_dir
        labels_path = cfg.train_labels
    else:
        data_dir = cfg.test_dir
        labels_path = cfg.test_labels

    examples = load_split(
        data_dir,
        labels_path=labels_path if labels_path.exists() else None,
        limit=args.limit,
    )

    # Load upstream rankings: prefer fusion output over raw BM25
    fusion_path = cfg.fusion_output_dir / f"{args.task}_{args.split}_fusion.json"
    bm25_path   = cfg.bm25_output_dir   / f"{args.task}_{args.split}_bm25.json"

    if fusion_path.exists():
        upstream: Dict[str, List[str]] = json.loads(
            fusion_path.read_text(encoding="utf-8")
        )
        print(f"Using fusion output: {fusion_path}")
    elif bm25_path.exists():
        upstream = json.loads(bm25_path.read_text(encoding="utf-8"))
        print(f"Using BM25 output: {bm25_path}")
    else:
        raise FileNotFoundError(
            f"No upstream rankings found. Run BM25 first:\n"
            f"  python3 -m task2_clde.src.run_bm25 --split {args.split} --task {args.task}"
        )

    predictions: Dict[str, List[str]] = {}
    responses_log: Dict[str, str] = {}
    n_success  = 0
    n_fallback = 0

    print(f"Running LLM reranking ({args.provider}) on {len(examples)} cases...")
    print(f"llm_topn={args.llm_topn} | granular={args.granular} | multi={args.multi}\n")

    for i, ex in enumerate(examples):
        ranked = upstream.get(ex.cid, [])
        if not ranked:
            predictions[ex.cid] = []
            continue

        top_pids   = ranked[:args.llm_topn]
        pid_to_text = {p.pid: p.text for p in ex.paragraphs}

        # Build the paragraph texts and track which PIDs have text available
        para_texts: List[str] = []
        valid_pids: List[str] = []
        for pid in top_pids:
            text = pid_to_text.get(pid, "")
            if text:
                para_texts.append(text)
                valid_pids.append(pid)

        if not para_texts:
            predictions[ex.cid] = ranked
            n_fallback += 1
            continue

        query = extract_query_for_llm(
            ex.query_text, entailed_fragment=ex.entailed_fragment
        )

        if args.multi:
            prompt = build_multi_prompt(
                query, para_texts,
                granular=args.granular,
                top_k_chunks=args.top_k_chunks,
            )
        else:
            prompt = build_prompt(
                query, para_texts,
                granular=args.granular,
                top_k_chunks=args.top_k_chunks,
            )

        try:
            response = call_llm(prompt, provider=args.provider, api_key=api_key)
            responses_log[ex.cid] = response
            chosen = parse_response(response, len(para_texts), valid_pids)

            if chosen:
                # Place LLM-preferred candidates first, then append the rest
                chosen_pids = [valid_pids[idx] for idx in chosen]
                remaining   = [p for p in ranked if p not in chosen_pids]
                predictions[ex.cid] = chosen_pids + remaining
                n_success += 1
            else:
                print(f"  WARNING [{ex.cid}]: unparseable response: '{response[:60]}'")
                predictions[ex.cid] = ranked
                n_fallback += 1

        except Exception as e:
            print(f"  ERROR [{ex.cid}]: {e}")
            predictions[ex.cid] = ranked
            n_fallback += 1

        if (i + 1) % 10 == 0:
            print(
                f"  [{i + 1}/{len(examples)}] done — "
                f"{n_success} reranked, {n_fallback} fallbacks"
            )

        time.sleep(args.sleep)

    print(f"\nFinished: {n_success} reranked, {n_fallback} fallbacks")

    # Save predictions and raw responses
    pred_out = cfg.llm_output_dir / f"{args.task}_{args.split}_llm.json"
    resp_out = cfg.llm_output_dir / f"{args.task}_{args.split}_llm_responses.json"
    pred_out.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    resp_out.write_text(json.dumps(responses_log, indent=2), encoding="utf-8")
    print(f"Saved predictions: {pred_out}")

    if labels_path.exists():
        gold: Dict[str, Set[str]] = load_labels_json(labels_path)
        for n in [1, 3, 5]:
            m = evaluate_topn(predictions, gold, topn=n)
            print(
                f"LLM@{n}: P={m['precision']:.3f} R={m['recall']:.3f} "
                f"F1={m['f1']:.3f} Acc@1={m['accuracy@1']:.3f}"
            )


if __name__ == "__main__":
    main()