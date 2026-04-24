"""
bm25_granular.py
================
Granularity-aware BM25 retrieval for COLIEE Task 2.

Instead of indexing whole paragraphs, each paragraph is split into
sentence-level or fixed-size chunks. Each chunk is scored against the
query and chunk scores are aggregated back to paragraph level using
maximum pooling. This reduces noise from long paragraphs where only
one sentence is legally relevant.

Three indexing modes are supported (set via --granularity in run_bm25.py):
  none     -- whole paragraph baseline, no chunking
  sentence -- sentence-level chunks (thesis contribution)
  fixed    -- fixed word-count chunks (alternative ablation)

Multi-query scoring is applied in all modes: several query variants are
extracted from the base case (summary, issues, last paragraphs, entailed
fragment) and scored separately. The maximum score across all variants
is taken as the final candidate score.
"""

import re
from typing import List, Tuple, Optional, Dict

import numpy as np
from rank_bm25 import BM25Okapi

from task2_clde.src.io_coliee import tokenize, CaseExample
from task2_clde.src.granularity_utils import chunk_text
from task2_clde.src.granularity import GranularityProfile


# ── Legal stopwords ────────────────────────────────────────────────────────────
# Two sets are combined: domain-specific legal terms that carry no
# discriminative signal for paragraph retrieval, and standard English
# function words. Both degrade BM25 precision if left in the index.

LEGAL_STOPWORDS = {
    "court", "courts", "judge", "justice", "tribunal", "board", "panel",
    "applicant", "respondent", "appellant", "plaintiff", "defendant",
    "appeal", "appeals", "appealed", "review", "judicial", "decision",
    "application", "applications", "applied", "apply", "applying",
    "hearing", "heard", "held", "holding", "finding", "findings",
    "order", "ordered", "orders", "reasons", "reason", "judgment",
    "para", "paragraph", "paragraphs", "section", "sections", "ss",
    "supra", "ibid", "id", "see", "cf", "re",
    "act", "law", "laws", "statute", "regulation", "regulations",
    "pursuant", "accordance", "herein", "hereinafter",
    "thereof", "therein", "thereto", "whereby", "whereas",
    "shall", "may", "must", "would", "could", "should",
    "canada", "canadian", "minister", "government", "federal",
    "however", "therefore", "accordingly", "furthermore", "moreover",
    "although", "whether", "submitted", "submission",
    "above", "below", "following", "noted", "stated",
    "fc", "fca", "nr", "ftr", "scr", "dlr",
}

_EN_STOPS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "up", "about", "into", "through", "during",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "he", "she", "his", "her", "we", "our", "you", "your", "not", "no",
    "as", "if", "so", "such", "any", "all", "each", "both", "more", "also",
    "who", "which", "what", "when", "where", "how", "than", "then", "only",
}

ALL_STOPWORDS = LEGAL_STOPWORDS | _EN_STOPS


def tokenize_legal(text: str, min_len: int = 2) -> List[str]:
    """
    Tokenize text with legal stopword removal.

    Extracts alphanumeric tokens, converts to lowercase, and removes
    both standard English stopwords and domain-specific legal terms
    that carry no discriminative retrieval signal.

    Args:
        text:    Input string to tokenize.
        min_len: Minimum token length to retain (default: 2).

    Returns:
        List of filtered lowercase token strings.
    """
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9']+", text)]
    return [
        t for t in tokens
        if len(t) >= min_len and t not in ALL_STOPWORDS and not t.isdigit()
    ]


# ── Query extraction strategies ────────────────────────────────────────────────
# Legal base cases have a consistent structure. These functions extract
# the most legally relevant portions for use as BM25 queries.
# Multiple variants are generated and scored separately.

def _extract_summary(text: str) -> str:
    """Extract the Summary or Background section from a base case."""
    for pat in [
        r"Summary\s*:\s*(.*?)(?=\n\n[A-Z]|\Z)",
        r"SUMMARY\s*\n(.*?)(?=\n\n[A-Z]|\Z)",
        r"Background\s*:\s*(.*?)(?=\n\n[A-Z]|\Z)",
        r"BACKGROUND\s*\n(.*?)(?=\n\n[A-Z]|\Z)",
    ]:
        m = re.search(pat, text, re.DOTALL | re.IGNORECASE)
        if m:
            s = m.group(1).strip()
            if len(s) > 50:
                return s
    return ""


def _extract_issues(text: str) -> str:
    """Extract the Issues section from a base case."""
    for pat in [
        r"ISSUES?\s*\n(.*?)(?=\n\n[A-Z]{3}|\Z)",
        r"Issues?\s*:\s*(.*?)(?=\n\n[A-Z]|\Z)",
    ]:
        m = re.search(pat, text, re.DOTALL | re.IGNORECASE)
        if m:
            s = m.group(1).strip()
            if len(s) > 30:
                return s
    return ""


def _extract_headnote(text: str) -> str:
    """Extract the legal headnote (subject matter classification) from a base case."""
    m = re.search(
        r"(?:Government Programs|Civil|Criminal|Immigration|Family|Tax|Property)"
        r".*?(?=Cases Noticed|Counsel|Solicitor)",
        text, re.DOTALL | re.IGNORECASE,
    )
    if m:
        s = m.group(0).strip()
        if len(s) > 50:
            return s
    return ""


def _extract_last_paragraphs(text: str, n: int = 8) -> str:
    """
    Extract the last N numbered paragraphs from a base case.

    The final paragraphs of a legal decision typically contain the holding
    and reasoning most relevant to the entailment task.
    """
    matches = list(re.finditer(r"\[\d+\]\s+", text))
    if not matches:
        return text[-500:].strip()
    return text[matches[max(0, len(matches) - n)].start():].strip()


def build_query_variants(
    query_text: str,
    entailed_fragment: Optional[str] = None,
    max_tokens_per_query: int = 200,
) -> List[List[str]]:
    """
    Build multiple tokenized query variants from a base case text.

    Applies four extraction strategies (summary, issues, last paragraphs,
    headnote) and includes the entailed fragment if available. Each variant
    is tokenized with legal stopword removal. Variants with fewer than 5
    tokens are discarded.

    Args:
        query_text:          Full base case text.
        entailed_fragment:   Gold query signal from entailed_fragment.txt
                             (training split only). Highest-quality signal
                             so always included when present.
        max_tokens_per_query: Maximum tokens per query variant.

    Returns:
        List of token lists, one per query variant.
    """
    variants: List[List[str]] = []

    def add(text: str) -> None:
        tokens = tokenize_legal(text)[:max_tokens_per_query]
        if len(tokens) >= 5:
            variants.append(tokens)

    summary = _extract_summary(query_text)
    if summary:
        add(summary)

    issues = _extract_issues(query_text)
    if issues:
        add(issues)

    last_paras = _extract_last_paragraphs(query_text, n=8)
    if last_paras:
        add(last_paras)

    headnote = _extract_headnote(query_text)
    if headnote:
        add(headnote)

    # Entailed fragment provides the most focused query signal
    if entailed_fragment and len(entailed_fragment.strip()) > 10:
        add(entailed_fragment)

    # Fallback: use the full base case text if no variant was extracted
    if not variants:
        fallback = tokenize_legal(query_text)[:max_tokens_per_query]
        if fallback:
            variants.append(fallback)

    return variants


# ── Granularity-aware BM25 ─────────────────────────────────────────────────────

def bm25_topk_granular(
    example: CaseExample,
    profile: GranularityProfile,
    k: int = 50,
    min_token_len: int = 2,
    entailed_fragment: Optional[str] = None,
) -> List[Tuple[str, float]]:
    """
    Retrieve top-k candidate paragraphs using granularity-aware BM25.

    Two indexing modes depending on profile.split_mode:

    none (baseline):
        Each paragraph is indexed as a single document. Multiple query
        variants are scored and the maximum score per paragraph is taken.

    sentence or fixed (thesis contribution):
        Each paragraph is split into chunks (sentences or fixed-size windows).
        All chunks across all paragraphs are indexed in a flat BM25 index.
        Multiple query variants are scored against all chunks. Chunk scores
        are aggregated back to paragraph level by maximum pooling: a
        paragraph's final score equals its best chunk score.

    Args:
        example:           CaseExample with paragraphs to rank.
        profile:           GranularityProfile controlling split mode and chunk size.
        k:                 Number of top candidates to return.
        min_token_len:     Minimum token length for BM25 indexing.
        entailed_fragment: Gold query signal if available.

    Returns:
        List of (paragraph_id, score) tuples sorted by descending score,
        truncated to length k.
    """
    if not example.paragraphs:
        return []

    query_variants = build_query_variants(
        example.query_text,
        entailed_fragment=entailed_fragment,
    )

    if not query_variants:
        return []

    # Baseline: whole-paragraph indexing
    if profile.split_mode == "none":
        tokenized_docs = []
        valid_pids = []

        for p in example.paragraphs:
            tokens = tokenize_legal(p.text, min_len=min_token_len)
            if not tokens:
                tokens = tokenize(p.text, min_len=min_token_len)
            if tokens:
                tokenized_docs.append(tokens)
                valid_pids.append(p.pid)

        if not tokenized_docs:
            return []

        bm25 = BM25Okapi(tokenized_docs)
        all_scores   = np.array([bm25.get_scores(q) for q in query_variants])
        final_scores = np.max(all_scores, axis=0)

        ranked = list(zip(valid_pids, final_scores.tolist()))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:k]

    # Chunk-level indexing with paragraph-level aggregation
    chunk_records: List[Tuple[str, List[str]]] = []

    for p in example.paragraphs:
        chunks = chunk_text(p.text, profile)
        for chunk in chunks:
            if not chunk.strip():
                continue
            tokens = tokenize_legal(chunk, min_len=min_token_len)
            if not tokens:
                tokens = tokenize(chunk, min_len=min_token_len)
            if tokens:
                chunk_records.append((p.pid, tokens))

    if not chunk_records:
        return []

    all_chunk_tokens = [tokens for _, tokens in chunk_records]
    bm25 = BM25Okapi(all_chunk_tokens)

    # Score each query variant against all chunks, take max per chunk
    all_scores   = np.array([bm25.get_scores(q) for q in query_variants])
    chunk_scores = np.max(all_scores, axis=0)

    # Aggregate chunk scores to paragraph level via maximum pooling
    pid_scores: Dict[str, float] = {}
    for (pid, _), score in zip(chunk_records, chunk_scores):
        current = pid_scores.get(pid, float("-inf"))
        pid_scores[pid] = max(current, float(score))

    ranked = sorted(pid_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:k]


def bm25_topk(
    example: CaseExample,
    k: int = 50,
    min_token_len: int = 2,
    entailed_fragment: Optional[str] = None,
    split_mode: str = "sentence",
) -> List[Tuple[str, float]]:
    """
    Convenience wrapper around bm25_topk_granular for use by run_bm25.py.

    Constructs an ad-hoc GranularityProfile from the split_mode argument
    and delegates to bm25_topk_granular.

    Args:
        example:           CaseExample to retrieve candidates for.
        k:                 Number of top candidates to return.
        min_token_len:     Minimum token length for BM25 indexing.
        entailed_fragment: Gold query signal if available.
        split_mode:        One of 'none', 'sentence', or 'fixed'.

    Returns:
        List of (paragraph_id, score) tuples sorted by descending score.
    """
    profile = GranularityProfile(
        name=f"adhoc_{split_mode}",
        bm25_topk=k,
        rerank_topn=10,
        llm_topn=5,
        split_mode=split_mode,
        max_chunk_tokens=128,
    )
    return bm25_topk_granular(
        example=example,
        profile=profile,
        k=k,
        min_token_len=min_token_len,
        entailed_fragment=entailed_fragment,
    )