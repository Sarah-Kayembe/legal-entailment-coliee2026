"""
bm25_ranker.py
==============
BM25 retrieval for COLIEE Task 2 with legal stopword filtering and
multi-query fusion.

Four improvements over naive BM25:

  1. Legal stopword filtering: removes high-frequency legal boilerplate
     (court, applicant, act, para) that drowns out meaningful signal
     when scoring paragraphs within the same case.

  2. Smart query extraction: the base_case.txt is a full judgment of
     thousands of words. Only the most informative portions are extracted
     (summary, issues, last paragraphs, headnote) rather than feeding
     the whole document as a query, which collapses BM25 scoring.

  3. entailed_fragment.txt as a query signal: when available at training
     time, the entailed fragment is the gold needle in the corpus.
     It is included as the highest-priority query variant.

  4. Multi-query fusion: each query variant is scored separately and the
     maximum score per paragraph is taken across all variants. A paragraph
     only needs to match one query strategy well to be retrieved.

This module is the simpler whole-paragraph ranker. The granularity-aware
version that splits paragraphs into chunks before indexing is in
bm25_granular.py.
"""

import re
from typing import List, Tuple, Optional

from rank_bm25 import BM25Okapi

from task2_clde.src.io_coliee import tokenize, CaseExample


# ---------------------------------------------------------------------------
# Legal stopwords
# These are extremely high-frequency in Canadian legal judgments and carry
# almost no discriminative value between paragraphs within the same case.
# ---------------------------------------------------------------------------

LEGAL_STOPWORDS = {
    # Procedural / court terms
    "court", "courts", "judge", "justice", "tribunal", "board", "panel",
    "applicant", "respondent", "appellant", "plaintiff", "defendant",
    "appeal", "appeals", "appealed", "review", "judicial", "decision",
    "application", "applications", "applied", "apply", "applying",
    "hearing", "heard", "held", "holding", "finding", "findings",
    "order", "ordered", "orders", "reasons", "reason", "judgment",
    "para", "paragraph", "paragraphs", "section", "sections", "ss",
    "supra", "ibid", "id", "see", "cf", "re",
    # Legal boilerplate
    "act", "law", "laws", "statute", "regulation", "regulations",
    "pursuant", "accordance", "accordance", "herein", "hereinafter",
    "thereof", "therein", "thereto", "whereby", "whereas",
    "shall", "may", "must", "would", "could", "should",
    # Common English stopwords not in standard lists but noisy here
    "canada", "canadian", "minister", "government", "federal",
    "however", "therefore", "accordingly", "furthermore", "moreover",
    "although", "whether", "pursuant", "submitted", "submission",
    "above", "below", "following", "pursuant", "noted", "stated",
    # Citation noise
    "fc", "fca", "nr", "ftr", "scr", "dlr", "para",
    # Very short noise tokens already filtered by min_len, but be explicit
    "ii", "iii", "iv", "vi", "vii", "viii",
}

# Standard English stopwords (subset — only the most frequent)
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
    Tokenize and filter legal stopwords.
    Keeps tokens that are:
    - at least min_len characters
    - not in the combined stopword list
    - not pure digits (paragraph numbers, years add noise)
    """
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9']+", text)]
    result = []
    for t in tokens:
        if len(t) < min_len:
            continue
        if t in ALL_STOPWORDS:
            continue
        if t.isdigit():
            continue
        result.append(t)
    return result


# ---------------------------------------------------------------------------
# Query extraction strategies
# ---------------------------------------------------------------------------

def extract_summary_section(text: str) -> str:
    """
    Extract the Summary section from a legal judgment.
    This is the most information-dense part of the base_case.txt —
    it states the key legal facts and issues concisely.
    """
    # Try to find "Summary:" or "SUMMARY" header
    patterns = [
        r"Summary\s*:\s*(.*?)(?=\n\n[A-Z]|\Z)",
        r"SUMMARY\s*\n(.*?)(?=\n\n[A-Z]|\Z)",
        r"Background\s*:\s*(.*?)(?=\n\n[A-Z]|\Z)",
        r"BACKGROUND\s*\n(.*?)(?=\n\n[A-Z]|\Z)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL | re.IGNORECASE)
        if m:
            snippet = m.group(1).strip()
            if len(snippet) > 50:
                return snippet

    return ""


def extract_issues_section(text: str) -> str:
    """
    Extract the Issues section — states the legal questions directly.
    """
    patterns = [
        r"ISSUES?\s*\n(.*?)(?=\n\n[A-Z]{3}|\Z)",
        r"Issues?\s*:\s*(.*?)(?=\n\n[A-Z]|\Z)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL | re.IGNORECASE)
        if m:
            snippet = m.group(1).strip()
            if len(snippet) > 30:
                return snippet
    return ""


def extract_last_n_paragraphs(text: str, n: int = 5) -> str:
    """
    The final paragraphs of a judgment contain the actual decision reasoning —
    often the most directly relevant to the entailed fragment.
    Extract the last N numbered paragraphs.
    """
    # Match numbered paragraphs like [53] or [54]
    para_matches = list(re.finditer(r"\[\d+\]\s+", text))
    if not para_matches:
        # Fall back to last 500 chars
        return text[-500:].strip()

    start_idx = para_matches[max(0, len(para_matches) - n)].start()
    return text[start_idx:].strip()


def extract_headnote(text: str) -> str:
    """
    The headnote (topic summary at the top) is very dense with key terms.
    Extract it — it's usually between the first header and 'Cases Noticed'.
    """
    m = re.search(
        r"(?:Government Programs|Civil|Criminal|Immigration|Family|Tax|Property).*?(?=Cases Noticed|Counsel|Solicitor)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        snippet = m.group(0).strip()
        if len(snippet) > 50:
            return snippet
    return ""


def build_query_variants(
    query_text: str,
    entailed_fragment: Optional[str] = None,
    max_tokens_per_query: int = 200,
) -> List[List[str]]:
    """
    Build multiple tokenized query variants from the base case text.

    Returns a list of token lists (one per strategy). BM25 scores are
    computed for each and averaged/maxed for the final ranking.

    Strategies:
      1. Summary section (if present)
      2. Issues section (if present)
      3. Last N paragraphs (decision reasoning)
      4. Headnote (if present)
      5. entailed_fragment (if provided — only available at train time)
    """
    variants: List[List[str]] = []

    def add_if_useful(text: str) -> None:
        tokens = tokenize_legal(text)[:max_tokens_per_query]
        if len(tokens) >= 5:
            variants.append(tokens)

    summary = extract_summary_section(query_text)
    if summary:
        add_if_useful(summary)

    issues = extract_issues_section(query_text)
    if issues:
        add_if_useful(issues)

    last_paras = extract_last_n_paragraphs(query_text, n=8)
    if last_paras:
        add_if_useful(last_paras)

    headnote = extract_headnote(query_text)
    if headnote:
        add_if_useful(headnote)

    # entailed_fragment is highest-quality signal — add it if present
    if entailed_fragment and len(entailed_fragment.strip()) > 10:
        add_if_useful(entailed_fragment)

    # Fallback: truncated full text if nothing else worked
    if not variants:
        fallback = tokenize_legal(query_text)[:max_tokens_per_query]
        if fallback:
            variants.append(fallback)

    return variants


# ---------------------------------------------------------------------------
# BM25 scoring with multi-query fusion
# ---------------------------------------------------------------------------

def bm25_topk(
    example: CaseExample,
    k: int = 50,
    min_token_len: int = 2,
    entailed_fragment: Optional[str] = None,
) -> List[Tuple[str, float]]:
    """
    Returns a ranked list of (paragraph_id, bm25_score), highest first.

    Uses multi-query fusion: scores each query variant against all paragraphs,
    then takes the max score across variants for each paragraph. This means
    a paragraph only needs to match ONE query strategy well to be retrieved.
    """
    if not example.paragraphs:
        return []

    # Tokenize paragraphs with legal stopword filtering
    tokenized_docs = [
        tokenize_legal(p.text, min_len=min_token_len)
        for p in example.paragraphs
    ]

    # Filter out empty docs (keep index alignment)
    valid_indices = [i for i, d in enumerate(tokenized_docs) if d]
    if not valid_indices:
        # Fall back to basic tokenization without stopwords
        tokenized_docs = [
            tokenize(p.text, min_len=min_token_len)
            for p in example.paragraphs
        ]
        valid_indices = [i for i, d in enumerate(tokenized_docs) if d]

    if not valid_indices:
        return []

    valid_docs = [tokenized_docs[i] for i in valid_indices]
    valid_pids = [example.paragraphs[i].pid for i in valid_indices]

    bm25 = BM25Okapi(valid_docs)

    # Build query variants
    query_variants = build_query_variants(
        example.query_text,
        entailed_fragment=entailed_fragment,
    )

    if not query_variants:
        return []

    # Score each variant and take max across variants per paragraph
    import numpy as np
    all_scores = []
    for query_tokens in query_variants:
        scores = bm25.get_scores(query_tokens)
        all_scores.append(scores)

    # Max pooling across query variants — a paragraph is retrieved if
    # ANY query variant ranks it highly
    final_scores = np.max(all_scores, axis=0)

    ranked = [
        (valid_pids[i], float(final_scores[i]))
        for i in range(len(valid_pids))
    ]
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked[:k]
