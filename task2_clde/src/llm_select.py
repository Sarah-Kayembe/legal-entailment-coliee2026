"""
llm_select.py
=============
LLM prompt construction and query extraction for Task 2 listwise reranking.

This module provides three things:

  1. Query extraction: extracts the most legally relevant portion of a base
     case text to use as the LLM query. Prefers the entailed_fragment.txt
     signal when available, then falls back to structured section extraction.

  2. Chunk scoring: identifies the most entailment-relevant sentence within
     a candidate paragraph using Conclusion and Reason pattern matching,
     grounded in Xu and Ashley (2022).

  3. Prompt construction: builds the listwise reranking prompt passed to
     DeepSeek in Stage 4 of the Task 2 pipeline. Two variants are available:
     single-answer (build_prompt) and multi-answer (build_multi_prompt).
"""

import re
from typing import List, Optional


# System prompt used for all DeepSeek listwise reranking calls
SYSTEM_PROMPT = (
    "You are an expert in legal reasoning and case law entailment. "
    "Your task is to identify which paragraph from a legal case is most "
    "directly entailed by or entails the query passage. "
    "Be precise. Reason step by step. Output only the paragraph number — nothing else."
)


def extract_query_for_llm(
    query_text: str,
    entailed_fragment: Optional[str] = None,
    max_words: int = 300,
) -> str:
    """
    Extract the most informative query string from a base case text.

    Priority order:
      1. entailed_fragment (highest quality signal, training split only)
      2. Summary section of the base case
      3. Issues section of the base case
      4. Last 8 numbered paragraphs (decision reasoning)
      5. Truncated full text fallback

    Args:
        query_text:        Full base case text.
        entailed_fragment: Gold query signal from entailed_fragment.txt,
                           available only in the training split.
        max_words:         Maximum words to return (default: 300).

    Returns:
        The most informative query string for the LLM prompt.
    """
    if entailed_fragment and len(entailed_fragment.strip()) > 20:
        return entailed_fragment.strip()

    m = re.search(
        r"Summary\s*:\s*(.*?)(?=\n\n[A-Z]|\Z)",
        query_text, re.DOTALL | re.IGNORECASE,
    )
    if m:
        s = m.group(1).strip()
        if len(s.split()) > 30:
            return " ".join(s.split()[:max_words])

    m = re.search(
        r"ISSUES?\s*\n(.*?)(?=\n\n[A-Z]{3}|\Z)",
        query_text, re.DOTALL | re.IGNORECASE,
    )
    if m:
        s = m.group(1).strip()
        if len(s.split()) > 20:
            return " ".join(s.split()[:max_words])

    matches = list(re.finditer(r"\[\d+\]\s+", query_text))
    if matches:
        start = matches[max(0, len(matches) - 8)].start()
        tail  = query_text[start:].strip()
        return " ".join(tail.split()[:max_words])

    return " ".join(query_text.split()[:max_words])


def _tokenize_simple(text: str) -> set:
    """
    Tokenize text into a set of meaningful lowercase tokens.

    Removes a combined list of standard English stopwords and common legal
    boilerplate terms that carry no discriminative signal for entailment scoring.

    Args:
        text: Input string.

    Returns:
        Set of filtered lowercase token strings longer than two characters.
    """
    stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "this", "that", "it", "its", "not", "as", "if", "so", "such", "any",
        "all", "who", "which", "what", "when", "where", "how", "than", "then",
        "court", "applicant", "respondent", "tribunal", "decision", "appeal",
        "shall", "may", "must", "would", "could", "should", "canada", "act",
    }
    tokens = re.findall(r"[a-z]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in stopwords}


def _score_chunk(chunk: str, query_tokens: set) -> float:
    """
    Score a text chunk by its lexical overlap with the query.

    Normalises by the square root of chunk length to avoid penalising
    longer chunks that contain the same relevant content.

    Args:
        chunk:        Text chunk to score.
        query_tokens: Set of query tokens from _tokenize_simple.

    Returns:
        Float overlap score. Returns 0.0 if either input is empty.
    """
    chunk_tokens = _tokenize_simple(chunk)
    if not chunk_tokens or not query_tokens:
        return 0.0
    return len(chunk_tokens & query_tokens) / (len(chunk_tokens) ** 0.5)


def _split_sentences(text: str) -> List[str]:
    """
    Split text into sentences on punctuation boundaries.

    Filters out very short fragments (under 20 characters) that are
    unlikely to carry legal reasoning content.

    Args:
        text: Input paragraph text.

    Returns:
        List of sentence strings.
    """
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 20]


def _get_best_sentence(paragraph_text: str, query_text: str) -> Optional[str]:
    """
    Find the single most entailment-relevant sentence in a paragraph.

    Scores each sentence using three signals in priority order:
      1. Conclusion patterns (+3): direct legal rulings and outcomes
      2. Reason patterns (+2): legal reasoning supporting a ruling
      3. Keyword overlap: lexical similarity to the query

    This approach is grounded in Xu and Ashley (2022), who showed that
    Conclusion and Reason sentences are most relevant for legal entailment.

    Args:
        paragraph_text: Full paragraph text to search.
        query_text:     Base case query text for keyword overlap scoring.

    Returns:
        The highest-scoring sentence string, or None if no sentences found.
    """
    sentences = _split_sentences(paragraph_text)
    if not sentences:
        return None

    conclusion_patterns = [
        r"\b(therefore|accordingly|thus|hence|consequently)\b",
        r"\b(i (find|conclude|hold|determine|am satisfied))\b",
        r"\b(the (appeal|application) (is|was) (allowed|dismissed|granted|denied))\b",
        r"\b(in (my|the) (view|opinion|judgment))\b",
        r"\b(for (these|the foregoing) reasons)\b",
        r"\b(must be (set aside|quashed|remitted))\b",
        r"\b(erred in|failed to|did not)\b",
        r"\b(the (board|tribunal|court) (erred|was wrong))\b",
    ]
    reason_patterns = [
        r"\b(because|since|given that|in light of)\b",
        r"\b(on the basis (of|that))\b",
        r"\b(the (test|standard|requirement) (is|requires))\b",
        r"\b(it is (clear|evident|well.established) that)\b",
        r"\b(having regard to)\b",
        r"\b(section \d+|subsection \d+)\b",
    ]

    query_tokens  = _tokenize_simple(query_text)
    best_sentence = None
    best_score    = -1

    for s in sentences:
        score   = 0
        s_lower = s.lower()

        for pat in conclusion_patterns:
            if re.search(pat, s_lower):
                score += 3
                break

        for pat in reason_patterns:
            if re.search(pat, s_lower):
                score += 2
                break

        score += _score_chunk(s, query_tokens)

        if score > best_score:
            best_score    = score
            best_sentence = s

    return best_sentence


def extract_best_chunks(paragraph_text: str, query_text: str,
                        top_k: int = 2) -> str:
    """
    Highlight the most legally relevant sentence within a paragraph.

    Rather than truncating the paragraph and losing information, the most
    relevant sentence is prepended as a highlight so the LLM knows where
    to focus its legal reasoning. The full paragraph follows as context.

    This is the granularity contribution to the LLM prompt: finer-grained
    signal within the paragraph without discarding paragraph-level context.

    Args:
        paragraph_text: Full candidate paragraph text.
        query_text:     Base case query text for sentence scoring.
        top_k:          Unused — kept for interface compatibility.

    Returns:
        String with key sentence prepended, followed by the full paragraph.
        Returns the full paragraph unchanged if no distinct sentence is found.
    """
    best = _get_best_sentence(paragraph_text, query_text)
    if not best or best.strip() == paragraph_text.strip():
        return paragraph_text.strip()

    return f"[Key sentence: {best}]\n{paragraph_text.strip()}"


def build_prompt(
    query: str,
    paragraphs: List[str],
    granular: bool = False,
    top_k_chunks: int = 2,
) -> str:
    """
    Build a single-answer listwise reranking prompt for DeepSeek.

    Presents the query and all candidate paragraphs and asks the LLM
    to return the number of the single best entailing candidate.

    Args:
        query:        Legal query string extracted by extract_query_for_llm.
        paragraphs:   List of candidate paragraph texts.
        granular:     If True, applies extract_best_chunks to each paragraph
                      to highlight the most relevant sentence.
        top_k_chunks: Passed to extract_best_chunks (unused currently).

    Returns:
        Formatted prompt string ready to send to the LLM API.
    """
    n      = len(paragraphs)
    prompt = "Below is a query from a legal judgment and candidate paragraphs.\n\n"
    prompt += f"Query:\n{query}\n\nCandidates:\n"
    for i, p in enumerate(paragraphs, 1):
        text    = extract_best_chunks(p, query, top_k=top_k_chunks) if granular else p
        prompt += f"\nCANDIDATE {i}:\n{text}\n"
    prompt += (
        f"\nThere are {n} candidates numbered 1 to {n}.\n"
        "Which single candidate best legally entails the query?\n"
        f"Reply with one integer between 1 and {n}. Nothing else."
    )
    return prompt


def build_multi_prompt(
    query: str,
    paragraphs: List[str],
    granular: bool = False,
    top_k_chunks: int = 2,
) -> str:
    """
    Build a multi-answer listwise reranking prompt for DeepSeek.

    Same structure as build_prompt but asks the LLM to return all
    candidates that entail the query, not just the single best one.
    Used when --multi flag is set in run_llm.py.

    Args:
        query:        Legal query string.
        paragraphs:   List of candidate paragraph texts.
        granular:     If True, applies key sentence highlighting.
        top_k_chunks: Passed to extract_best_chunks.

    Returns:
        Formatted prompt string ready to send to the LLM API.
    """
    n      = len(paragraphs)
    prompt = "Below is a query from a legal judgment and candidate paragraphs.\n\n"
    prompt += f"Query:\n{query}\n\nCandidates:\n"
    for i, p in enumerate(paragraphs, 1):
        text    = extract_best_chunks(p, query, top_k=top_k_chunks) if granular else p
        prompt += f"\nCANDIDATE {i}:\n{text}\n"
    prompt += (
        f"\nThere are {n} candidates numbered 1 to {n}.\n"
        "Which candidates legally entail the query? There may be more than one.\n"
        f"Reply with number(s) between 1 and {n}, comma-separated "
        f"(e.g. 2 or 1,3). Nothing else."
    )
    return prompt