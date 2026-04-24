"""
legal_sentence_classifier.py
============================
Legal sentence type classifier for COLIEE Task 2.

Classifies sentences into four categories:
  CONCLUSION -- the legal ruling or outcome
  REASON     -- the legal reasoning supporting the ruling
  FACT       -- factual background (less relevant for entailment)
  OTHER      -- procedural, citation, or boilerplate

Based on linguistic patterns from:
  Xu and Ashley (2022) "Multi-granularity Argument Mining in Legal Texts"

The key finding from that work is that Reason and Conclusion sentences
are most entailment-relevant. Passing only these to the LLM reduces
noise and improves legal reasoning quality in the prompt.
"""

import re
from typing import List, Tuple
from enum import Enum


class SentenceType(Enum):
    CONCLUSION = "conclusion"
    REASON     = "reason"
    FACT       = "fact"
    OTHER      = "other"


# ── Linguistic patterns for each sentence type ─────────────────────────────────
# Based on legal writing conventions in Canadian case law.
# Pattern matching is case-insensitive throughout.

CONCLUSION_PATTERNS = [
    r"\b(therefore|accordingly|thus|hence|consequently)\b",
    r"\b(i (find|conclude|hold|determine|am satisfied))\b",
    r"\b(the (appeal|application|motion) (is|was|shall be) (allowed|dismissed|granted|denied))\b",
    r"\b(i would (allow|dismiss|grant|deny))\b",
    r"\b(the (board|tribunal|court) (erred|did not err))\b",
    r"\b(in (my|the) (view|opinion|judgment))\b",
    r"\b(it follows that)\b",
    r"\b(for (these|the foregoing|those) reasons)\b",
    r"\b(i (agree|disagree) (with|that))\b",
    r"\b(the (answer|result|outcome) is)\b",
    r"\b(must (be|have been) (set aside|quashed|remitted))\b",
    r"\b(is (entitled|not entitled) to)\b",
]

REASON_PATTERNS = [
    r"\b(because|since|as|given that|in light of)\b",
    r"\b(the reason(s)? (is|are|being))\b",
    r"\b(this is (because|due to))\b",
    r"\b(on the basis (of|that))\b",
    r"\b(pursuant to|in accordance with|under)\b",
    r"\b(the (evidence|record|facts) (show|suggest|indicate|support))\b",
    r"\b(it is (clear|evident|apparent|well.established) that)\b",
    r"\b(having (regard|considered) (to|the))\b",
    r"\b(the (test|standard|requirement|criterion) (is|requires|demands))\b",
    r"\b(section \d+|subsection \d+|paragraph \d+)\b",
    r"\b(the (proper|appropriate|correct|wrong) (test|approach|standard))\b",
    r"\b(failed to|erred in|did not consider)\b",
    r"\b(in (applying|interpreting|considering))\b",
]

FACT_PATTERNS = [
    r"\b(the (applicant|respondent|appellant|plaintiff|defendant))\b.*\b(came|arrived|applied|submitted|claimed|stated|argued)\b",
    r"\b(on (january|february|march|april|may|june|july|august|september|october|november|december))\b",
    r"\b(in (january|february|march|april|may|june|july|august|september|october|november|december))\b",
    r"\b(in \d{4})\b",
    r"\b(was born|was married|was employed|was convicted)\b",
    r"\b(the (facts|background|circumstances) (are|were|show))\b",
]

CITATION_PATTERNS = [
    r"\b\[\d{4}\]\s+\d+\s+[A-Z]+",
    r"\b\d{4}\s+(FC|FCA|SCR|DLR|NR)\s+\d+",
    r"\bsee\b.*\bv\.\b",
    r"\bibid\b|\bsupra\b|\bid\.\b",
]


def classify_sentence(sentence: str) -> SentenceType:
    """
    Classify a single sentence into one of four legal sentence types.

    Applies pattern matching in priority order: citations and boilerplate
    are classified first as OTHER, then Conclusion, Reason, and Fact
    patterns are scored by count. Conclusion takes priority over Reason
    when scores are tied.

    Args:
        sentence: A single sentence string from a legal paragraph.

    Returns:
        SentenceType enum value for the most likely sentence type.
    """
    text = sentence.lower().strip()

    # Skip very short sentences
    if len(text.split()) < 4:
        return SentenceType.OTHER

    # Citations and boilerplate are classified as Other first
    for pat in CITATION_PATTERNS:
        if re.search(pat, sentence, re.IGNORECASE):
            return SentenceType.OTHER

    # Count pattern matches for each type
    conclusion_score = sum(
        1 for pat in CONCLUSION_PATTERNS
        if re.search(pat, text, re.IGNORECASE)
    )
    reason_score = sum(
        1 for pat in REASON_PATTERNS
        if re.search(pat, text, re.IGNORECASE)
    )
    fact_score = sum(
        1 for pat in FACT_PATTERNS
        if re.search(pat, text, re.IGNORECASE)
    )

    # Conclusion takes priority when tied with Reason
    if conclusion_score > 0 and conclusion_score >= reason_score:
        return SentenceType.CONCLUSION
    if reason_score > 0:
        return SentenceType.REASON
    if fact_score > 0:
        return SentenceType.FACT

    return SentenceType.OTHER


def classify_paragraph(sentences: List[str]) -> List[Tuple[str, SentenceType]]:
    """
    Classify all sentences in a paragraph.

    Args:
        sentences: List of sentence strings from a single paragraph.

    Returns:
        List of (sentence, SentenceType) tuples in original order.
    """
    return [(s, classify_sentence(s)) for s in sentences]


def extract_entailment_sentences(
    paragraph_text: str,
    top_k: int = 2,
    fallback_to_keyword: bool = True,
    query_text: str = "",
) -> str:
    """
    Extract the most entailment-relevant sentences from a paragraph.

    Priority order:
      1. Conclusion sentences (direct legal rulings)
      2. Reason sentences (legal reasoning supporting the ruling)
      3. Keyword overlap fallback if fewer than top_k sentences found

    This follows Xu and Ashley (2022) who showed that Reason and
    Conclusion sentences are most relevant for legal argument mining.
    Selected sentences are returned in their original paragraph order.

    Args:
        paragraph_text:      Full paragraph text to extract from.
        top_k:               Maximum number of sentences to return.
        fallback_to_keyword: If True, falls back to keyword overlap scoring
                             when fewer than top_k Conclusion or Reason
                             sentences are found.
        query_text:          Base case query text used for keyword overlap
                             fallback scoring.

    Returns:
        String of selected sentences joined by spaces, or the full
        paragraph text if no sentences could be selected.
    """
    from task2_clde.src.llm_select import _split_sentences, _score_chunk, _tokenize_simple

    sentences = _split_sentences(paragraph_text)

    if len(sentences) <= 2:
        return paragraph_text.strip()

    classified = classify_paragraph(sentences)

    conclusions = [s for s, t in classified if t == SentenceType.CONCLUSION]
    reasons     = [s for s, t in classified if t == SentenceType.REASON]

    selected = []

    # Fill with Conclusion sentences first
    for s in conclusions:
        if len(selected) < top_k:
            selected.append(s)

    # Then Reason sentences
    for s in reasons:
        if len(selected) < top_k:
            selected.append(s)

    # Fallback to keyword overlap if not enough sentences found
    if len(selected) < top_k and fallback_to_keyword and query_text:
        query_tokens = _tokenize_simple(query_text)
        remaining    = [s for s, _ in classified if s not in selected]
        scored       = sorted(
            [(s, _score_chunk(s, query_tokens)) for s in remaining],
            key=lambda x: x[1], reverse=True,
        )
        for s, _ in scored:
            if len(selected) < top_k:
                selected.append(s)

    if not selected:
        return paragraph_text.strip()

    # Restore original paragraph order before returning
    order = {s: i for i, s in enumerate(sentences)}
    selected.sort(key=lambda s: order.get(s, 0))

    return " ".join(selected)