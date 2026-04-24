"""
granularity_utils.py
====================
Text segmentation utilities used by the BM25 granularity ablation.

These functions are called by bm25_granular.py to split paragraph text
into chunks before indexing. The split_mode is controlled by the
GranularityProfile passed from run_bm25.py.

Three modes are supported:
  none     -- no splitting, text returned as-is (handled in bm25_granular.py)
  sentence -- split on sentence boundaries
  fixed    -- split into fixed-size word windows
"""

import re


def split_into_sentences(text: str) -> list:
    """
    Split text into sentences on punctuation boundaries.

    Splits after period, exclamation mark, or question mark followed
    by whitespace. Legal text rarely uses exclamation marks or questions
    so in practice this splits on periods.

    Args:
        text: Input paragraph text.

    Returns:
        List of sentence strings.
    """
    return re.split(r'(?<=[.!?])\s+', text)


def split_fixed(text: str, max_words: int = 100) -> list:
    """
    Split text into fixed-size word windows with no overlap.

    Args:
        text:      Input paragraph text.
        max_words: Maximum number of words per chunk (default: 100).

    Returns:
        List of chunk strings, each containing at most max_words words.
    """
    words = text.split()
    return [
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), max_words)
    ]


def chunk_text(text: str, profile) -> list:
    """
    Split text into chunks according to the granularity profile's split_mode.

    Args:
        text:    Input text to segment.
        profile: GranularityProfile instance with a split_mode attribute.

    Returns:
        List of text chunk strings. Returns the full text as a single-element
        list if split_mode is not 'sentence' or 'fixed'.
    """
    if profile.split_mode == "sentence":
        return split_into_sentences(text)

    if profile.split_mode == "fixed":
        return split_fixed(text)

    return [text]