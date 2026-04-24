"""
granularity.py
==============
Granularity profiles for Task 2 and Task 4 pipelines.

A GranularityProfile centralises the per-task retrieval and reranking
settings so that all pipeline scripts (run_bm25, run_classifier, run_llm)
use consistent values without hardcoding numbers in multiple places.

Adding a new task or ablation condition requires only a new profile here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class GranularityProfile:
    """
    Immutable configuration bundle for one task's retrieval and reranking settings.

    Attributes:
        name:             Human-readable identifier for this profile.
        bm25_topk:        Number of candidates retrieved by BM25 per query.
        rerank_topn:      Number of BM25 candidates passed to the cross-encoder.
        llm_topn:         Number of cross-encoder candidates passed to the LLM.
        split_mode:       Segmentation mode used at the BM25 indexing stage.
                          One of 'none', 'sentence', or 'fixed'.
        max_chunk_tokens: Maximum tokens per chunk when split_mode is 'fixed'.
    """
    name:             str
    bm25_topk:        int
    rerank_topn:      int
    llm_topn:         int
    split_mode:       str
    max_chunk_tokens: int


# Task 2: English case law entailment
# Paragraphs are split into sentences at the BM25 indexing stage.
# The cross-encoder ablation evaluates all four granularity levels
# independently at inference time (see run_classifier.py).
TASK2_PARAGRAPH = GranularityProfile(
    name="task2_paragraph",
    bm25_topk=50,
    rerank_topn=10,
    llm_topn=5,
    split_mode="sentence",
    max_chunk_tokens=128,
)

# Task 4: Japanese statute law entailment
# Articles are short (typically under 150 tokens) so fixed-size chunking
# is used. In practice all granularity levels produce identical results
# because articles fit within the 512-token encoder window.
TASK4_STATUTE = GranularityProfile(
    name="task4_statute",
    bm25_topk=100,
    rerank_topn=20,
    llm_topn=10,
    split_mode="fixed",
    max_chunk_tokens=256,
)


def get_profile(task: str) -> GranularityProfile:
    """
    Return the GranularityProfile for the specified task.

    Args:
        task: Either 'task2' or 'task4'.

    Returns:
        The corresponding GranularityProfile instance.

    Raises:
        ValueError: If the task string is not recognised.
    """
    if task == "task2":
        return TASK2_PARAGRAPH
    if task == "task4":
        return TASK4_STATUTE
    raise ValueError(f"Unknown task: '{task}'. Expected 'task2' or 'task4'.")