"""
fusion.py
=========
Reciprocal Rank Fusion (RRF) implementation for combining multiple
ranked candidate lists into a single merged ranking.

RRF is used in Stage 3 of the Task 2 pipeline to combine the ranked
lists produced by all cross-encoder models before passing the top-N
candidates to DeepSeek for listwise reranking.

The smoothing constant k=60 follows the value from the original RRF
paper (Cormack et al., 2009) and is standard in legal IR systems.
RRF requires no score normalisation across systems and no additional
training, making it a robust and parameter-free fusion method.
"""

from typing import List, Dict


def reciprocal_rank_fusion(rankings: List[List[str]], k: int = 60) -> List[str]:
    """
    Combine multiple ranked lists into one using Reciprocal Rank Fusion.

    Each candidate receives a score of 1/(k + rank) from each ranked list
    that includes it. Scores are summed across all lists and candidates are
    sorted by descending total score.

    Args:
        rankings: List of ranked candidate lists, one per ranker.
                  Each list contains paragraph IDs in ranked order.
        k:        Smoothing constant (default: 60).

    Returns:
        Single merged ranked list of paragraph IDs.
    """
    scores: Dict[str, float] = {}

    for ranking in rankings:
        for rank, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [pid for pid, _ in fused]