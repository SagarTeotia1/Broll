"""
Phase 5b — Multi-model transcript reconciliation.

When multiple ASR models produce hypotheses for the same audio, this module
picks or combines them into a single authoritative result.

Strategies
----------
majority_vote      If ≥ 2/3 models agree on a word token, use it.
                   On full disagreement, use the token from the
                   highest-confidence hypothesis at that position.
highest_confidence Always pick the hypothesis with the highest
                   confidence_mean across the whole transcript.
primary_only       Use the first hypothesis as-is (no reconciliation).
"""

from __future__ import annotations

import statistics
from collections import Counter


# ── Public API ────────────────────────────────────────────────────────────────

def reconcile_transcripts(
    hypotheses: list[dict],
    strategy: str = "majority_vote",
) -> dict:
    """
    Reconcile multiple ASR model outputs into one.

    Parameters
    ----------
    hypotheses:
        List of dicts, each with the same shape as asr.transcribe() output:
        {
            "transcript":      str,
            "words":           list[{"word", "start", "end", "confidence"}],
            "model_id":        str,
            "confidence_mean": float,
        }
        Additional keys (e.g. language, duration_s) are passed through from
        the winning hypothesis.

    strategy:
        One of "majority_vote", "highest_confidence", "primary_only".

    Returns
    -------
    dict with the same shape as asr.transcribe() output, plus
    "reconcile_strategy": str  — which strategy was applied.

    Raises
    ------
    ValueError  if hypotheses is empty.
    """
    if not hypotheses:
        raise ValueError("reconcile_transcripts requires at least one hypothesis")

    dispatch = {
        "majority_vote": _majority_vote,
        "highest_confidence": _highest_confidence,
        "primary_only": _primary_only,
    }
    fn = dispatch.get(strategy)
    if fn is None:
        raise ValueError(
            f"Unknown reconcile strategy '{strategy}'. "
            f"Valid options: {list(dispatch.keys())}"
        )

    if len(hypotheses) == 1:
        return _enrich(hypotheses[0], strategy)
    if fn is None:
        raise ValueError(
            f"Unknown reconcile strategy '{strategy}'. "
            f"Valid options: {list(dispatch.keys())}"
        )
    return fn(hypotheses, strategy)


# ── Strategy implementations ──────────────────────────────────────────────────

def _primary_only(hypotheses: list[dict], strategy: str) -> dict:
    """Return the first hypothesis unchanged."""
    return _enrich(hypotheses[0], strategy)


def _highest_confidence(hypotheses: list[dict], strategy: str) -> dict:
    """Return the hypothesis with the highest confidence_mean."""
    winner = max(hypotheses, key=lambda h: h.get("confidence_mean", 0.0))
    return _enrich(winner, strategy)


def _majority_vote(hypotheses: list[dict], strategy: str) -> dict:
    """
    Token-level majority vote.

    Algorithm:
    1.  Tokenise each transcript by whitespace.
    2.  Align tokens position-by-position up to the length of the
        median-length hypothesis.
    3.  At each position, if any token appears in ≥ ceil(N/2) hypotheses,
        use it; otherwise use the token from the highest-confidence hypothesis.
    4.  Rebuild transcript string from reconciled tokens.
    5.  For word timestamps, use the word list from the hypothesis whose
        final transcript matches the reconciled transcript most closely
        (by token overlap), else fall back to the highest-confidence one.
    """
    n = len(hypotheses)
    majority_threshold = n // 2 + 1  # strict majority

    # Tokenise
    token_lists: list[list[str]] = [
        h.get("transcript", "").split() for h in hypotheses
    ]

    # Target length: median number of tokens
    lengths = sorted(len(tl) for tl in token_lists)
    target_len = lengths[len(lengths) // 2]

    # Find the highest-confidence hypothesis for tie-breaking
    hc_index = max(range(n), key=lambda i: hypotheses[i].get("confidence_mean", 0.0))

    reconciled_tokens: list[str] = []
    for pos in range(target_len):
        # Collect all tokens at this position
        at_pos = [tl[pos] for tl in token_lists if pos < len(tl)]
        counter = Counter(at_pos)
        most_common_token, most_common_count = counter.most_common(1)[0]

        if most_common_count >= majority_threshold:
            reconciled_tokens.append(most_common_token)
        else:
            # Full disagreement — use token from highest-confidence hypothesis
            hc_tokens = token_lists[hc_index]
            reconciled_tokens.append(hc_tokens[pos] if pos < len(hc_tokens) else most_common_token)

    reconciled_transcript = " ".join(reconciled_tokens)

    # Pick the word-list from the hypothesis whose transcript is closest
    # to the reconciled one (by token overlap ratio)
    best_word_hyp = _closest_hypothesis(reconciled_transcript, hypotheses)

    result = {
        "transcript": reconciled_transcript,
        "words": best_word_hyp.get("words", []),
        "language": best_word_hyp.get("language", hypotheses[0].get("language", "unknown")),
        "model_id": best_word_hyp.get("model_id", "reconciled"),
        "confidence_mean": _mean_confidence(hypotheses),
        "duration_s": best_word_hyp.get("duration_s", 0.0),
        "reconcile_strategy": strategy,
    }
    return result


# ── Helpers ───────────────────────────────────────────────────────────────────

def _enrich(hypothesis: dict, strategy: str) -> dict:
    """Return the hypothesis with the reconcile_strategy key added."""
    return {**hypothesis, "reconcile_strategy": strategy}


def _mean_confidence(hypotheses: list[dict]) -> float:
    values = [h.get("confidence_mean", 0.0) for h in hypotheses]
    return round(statistics.mean(values), 4) if values else 0.0


def _token_overlap(transcript_a: str, transcript_b: str) -> float:
    """Jaccard overlap of whitespace-split tokens (0.0–1.0)."""
    set_a = set(transcript_a.lower().split())
    set_b = set(transcript_b.lower().split())
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _closest_hypothesis(target: str, hypotheses: list[dict]) -> dict:
    """Return the hypothesis whose transcript is most similar to target."""
    return max(
        hypotheses,
        key=lambda h: _token_overlap(target, h.get("transcript", "")),
    )
